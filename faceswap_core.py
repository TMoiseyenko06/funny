"""
Core face-swap engine.

Pipeline per frame:
  1. Detect faces (SCRFD, from InsightFace buffalo_l)        -> boxes + 5 landmarks
  2. Identify faces (ArcFace w600k_r50)                       -> 512-d identity embedding
  3. Pick which faces to replace (reference photo / all / largest), with
     temporal tracking + landmark smoothing to stop flicker between frames
  4. Swap identity (inswapper_128)                            -> new face, pasted back with a soft mask
  5. Restore detail (GFPGAN 1.4 or CodeFormer at 512x512)     -> sharp, high-quality face

Everything runs on ONNX Runtime (CUDA on a GPU, CPU fallback), so no PyTorch is required.
Video is decoded/encoded with ffmpeg so phone videos (HEVC .mov, rotated portrait
video, variable frame rate) work and the original audio is kept.
"""

from __future__ import annotations

import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort

MODELS_DIR = Path(os.environ.get("FACESWAP_MODELS", Path(__file__).resolve().parent / "models"))

# ---------------------------------------------------------------------------
# ONNX Runtime helpers
# ---------------------------------------------------------------------------

_DLLS_PRELOADED = False


def _preload_cuda():
    """Let onnxruntime-gpu find CUDA/cuDNN installed from pip (nvidia-* wheels)."""
    global _DLLS_PRELOADED
    if _DLLS_PRELOADED:
        return
    _DLLS_PRELOADED = True
    if hasattr(ort, "preload_dlls"):
        try:
            ort.preload_dlls()
        except Exception:
            pass


def get_providers(device: str = "auto"):
    _preload_cuda()
    available = ort.get_available_providers()
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in available:
        return [
            ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
            "CPUExecutionProvider",
        ]
    if device == "cuda":
        raise RuntimeError(
            "CUDA was requested but onnxruntime has no CUDAExecutionProvider. "
            "Install onnxruntime-gpu (see setup_vast.sh)."
        )
    return ["CPUExecutionProvider"]


def make_session(path: Path, providers) -> ort.InferenceSession:
    if not Path(path).exists():
        raise FileNotFoundError(f"Model not found: {path}. Run: python download_models.py")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=so, providers=providers)


# ---------------------------------------------------------------------------
# Face data / alignment
# ---------------------------------------------------------------------------

ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

FFHQ_512 = np.array(
    [[0.37691676, 0.46864664], [0.62285697, 0.46912813], [0.50123859, 0.61331904],
     [0.39308822, 0.72541100], [0.61150205, 0.72490465]],
    dtype=np.float32,
) * 512.0


@dataclass
class Face:
    bbox: np.ndarray            # x1, y1, x2, y2
    kps: np.ndarray             # 5x2 landmarks
    score: float
    embedding: Optional[np.ndarray] = None  # L2-normalised 512-d

    @property
    def size(self) -> float:
        return float(max(self.bbox[2] - self.bbox[0], self.bbox[3] - self.bbox[1]))

    @property
    def center(self) -> np.ndarray:
        return np.array([(self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2])


def estimate_affine(kps: np.ndarray, dst: np.ndarray) -> np.ndarray:
    M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:  # degenerate landmarks; fall back to least squares
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), dst)
    return M


def arcface_template(size: int) -> np.ndarray:
    if size % 112 == 0:
        ratio, diff_x = size / 112.0, 0.0
    else:
        ratio = size / 128.0
        diff_x = 8.0 * ratio
    dst = ARCFACE_DST * ratio
    dst[:, 0] += diff_x
    return dst


# ---------------------------------------------------------------------------
# Detector (SCRFD 10G)
# ---------------------------------------------------------------------------

class FaceDetector:
    def __init__(self, path: Path, providers, det_size: int = 640, threshold: float = 0.5):
        self.session = make_session(path, providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.det_size = det_size
        self.threshold = threshold
        self.strides = [8, 16, 32]
        self.num_anchors = 2
        self._anchor_cache = {}

    def _anchors(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._anchor_cache:
            ys, xs = np.mgrid[:h, :w]
            centers = np.stack([xs, ys], axis=-1).astype(np.float32).reshape(-1, 2) * stride
            centers = np.repeat(centers, self.num_anchors, axis=0)
            self._anchor_cache[key] = centers
        return self._anchor_cache[key]

    def detect(self, img: np.ndarray, max_num: int = 0) -> List[Face]:
        h, w = img.shape[:2]
        size = self.det_size
        scale = size / max(h, w)
        nh, nw = int(round(h * scale)), int(round(w * scale))
        canvas = np.zeros((size, size, 3), dtype=np.uint8)
        canvas[:nh, :nw] = cv2.resize(img, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1.0 / 128.0, (size, size), (127.5, 127.5, 127.5), swapRB=True)
        outs = self.session.run(self.output_names, {self.input_name: blob})

        all_scores, all_boxes, all_kps = [], [], []
        fmc = len(self.strides)
        for i, stride in enumerate(self.strides):
            scores = outs[i].reshape(-1)
            boxes = outs[i + fmc].reshape(-1, 4) * stride
            kps = outs[i + fmc * 2].reshape(-1, 10) * stride
            anchors = self._anchors(size // stride, size // stride, stride)
            keep = np.where(scores >= self.threshold)[0]
            if keep.size == 0:
                continue
            a = anchors[keep]
            b = boxes[keep]
            all_boxes.append(np.stack([a[:, 0] - b[:, 0], a[:, 1] - b[:, 1], a[:, 0] + b[:, 2], a[:, 1] + b[:, 3]], -1))
            k = kps[keep].reshape(-1, 5, 2) + a[:, None, :]
            all_kps.append(k)
            all_scores.append(scores[keep])

        if not all_scores:
            return []
        scores = np.concatenate(all_scores)
        boxes = np.concatenate(all_boxes) / scale
        kps = np.concatenate(all_kps) / scale
        order = self._nms(boxes, scores, 0.4)
        faces = [Face(bbox=boxes[i], kps=kps[i], score=float(scores[i])) for i in order]
        faces.sort(key=lambda f: -f.size)
        if max_num > 0:
            faces = faces[:max_num]
        return faces

    @staticmethod
    def _nms(boxes, scores, thresh):
        x1, y1, x2, y2 = boxes.T
        areas = (x2 - x1 + 1) * (y2 - y1 + 1)
        order = scores.argsort()[::-1]
        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            inter = np.maximum(0.0, xx2 - xx1 + 1) * np.maximum(0.0, yy2 - yy1 + 1)
            ovr = inter / (areas[i] + areas[order[1:]] - inter)
            order = order[np.where(ovr <= thresh)[0] + 1]
        return keep


# ---------------------------------------------------------------------------
# Recogniser (ArcFace w600k_r50)
# ---------------------------------------------------------------------------

class FaceRecognizer:
    def __init__(self, path: Path, providers):
        self.session = make_session(path, providers)
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, img: np.ndarray, face: Face) -> np.ndarray:
        M = estimate_affine(face.kps, ARCFACE_DST)
        crop = cv2.warpAffine(img, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        emb = self.session.run(None, {self.input_name: blob})[0][0]
        face.embedding = emb / (np.linalg.norm(emb) + 1e-8)
        return face.embedding


# ---------------------------------------------------------------------------
# Swapper (inswapper_128)
# ---------------------------------------------------------------------------

def _load_emap(path: Path) -> np.ndarray:
    cache = Path(str(path) + ".emap.npy")
    if cache.exists():
        return np.load(cache)
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    emap = numpy_helper.to_array(model.graph.initializer[-1])
    try:
        np.save(cache, emap)
    except OSError:
        pass
    return emap


def _soft_box_mask(size: int, blur_ratio: float = 0.3, padding: float = 0.0) -> np.ndarray:
    """Rectangle mask with feathered edges (in the aligned-crop space)."""
    mask = np.ones((size, size), dtype=np.float32)
    blur = max(int(size * 0.5 * blur_ratio), 1)
    pad = int(size * padding)
    edge = max(blur // 2, 1) + pad
    mask[:edge, :] = 0
    mask[-edge:, :] = 0
    mask[:, :edge] = 0
    mask[:, -edge:] = 0
    if blur > 0:
        mask = cv2.GaussianBlur(mask, (0, 0), blur * 0.25)
    return mask


def paste_back(frame: np.ndarray, crop: np.ndarray, mask: np.ndarray, M: np.ndarray) -> np.ndarray:
    """Warp an aligned crop back into the frame and alpha-blend it, only touching the face region."""
    h, w = frame.shape[:2]
    IM = cv2.invertAffineTransform(M)
    s = crop.shape[0]
    corners = np.array([[0, 0, 1], [s, 0, 1], [0, s, 1], [s, s, 1]], dtype=np.float32) @ IM.T
    x1, y1 = np.floor(corners.min(0)).astype(int)
    x2, y2 = np.ceil(corners.max(0)).astype(int)
    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
    if x2 <= x1 or y2 <= y1:
        return frame
    IM_local = IM.copy()
    IM_local[:, 2] -= (x1, y1)
    size = (x2 - x1, y2 - y1)
    warped = cv2.warpAffine(crop, IM_local, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(mask, IM_local, size, flags=cv2.INTER_LINEAR, borderValue=0.0)[..., None]
    region = frame[y1:y2, x1:x2].astype(np.float32)
    frame[y1:y2, x1:x2] = np.clip(warped.astype(np.float32) * m + region * (1 - m), 0, 255).astype(np.uint8)
    return frame


class FaceSwapper:
    def __init__(self, path: Path, providers):
        self.session = make_session(path, providers)
        self.inputs = [i.name for i in self.session.get_inputs()]
        self.size = self.session.get_inputs()[0].shape[2]
        self.emap = _load_emap(path)
        self.template = arcface_template(self.size)
        self.mask = _soft_box_mask(self.size, blur_ratio=0.3, padding=0.0)

    def source_latent(self, embedding: np.ndarray) -> np.ndarray:
        latent = embedding.reshape(1, -1) @ self.emap
        return (latent / np.linalg.norm(latent)).astype(np.float32)

    def swap(self, frame: np.ndarray, target: Face, latent: np.ndarray) -> np.ndarray:
        M = estimate_affine(target.kps, self.template)
        crop = cv2.warpAffine(frame, M, (self.size, self.size), borderMode=cv2.BORDER_REPLICATE)
        blob = cv2.dnn.blobFromImage(crop, 1.0 / 255.0, (self.size, self.size), (0, 0, 0), swapRB=True)
        out = self.session.run(None, {self.inputs[0]: blob, self.inputs[1]: latent})[0][0]
        out = np.clip(out.transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)[:, :, ::-1]
        return paste_back(frame, out, self.mask, M)


# ---------------------------------------------------------------------------
# Face restorer (GFPGAN 1.4 / CodeFormer)
# ---------------------------------------------------------------------------

class FaceEnhancer:
    def __init__(self, path: Path, providers, codeformer_fidelity: float = 0.7):
        self.session = make_session(path, providers)
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.fidelity = codeformer_fidelity
        self.mask = _soft_box_mask(512, blur_ratio=0.3, padding=0.04)

    def enhance(self, frame: np.ndarray, face: Face, blend: float = 0.8) -> np.ndarray:
        if blend <= 0:
            return frame
        M = estimate_affine(face.kps, FFHQ_512)
        crop = cv2.warpAffine(frame, M, (512, 512), borderMode=cv2.BORDER_REPLICATE)
        x = crop[:, :, ::-1].astype(np.float32) / 255.0
        x = ((x - 0.5) / 0.5).transpose(2, 0, 1)[None]
        feed = {self.input_names[0]: x}
        if "weight" in self.input_names:
            feed["weight"] = np.array(self.fidelity, dtype=np.float64)
        out = self.session.run(None, feed)[0][0]
        out = np.clip((out.transpose(1, 2, 0) + 1.0) / 2.0, 0, 1)
        out = (out * 255.0).round().astype(np.uint8)[:, :, ::-1]
        out = cv2.addWeighted(crop, 1.0 - blend, out, blend, 0)
        return paste_back(frame, out, self.mask, M)


# ---------------------------------------------------------------------------
# High-level engine
# ---------------------------------------------------------------------------

ENHANCERS = {"gfpgan": "gfpgan_1.4.onnx", "codeformer": "codeformer.onnx", "none": None}


@dataclass
class SwapSettings:
    mode: str = "reference"           # "reference" (only the target person), "all", "largest"
    similarity: float = 0.35          # cosine-similarity threshold to accept a face as the target
    enhancer: str = "gfpgan"          # gfpgan | codeformer | none
    enhance_blend: float = 0.8        # 0..1 how much of the restored face to use
    smoothing: float = 0.5            # 0 = off, higher = steadier face (landmark smoothing across frames)
    max_height: int = 0               # downscale video to this height (0 = keep original)
    crf: int = 17                     # x264 quality (lower = better/larger)
    preset: str = "medium"


@dataclass
class _Track:
    kps: np.ndarray
    center: np.ndarray
    size: float
    age: int = 0


class FaceSwapEngine:
    def __init__(self, models_dir: Path = MODELS_DIR, device: str = "auto", det_size: int = 640):
        self.models_dir = Path(models_dir)
        self.providers = get_providers(device)
        md = self.models_dir
        self.detector = FaceDetector(md / "det_10g.onnx", self.providers, det_size=det_size)
        # what the session really runs on (ORT silently falls back to CPU if CUDA can't start)
        self.device = "cuda" if self.detector.session.get_providers()[0] == "CUDAExecutionProvider" else "cpu"
        if self.device == "cpu":
            self.providers = ["CPUExecutionProvider"]
        self.recognizer = FaceRecognizer(md / "w600k_r50.onnx", self.providers)
        self.swapper = FaceSwapper(md / "inswapper_128.onnx", self.providers)
        self._enhancers = {}
        self._lock = threading.Lock()

    # -- utilities -----------------------------------------------------------

    def enhancer(self, name: str) -> Optional[FaceEnhancer]:
        name = (name or "none").lower()
        if ENHANCERS.get(name) is None:
            return None
        if name not in self._enhancers:
            self._enhancers[name] = FaceEnhancer(self.models_dir / ENHANCERS[name], self.providers)
        return self._enhancers[name]

    def analyze(self, img: np.ndarray, max_num: int = 0) -> List[Face]:
        faces = self.detector.detect(img, max_num=max_num)
        for f in faces:
            self.recognizer.embed(img, f)
        return faces

    def identity_from_images(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Average identity of the largest face in each image (more photos = better likeness)."""
        embs = []
        for img in images:
            if img is None:
                continue
            faces = self.analyze(img, max_num=1)
            if not faces:
                # Tightly cropped / tiny photos: add a border and upscale, then retry.
                h, w = img.shape[:2]
                pad = int(max(h, w) * 0.5)
                padded = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
                scale = max(1.0, 640 / max(padded.shape[:2]))
                padded = cv2.resize(padded, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
                faces = self.analyze(padded, max_num=1)
            if faces:
                embs.append(faces[0].embedding)
        if not embs:
            raise ValueError("No face found in the photo. Use a clear, front-facing photo with one face.")
        e = np.mean(embs, axis=0)
        return e / np.linalg.norm(e)

    # -- per-frame -----------------------------------------------------------

    def _select(self, faces, reference, settings, tracks):
        if not faces:
            return []
        if settings.mode == "largest":
            return [faces[0]]
        if settings.mode == "all" or reference is None:
            return faces
        chosen = []
        for f in faces:
            sim = float(np.dot(f.embedding, reference))
            thr = settings.similarity
            # Hysteresis: a face we were already swapping (nearby, last frames) keeps being
            # swapped with a lower threshold -> no flicker when the head turns.
            if any(np.linalg.norm(f.center - t.center) < 0.5 * t.size for t in tracks):
                thr *= 0.7
            if sim >= thr:
                chosen.append(f)
        return chosen

    @staticmethod
    def _smooth(faces, tracks, strength):
        new_tracks = []
        for f in faces:
            best, best_d = None, 1e9
            for t in tracks:
                d = np.linalg.norm(f.center - t.center)
                if d < best_d:
                    best, best_d = t, d
            if best is not None and strength > 0 and best_d < 0.25 * f.size:
                # Adaptive EMA: strong smoothing for tiny jitter, none for real motion.
                motion = np.abs(f.kps - best.kps).mean() / max(f.size, 1.0)
                alpha = 1.0 - strength * float(np.exp(-motion / 0.02))
                f.kps = alpha * f.kps + (1 - alpha) * best.kps
            new_tracks.append(_Track(kps=f.kps.copy(), center=f.center, size=f.size))
        # keep unmatched tracks briefly so hysteresis survives a missed detection
        for t in tracks:
            if t.age < 5 and all(np.linalg.norm(t.center - n.center) > 0.25 * n.size for n in new_tracks):
                t.age += 1
                new_tracks.append(t)
        return new_tracks

    def process_frame(self, frame, latent, reference, settings: SwapSettings, tracks=None):
        tracks = tracks if tracks is not None else []
        faces = self.analyze(frame) if settings.mode == "reference" else self.detector.detect(frame)
        targets = self._select(faces, reference, settings, tracks)
        tracks = self._smooth(targets, tracks, settings.smoothing)
        enh = self.enhancer(settings.enhancer)
        for f in targets:
            frame = self.swapper.swap(frame, f, latent)
            if enh is not None:
                frame = enh.enhance(frame, f, settings.enhance_blend)
        return frame, tracks, len(targets)

    def swap_image(self, img, source_identity, reference=None, settings: SwapSettings = SwapSettings()):
        latent = self.swapper.source_latent(source_identity)
        out, _, n = self.process_frame(img.copy(), latent, reference, settings)
        return out, n

    # -- video ---------------------------------------------------------------

    def process_video(
        self,
        video_path: str,
        output_path: str,
        source_identity: np.ndarray,
        reference: Optional[np.ndarray] = None,
        settings: SwapSettings = SwapSettings(),
        progress: Optional[Callable[[int, int, float], None]] = None,
        cancel: Optional[threading.Event] = None,
    ) -> dict:
        info = probe_video(video_path)
        w, h = info["width"], info["height"]
        if settings.max_height and h > settings.max_height:
            w = int(round(w * settings.max_height / h / 2) * 2)
            h = settings.max_height
        w, h = w - w % 2, h - h % 2
        fps = info["fps"]
        total = info["frames"]

        latent = self.swapper.source_latent(source_identity)
        reader = FFmpegReader(video_path, w, h, fps)
        tmp_out = str(Path(output_path).with_suffix(".tmp.mp4"))
        writer = FFmpegWriter(tmp_out, video_path, w, h, fps, settings.crf, settings.preset, info["has_audio"])

        tracks, n_frames, n_swapped, t0 = [], 0, 0, time.time()
        try:
            with self._lock:  # one job at a time on the GPU
                for frame in reader:
                    if cancel is not None and cancel.is_set():
                        raise InterruptedError("Cancelled")
                    frame, tracks, n = self.process_frame(frame, latent, reference, settings, tracks)
                    writer.write(frame)
                    n_frames += 1
                    n_swapped += 1 if n else 0
                    if progress:
                        progress(n_frames, total, time.time() - t0)
        except BaseException:
            reader.close()
            writer.abort()
            raise
        reader.close()
        writer.close()
        os.replace(tmp_out, output_path)
        elapsed = time.time() - t0
        return {
            "frames": n_frames,
            "frames_with_swap": n_swapped,
            "seconds": round(elapsed, 1),
            "fps": round(n_frames / max(elapsed, 1e-6), 2),
            "resolution": f"{w}x{h}",
            "device": self.device,
        }

    def scan_people(self, video_path: str, samples: int = 24, max_people: int = 8, threshold: float = 0.45):
        """Find the distinct people in a video. Returns [(thumbnail_bgr, embedding, count)], most frequent first."""
        info = probe_video(video_path)
        dur = max(info["duration"], 0.1)
        people = []  # dicts with emb sum, count, best face crop
        for i in range(samples):
            t = dur * (i + 0.5) / samples
            frame = grab_frame(video_path, t)
            if frame is None:
                continue
            for f in self.analyze(frame):
                match = None
                for p in people:
                    if float(np.dot(f.embedding, p["emb"] / np.linalg.norm(p["emb"]))) > threshold:
                        match = p
                        break
                crop = _thumb(frame, f)
                quality = f.size * f.score
                if match is None:
                    people.append({"emb": f.embedding.copy(), "count": 1, "crop": crop, "q": quality})
                else:
                    match["emb"] += f.embedding
                    match["count"] += 1
                    if quality > match["q"]:
                        match["crop"], match["q"] = crop, quality
        people.sort(key=lambda p: -p["count"])
        return [(p["crop"], p["emb"] / np.linalg.norm(p["emb"]), p["count"]) for p in people[:max_people]]


def _thumb(frame, face: Face, size=256):
    x1, y1, x2, y2 = face.bbox
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    r = max(x2 - x1, y2 - y1) * 0.8
    h, w = frame.shape[:2]
    a, b = int(max(cx - r, 0)), int(max(cy - r, 0))
    c, d = int(min(cx + r, w)), int(min(cy + r, h))
    crop = frame[b:d, a:c]
    if crop.size == 0:
        return np.zeros((size, size, 3), np.uint8)
    return cv2.resize(crop, (size, size))


# ---------------------------------------------------------------------------
# ffmpeg I/O
# ---------------------------------------------------------------------------

def probe_video(path: str) -> dict:
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", path]
    data = json.loads(subprocess.run(cmd, capture_output=True, check=True, text=True).stdout)
    vs = next((s for s in data["streams"] if s.get("codec_type") == "video"), None)
    if vs is None:
        raise ValueError("No video stream found in the file.")
    num, den = (vs.get("avg_frame_rate") or "0/0").split("/")
    fps = float(num) / float(den) if float(den or 0) else 0.0
    if not fps or fps > 240:
        num, den = (vs.get("r_frame_rate") or "30/1").split("/")
        fps = float(num) / float(den) if float(den or 0) else 30.0
    duration = float(vs.get("duration") or data.get("format", {}).get("duration") or 0)
    # Displayed size (phones store portrait video as landscape + rotation flag; ffmpeg auto-rotates)
    frame = grab_frame(path, 0)
    if frame is not None:
        h, w = frame.shape[:2]
    else:
        w, h = int(vs["width"]), int(vs["height"])
    return {
        "width": w,
        "height": h,
        "fps": fps,
        "duration": duration,
        "frames": int(round(duration * fps)) if duration else 0,
        "has_audio": any(s.get("codec_type") == "audio" for s in data["streams"]),
    }


def grab_frame(path: str, t: float = 0.0) -> Optional[np.ndarray]:
    cmd = ["ffmpeg", "-v", "error", "-ss", f"{max(t, 0):.3f}", "-i", path, "-frames:v", "1",
           "-f", "image2pipe", "-vcodec", "png", "-"]
    res = subprocess.run(cmd, capture_output=True)
    if not res.stdout:
        return None
    return cv2.imdecode(np.frombuffer(res.stdout, np.uint8), cv2.IMREAD_COLOR)


class FFmpegReader:
    def __init__(self, path, w, h, fps, prefetch=16):
        self.w, self.h = w, h
        cmd = ["ffmpeg", "-v", "error", "-i", path, "-an", "-sn",
               "-vf", f"scale={w}:{h}:flags=lanczos", "-r", f"{fps:.6f}",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=w * h * 3 * 4)
        self.q: "queue.Queue" = queue.Queue(maxsize=prefetch)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        n = self.w * self.h * 3
        try:
            while True:
                buf = self.proc.stdout.read(n)
                if len(buf) < n:
                    break
                self.q.put(np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3).copy())
        finally:
            self.q.put(None)

    def __iter__(self):
        while True:
            f = self.q.get()
            if f is None:
                return
            yield f

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()
        try:  # unblock the reader thread if it is waiting on a full queue
            while True:
                self.q.get_nowait()
        except queue.Empty:
            pass


class FFmpegWriter:
    def __init__(self, out_path, audio_src, w, h, fps, crf=17, preset="medium", has_audio=True):
        cmd = ["ffmpeg", "-y", "-v", "error",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-"]
        if has_audio:
            cmd += ["-i", audio_src, "-map", "0:v:0", "-map", "1:a:0?", "-c:a", "aac", "-b:a", "192k", "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", out_path]
        self.out_path = out_path
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.q: "queue.Queue" = queue.Queue(maxsize=16)
        self.error = None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while True:
                f = self.q.get()
                if f is None:
                    break
                self.proc.stdin.write(f.tobytes())
        except Exception as e:  # broken pipe etc.
            self.error = e
            while self.q.get() is not None:  # drain so producer never blocks forever
                pass

    def write(self, frame):
        if self.error:
            raise RuntimeError(f"ffmpeg writer failed: {self.error}")
        self.q.put(frame)

    def close(self):
        self.q.put(None)
        self.thread.join()
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        err = self.proc.stderr.read().decode(errors="ignore")
        code = self.proc.wait()
        if code != 0 or self.error:
            raise RuntimeError(f"ffmpeg encoding failed: {err.strip() or self.error}")

    def abort(self):
        self.proc.kill()
        self.proc.wait()
        self.q.put(None)
        try:
            os.remove(self.out_path)
        except OSError:
            pass


def read_image(path: str) -> Optional[np.ndarray]:
    """Read an image, handling phone EXIF rotation and HEIC if pillow-heif is installed."""
    try:
        from PIL import Image, ImageOps
        try:
            import pillow_heif  # noqa: F401
            pillow_heif.register_heif_opener()
        except Exception:
            pass
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    except Exception:
        return cv2.imread(path, cv2.IMREAD_COLOR)
