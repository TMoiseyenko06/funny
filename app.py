"""
Mobile-friendly web app for the face swap.

  python app.py                      # public https link (gradio.live) + password
  python app.py --no-share           # only http://<server-ip>:7860
  APP_PASSWORD=secret python app.py  # choose the password (otherwise one is generated and printed)

Jobs run in a background thread, so if your phone locks or the browser tab closes,
the video keeps processing. Open the "My results" tab later to download it.
"""

import argparse
import os
import secrets
import threading
import time
import uuid
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

try:  # let iPhone HEIC photos open everywhere (gradio uses PIL too)
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass

from faceswap_core import FaceSwapEngine, SwapSettings, grab_frame, probe_video, read_image

ROOT = Path(__file__).resolve().parent
OUTPUTS = Path(os.environ.get("FACESWAP_OUTPUTS", ROOT / "outputs"))
OUTPUTS.mkdir(parents=True, exist_ok=True)

ENGINE: FaceSwapEngine = None  # created in main()
JOBS = {}

ENHANCER_CHOICES = {
    "GFPGAN – sharp & natural (recommended)": "gfpgan",
    "CodeFormer – strongest restoration": "codeformer",
    "Off – fastest": "none",
}
RES_CHOICES = {"Original": 0, "1080p": 1080, "720p": 720}
QUALITY_CHOICES = {"High": 17, "Very high (bigger file)": 14, "Normal (smaller file)": 21}

CSS = """
.gradio-container {max-width: 760px !important; margin: auto !important;}
#title {text-align:center;}
#title h1 {margin-bottom: 0;}
.step-label {font-weight: 700; font-size: 1.1em; margin-top: 8px;}
#go-btn {min-height: 64px; font-size: 1.25em !important;}
button {min-height: 48px;}
#people-gallery .thumbnail-item {border-radius: 14px;}
#people-gallery .grid-container {grid-template-columns: repeat(auto-fill, minmax(84px, 1fr)) !important;}
#people-gallery, #people-gallery .grid-wrap {min-width: 0 !important; max-width: 100% !important;}
@media (max-width: 640px) {
  .gradio-container {padding: 6px !important;}
}
"""


def bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_identity(face_photo, extra_photos):
    paths = [face_photo] if face_photo else []
    for f in extra_photos or []:
        paths.append(f if isinstance(f, str) else f.name)
    if not paths:
        raise gr.Error("Step 2: upload a photo of the new face.")
    imgs = [read_image(p) for p in paths]
    try:
        return ENGINE.identity_from_images(imgs)
    except ValueError as e:
        raise gr.Error(str(e))


def make_settings(who, enhancer, strength, strictness, smoothing, resolution, quality, has_ref):
    mode = {"Only the selected person": "reference", "Everyone in the video": "all",
            "The biggest face": "largest"}[who]
    if mode == "reference" and not has_ref:
        mode = "largest"
    return SwapSettings(
        mode=mode,
        similarity=float(strictness),
        enhancer=ENHANCER_CHOICES[enhancer],
        enhance_blend=float(strength),
        smoothing=float(smoothing),
        max_height=RES_CHOICES[resolution],
        crf=QUALITY_CHOICES[quality],
    )


# ---------------------------------------------------------------------------
# Event handlers
# ---------------------------------------------------------------------------

def on_video_change(video):
    # new video -> forget the old people/selection
    return gr.update(value=None, visible=False), None, "", None


def scan_people(video, progress=gr.Progress()):
    if not video:
        raise gr.Error("Step 1: upload a video first.")
    progress(0.1, desc="Looking for people in the video…")
    people = ENGINE.scan_people(video)
    if not people:
        raise gr.Error("No faces found in this video.")
    gallery = [(bgr2rgb(c), f"Person {i + 1}") for i, (c, _, _) in enumerate(people)]
    embs = [e for _, e, _ in people]
    msg = f"Found **{len(people)}** {'person' if len(people) == 1 else 'people'}. 👆 Tap the face you want to replace."
    sel, ref = (None, None)
    if len(people) == 1:
        sel, ref = 0, embs[0]
        msg = "Found **1 person** – selected automatically ✅"
    return gr.update(value=gallery, visible=True), embs, msg, ref


def select_person(embs, evt: gr.SelectData):
    if not embs:
        return "", None
    i = evt.index
    return f"✅ **Person {i + 1}** selected – their face will be replaced.", embs[i]


def preview(video, face_photo, extra_photos, ref, who, enhancer, strength, strictness, smoothing, resolution, quality):
    if not video:
        raise gr.Error("Step 1: upload a video first.")
    identity = load_identity(face_photo, extra_photos)
    settings = make_settings(who, enhancer, strength, strictness, 0.0, resolution, quality, ref is not None)
    reference = np.asarray(ref) if ref is not None else None
    dur = max(probe_video(video)["duration"], 0.1)
    # try a few moments in the video until we find a frame where the target face appears
    for frac in (0.25, 0.5, 0.75, 0.1, 0.9, 0.0):
        frame = grab_frame(video, dur * frac)
        if frame is None:
            continue
        out, n = ENGINE.swap_image(frame, identity, reference, settings)
        if n:
            return bgr2rgb(out), "Preview of one frame. Happy with it? Tap **Swap faces** below."
    raise gr.Error("Couldn't find the selected face in the sampled frames. Try 'Match strictness' lower, "
                   "or choose 'The biggest face'.")


def _run_job(job_id, video, identity, reference, settings):
    job = JOBS[job_id]
    try:
        def cb(done, total, elapsed):
            job.update(done=done, total=total, elapsed=elapsed)
        stats = ENGINE.process_video(video, job["out"], identity, reference, settings, progress=cb,
                                     cancel=job["cancel"])
        job.update(status="done", stats=stats)
    except InterruptedError:
        job.update(status="cancelled")
    except Exception as e:  # surface the error in the UI
        job.update(status="error", error=str(e))


def _bar(pct):
    return (f"<div style='background:#e5e7eb;border-radius:10px;height:18px;overflow:hidden'>"
            f"<div style='background:linear-gradient(90deg,#6366f1,#ec4899);height:18px;width:{pct:.1f}%'></div></div>")


def start_swap(video, face_photo, extra_photos, ref, who, enhancer, strength, strictness, smoothing,
               resolution, quality, job_state):
    if not video:
        raise gr.Error("Step 1: upload a video first.")
    identity = load_identity(face_photo, extra_photos)
    settings = make_settings(who, enhancer, strength, strictness, smoothing, resolution, quality, ref is not None)
    reference = np.asarray(ref) if ref is not None else None

    job_id = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    out = OUTPUTS / f"faceswap_{job_id}.mp4"
    JOBS[job_id] = {"status": "running", "done": 0, "total": 0, "elapsed": 0.0, "out": str(out),
                    "cancel": threading.Event()}
    waiting = ENGINE._lock.locked()
    threading.Thread(target=_run_job, args=(job_id, video, identity, reference, settings), daemon=True).start()

    yield (job_id, "⏳ Waiting for the previous video to finish…" if waiting else "🚀 Starting…", _bar(0),
           gr.update(value=None, visible=False), gr.update(visible=False), gr.update(visible=True))
    while True:
        job = JOBS[job_id]
        if job["status"] == "running":
            done, total, el = job["done"], job["total"], job["elapsed"]
            if done:
                fps = done / max(el, 1e-6)
                pct = min(done / total * 100, 99.9) if total else 0
                eta = (total - done) / max(fps, 1e-6) if total else 0
                msg = f"🎬 Swapping faces… **{pct:.0f}%** · frame {done}/{total} · {fps:.1f} fps · ~{eta / 60:.1f} min left"
            else:
                pct, msg = 0, "🧠 Loading AI models / reading video…"
            msg += "<br><small>You can lock your phone – it keeps running. Find it later under <b>My results</b>.</small>"
            yield job_id, msg, _bar(pct), gr.update(), gr.update(), gr.update()
            time.sleep(1.0)
            continue
        if job["status"] == "done":
            s = job["stats"]
            msg = (f"✅ **Done!** {s['frames']} frames in {s['seconds'] / 60:.1f} min ({s['resolution']}, {s['device'].upper()})")
            if s["frames_with_swap"] == 0:
                msg += "<br>⚠️ No face was swapped. Lower 'Match strictness' or pick another person."
            yield (job_id, msg, _bar(100), gr.update(value=job["out"], visible=True),
                   gr.update(value=job["out"], visible=True), gr.update(visible=False))
        elif job["status"] == "cancelled":
            yield job_id, "🛑 Cancelled.", _bar(0), None, gr.update(visible=False), gr.update(visible=False)
        else:
            yield job_id, f"❌ Error: {job.get('error')}", _bar(0), None, gr.update(visible=False), gr.update(visible=False)
        return


def cancel_job(job_id):
    if job_id and job_id in JOBS:
        JOBS[job_id]["cancel"].set()
    return "🛑 Cancelling…"


def list_results():
    files = sorted(OUTPUTS.glob("faceswap_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    running = [j for j in JOBS.values() if j["status"] == "running"]
    note = f"⏳ {len(running)} video(s) still processing.\n\n" if running else ""
    if not files:
        return note + "No finished videos yet.", None, gr.update(choices=[], value=None)
    names = [p.name for p in files]
    return note + f"{len(files)} finished video(s). Newest first.", str(files[0]), gr.update(choices=names, value=names[0])


def pick_result(name):
    return str(OUTPUTS / name) if name else None


def delete_result(name):
    if name:
        (OUTPUTS / name).unlink(missing_ok=True)
    return list_results()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def build_ui():
    with gr.Blocks(title="AI Face Swap") as demo:
        gr.Markdown("# 🎭 AI Face Swap\nReplace a face in any video with a face from a photo.", elem_id="title")
        refs = gr.State(None)        # embeddings of people found in the video
        ref = gr.State(None)         # embedding of the selected person
        job_state = gr.State(None)

        with gr.Tab("Swap"):
            gr.Markdown("**1 · Your video**", elem_classes="step-label")
            video = gr.Video(label="Video", sources=["upload"], height=320)

            gr.Markdown("**2 · The new face** – a clear, front-facing photo", elem_classes="step-label")
            face_photo = gr.Image(label="New face photo", type="filepath", sources=["upload", "webcam"], height=260)
            with gr.Accordion("➕ Add more photos of the same person (better likeness)", open=False):
                extra = gr.File(label="Extra photos", file_count="multiple", file_types=["image"])

            gr.Markdown("**3 · Who gets replaced?**", elem_classes="step-label")
            who = gr.Radio(["Only the selected person", "The biggest face", "Everyone in the video"],
                           value="Only the selected person", label="Replace", container=False)
            scan_btn = gr.Button("🔍 Find people in the video", variant="secondary")
            people = gr.Gallery(label="People in the video", columns=3, height="auto", min_width=0, visible=False,
                                allow_preview=False, object_fit="cover", elem_id="people-gallery", type="numpy")
            sel_msg = gr.Markdown("")

            with gr.Accordion("⚙️ Quality settings", open=False):
                enhancer = gr.Dropdown(list(ENHANCER_CHOICES), value=list(ENHANCER_CHOICES)[0], label="Face enhancer")
                strength = gr.Slider(0, 1, value=0.8, step=0.05, label="Enhancer strength")
                resolution = gr.Radio(list(RES_CHOICES), value="1080p", label="Output resolution")
                quality = gr.Radio(list(QUALITY_CHOICES), value="High", label="Video quality")
                strictness = gr.Slider(0.15, 0.6, value=0.35, step=0.01, label="Match strictness",
                                       info="Lower if the person is sometimes missed; higher if other people get swapped too")
                smoothing = gr.Slider(0, 0.9, value=0.5, step=0.05, label="Anti-jitter",
                                      info="Steadier face between frames")

            gr.Markdown("**4 · Go!**", elem_classes="step-label")
            preview_btn = gr.Button("👀 Preview one frame (fast)")
            preview_img = gr.Image(label="Preview", interactive=False, height=320)
            preview_msg = gr.Markdown("")
            go = gr.Button("✨ Swap faces", variant="primary", elem_id="go-btn")
            status = gr.Markdown("")
            bar = gr.HTML("")
            cancel = gr.Button("Cancel", variant="stop", visible=False, size="sm")
            result = gr.Video(label="Result", interactive=False, height=360, visible=False)
            download = gr.DownloadButton("⬇️ Download video", visible=False, variant="primary")

        with gr.Tab("My results") as results_tab:
            res_msg = gr.Markdown("")
            res_pick = gr.Dropdown(label="Finished videos", choices=[])
            res_video = gr.Video(label="Video", interactive=False, height=360, buttons=["download"])
            with gr.Row():
                refresh = gr.Button("🔄 Refresh")
                delete = gr.Button("🗑️ Delete", variant="stop")

        with gr.Tab("Tips"):
            gr.Markdown(
                """
**Best results**
- Photo of the new face: sharp, well lit, looking at the camera, no sunglasses. Adding 2–5 photos of the same person helps.
- Videos where the face is clearly visible work best. Very small faces, extreme side profiles or hands over the face are hard.
- Use **Preview** first to check it, then **Swap faces**.
- If the person is missed in some frames → lower *Match strictness*. If someone else gets swapped → raise it.

**Speed (RTX 4090/3090, 1080p):** about 15–30 frames per second, so a 1-minute 30 fps video takes ~1–2 minutes.

Only use faces of people who have agreed to it.
"""
            )

        settings_inputs = [who, enhancer, strength, strictness, smoothing, resolution, quality]
        video.change(on_video_change, video, [people, refs, sel_msg, ref])
        scan_btn.click(scan_people, video, [people, refs, sel_msg, ref])
        people.select(select_person, refs, [sel_msg, ref])
        preview_btn.click(preview, [video, face_photo, extra, ref] + settings_inputs, [preview_img, preview_msg])
        go.click(start_swap, [video, face_photo, extra, ref] + settings_inputs + [job_state],
                 [job_state, status, bar, result, download, cancel])
        cancel.click(cancel_job, job_state, status)
        results_tab.select(list_results, None, [res_msg, res_video, res_pick])
        refresh.click(list_results, None, [res_msg, res_video, res_pick])
        res_pick.change(pick_result, res_pick, res_video)
        delete.click(delete_result, res_pick, [res_msg, res_video, res_pick])
    return demo


def main():
    global ENGINE
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    p.add_argument("--no-share", action="store_true", help="don't create a public gradio.live link")
    p.add_argument("--no-auth", action="store_true", help="no password (not recommended on a public link)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = p.parse_args()

    print("Loading AI models…")
    ENGINE = FaceSwapEngine(device=args.device)
    ENGINE.enhancer("gfpgan")  # warm up so the first job starts fast
    print(f"Models loaded. Running on {ENGINE.device.upper()}.")
    if ENGINE.device != "cuda":
        print("WARNING: no GPU detected – this will be VERY slow. See SETUP_GUIDE.md.")

    auth = None
    if not args.no_auth:
        password = os.environ.get("APP_PASSWORD") or secrets.token_urlsafe(6)
        auth = lambda u, pw: pw == password  # noqa: E731  (any username)
        print("\n" + "=" * 60)
        print(f"  LOGIN  ->  username: anything   password: {password}")
        print("=" * 60 + "\n")

    demo = build_ui()
    demo.queue(default_concurrency_limit=4)
    demo.launch(
        server_name="0.0.0.0",
        server_port=args.port,
        share=not args.no_share,
        auth=auth,
        auth_message="AI Face Swap – enter the password",
        max_file_size="4gb",
        allowed_paths=[str(OUTPUTS)],
        theme=gr.themes.Soft(primary_hue="indigo", secondary_hue="pink"),
        css=CSS,
        footer_links=[],
        pwa=True,
    )


if __name__ == "__main__":
    main()
