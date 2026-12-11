"""Download the AI models into ./models (about 1.6 GB). Safe to re-run: finished files are skipped."""

import hashlib
import os
import sys
import urllib.request
import zipfile
from pathlib import Path

MODELS_DIR = Path(os.environ.get("FACESWAP_MODELS", Path(__file__).resolve().parent / "models"))
FF = "https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/"

MODELS = {
    "inswapper_128.onnx": (
        [FF + "inswapper_128.onnx",
         "https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx"],
        "a290273ed497312095dac48cdef20feec9d5208298223dd01288ab202b54bea7",
    ),
    "gfpgan_1.4.onnx": ([FF + "gfpgan_1.4.onnx"],
                        "accc4757b26bdb89b32b4d3500d4f79c9dff97c1dd7c7104bf9dcb95e3311385"),
    "codeformer.onnx": ([FF + "codeformer.onnx"],
                        "21710e7ab61c82683576c428e9c1b6fe1ed419586b7b39e394c3449c294b550f"),
}
BUFFALO_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
BUFFALO_FILES = ["det_10g.onnx", "w600k_r50.onnx"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path):
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  downloading {url}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if total:
                sys.stdout.write(f"\r  {done / total * 100:5.1f}%  {done >> 20} / {total >> 20} MB")
                sys.stdout.flush()
    print()
    tmp.replace(dest)


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for name, (urls, digest) in MODELS.items():
        dest = MODELS_DIR / name
        if dest.exists() and sha256(dest) == digest:
            print(f"[ok] {name}")
            continue
        for url in urls:
            try:
                fetch(url, dest)
                if sha256(dest) != digest:
                    raise ValueError("checksum mismatch")
                print(f"[ok] {name}")
                break
            except Exception as e:
                print(f"  failed ({e}), trying next mirror")
                dest.unlink(missing_ok=True)
        else:
            sys.exit(f"Could not download {name}")

    if not all((MODELS_DIR / f).exists() for f in BUFFALO_FILES):
        zpath = MODELS_DIR / "buffalo_l.zip"
        fetch(BUFFALO_URL, zpath)
        with zipfile.ZipFile(zpath) as z:
            for member in z.namelist():
                base = os.path.basename(member)
                if base in BUFFALO_FILES:
                    (MODELS_DIR / base).write_bytes(z.read(member))
        zpath.unlink()
    print("[ok] det_10g.onnx, w600k_r50.onnx")
    print(f"All models are in {MODELS_DIR}")


if __name__ == "__main__":
    main()
