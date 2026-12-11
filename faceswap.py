"""
Command-line face swap.

Examples
--------
  # replace one specific person (give a photo of the person to replace)
  python faceswap.py -v input.mp4 -s new_face.jpg -t person_to_replace.jpg -o out.mp4

  # find the people in a video first; saves people/person_0.jpg, person_1.jpg, ...
  python faceswap.py scan -v input.mp4
  python faceswap.py -v input.mp4 -s new_face.jpg -t people/person_1.jpg -o out.mp4

  # replace every face, or just the biggest one
  python faceswap.py -v input.mp4 -s new_face.jpg --mode all -o out.mp4

  # swap a face in a photo
  python faceswap.py -v group.jpg -s new_face.jpg -o out.jpg
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

from faceswap_core import FaceSwapEngine, SwapSettings, read_image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}


def cmd_scan(args):
    engine = FaceSwapEngine(device=args.device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    people = engine.scan_people(args.video)
    if not people:
        print("No faces found.")
        return
    for i, (crop, _, count) in enumerate(people):
        cv2.imwrite(str(out / f"person_{i}.jpg"), crop)
        print(f"person_{i}.jpg  (seen in {count} sampled frames)")
    print(f"Saved to {out}/  ->  pass one with  -t {out}/person_N.jpg")


def cmd_swap(args):
    engine = FaceSwapEngine(device=args.device)
    print(f"Running on: {engine.device.upper()}")
    sources = [read_image(p) for p in args.source]
    identity = engine.identity_from_images(sources)
    reference = None
    mode = args.mode
    if args.target:
        reference = engine.identity_from_images([read_image(p) for p in args.target])
        mode = "reference"
    elif mode == "reference":
        print("No --target photo given: replacing the largest face. (Use -t to pick a person.)")
        mode = "largest"

    settings = SwapSettings(
        mode=mode, similarity=args.similarity, enhancer=args.enhancer, enhance_blend=args.blend,
        smoothing=args.smoothing, max_height=args.max_height, crf=args.crf, preset=args.preset,
    )

    if Path(args.video).suffix.lower() in IMAGE_EXT:
        img = read_image(args.video)
        out, n = engine.swap_image(img, identity, reference, settings)
        cv2.imwrite(args.output, out)
        print(f"Swapped {n} face(s) -> {args.output}")
        return

    def progress(done, total, elapsed):
        fps = done / max(elapsed, 1e-6)
        if total:
            eta = (total - done) / max(fps, 1e-6)
            sys.stdout.write(f"\r  {done}/{total} frames  {done / total * 100:5.1f}%  {fps:5.1f} fps  ETA {eta:5.0f}s ")
        else:
            sys.stdout.write(f"\r  {done} frames  {fps:5.1f} fps ")
        sys.stdout.flush()

    stats = engine.process_video(args.video, args.output, identity, reference, settings, progress=progress)
    print(f"\nDone -> {args.output}\n{stats}")
    if stats["frames_with_swap"] == 0:
        print("WARNING: no face was swapped. Try --similarity 0.25, or a clearer --target photo.")


def main():
    p = argparse.ArgumentParser(description="AI video face swap", formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("command", nargs="?", default="swap", choices=["swap", "scan"])
    p.add_argument("-v", "--video", required=True, help="input video (or image)")
    p.add_argument("-s", "--source", nargs="+", help="photo(s) of the NEW face; several photos of the same person improve likeness")
    p.add_argument("-t", "--target", nargs="+", help="photo(s) of the person in the video to REPLACE")
    p.add_argument("-o", "--output", default="output.mp4")
    p.add_argument("--mode", default="reference", choices=["reference", "all", "largest"])
    p.add_argument("--enhancer", default="gfpgan", choices=["gfpgan", "codeformer", "none"])
    p.add_argument("--blend", type=float, default=0.8, help="face enhancer strength 0..1")
    p.add_argument("--similarity", type=float, default=0.35, help="how closely a face must match --target (0..1)")
    p.add_argument("--smoothing", type=float, default=0.5, help="anti-jitter strength 0..0.9")
    p.add_argument("--max-height", type=int, default=0, help="downscale to this height, e.g. 1080 (0 = original)")
    p.add_argument("--crf", type=int, default=17, help="video quality, lower = better (14-23)")
    p.add_argument("--preset", default="medium", help="x264 preset (faster/medium/slow)")
    p.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    p.add_argument("--out-dir", default="people", help="(scan) where to save the face thumbnails")
    args = p.parse_args()

    t = time.time()
    if args.command == "scan":
        cmd_scan(args)
    else:
        if not args.source:
            p.error("--source is required")
        cmd_swap(args)
    print(f"Total time {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
