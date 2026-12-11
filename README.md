# 🎭 AI Video Face Swap

Replace a chosen person's face in a video with the face from a photo. It's built for high quality: InsightFace
detection and recognition, inswapper_128 for the swap, GFPGAN/CodeFormer to restore the face, temporal smoothing
against jitter, and the original audio is kept. It runs on a vast.ai GPU, and the web app works on phones.

**→ Full setup instructions (GPU choice, storage, install, troubleshooting): [SETUP_GUIDE.md](SETUP_GUIDE.md)**

## Quick start (on a Linux machine with an NVIDIA GPU)

> **vast.ai:** when renting, put `-p 7860:7860` in the template's Docker options **before** creating the instance.
> Ports can't be added to an instance later. Details are in [SETUP_GUIDE.md](SETUP_GUIDE.md) §2.1.

```bash
git clone -b claude/wonderful-ride-9lcvkr https://github.com/TMoiseyenko06/funny.git
cd funny
bash setup_vast.sh                       # installs everything and downloads the models (~1.6 GB)
APP_PASSWORD='my-password' bash start.sh # prints a public https://xxxx.gradio.live link
```

Open the link on your phone, then: upload a video → upload a face photo → **Find people** → tap who to replace →
**Preview** → **Swap faces** → **Download**.

## Command line

```bash
source .venv/bin/activate
python faceswap.py scan -v input.mp4                                   # thumbnails of everyone in the video
python faceswap.py -v input.mp4 -s new_face.jpg -t people/person_1.jpg -o out.mp4
python faceswap.py --help
```

Only use faces of people who have agreed to it. inswapper_128 is licensed for non-commercial research use only.
