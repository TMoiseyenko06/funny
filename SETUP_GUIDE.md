# Setup Guide – AI Video Face Swap on vast.ai

This guide is written so that **a person or an AI agent (for example Claude Code)** can follow it from start to
finish. All the code is already in this repository. The job is: **rent a GPU on vast.ai, install, start the
web app, and give the user a link that works on their phone.**

---

## 0. TL;DR for an agent

```
GOAL: A running web app (mobile-friendly) at a public https link, protected by a password.
REPO: https://github.com/TMoiseyenko06/funny   (branch: claude/wonderful-ride-9lcvkr, or main once merged)

1. Rent:   1x RTX 3090, 40 GB disk, CUDA >= 12.4, image nvidia/cuda:12.4.1-runtime-ubuntu22.04, SSH
2. SSH in, then:
     git clone -b claude/wonderful-ride-9lcvkr https://github.com/TMoiseyenko06/funny.git
     cd funny
     bash setup_vast.sh          # ~5-10 min; must end with "OK: GPU is working."
     APP_PASSWORD='<pick one>' nohup bash start.sh > app.log 2>&1 &
     sleep 60; grep -E "gradio.live|LOGIN" app.log
3. Give the user the https://....gradio.live link + the password.
DONE WHEN: check_gpu.py prints "OK: GPU is working." AND the link opens the "AI Face Swap" page on a phone.
```

The rest of this guide explains every step and what to do if something goes wrong.

---

## 1. Which GPU and how much storage

| Item | Recommended | Minimum | Why |
|---|---|---|---|
| **GPU** | **1× RTX 3090 (24 GB)** | Any NVIDIA card with ≥ 8 GB VRAM (RTX 3060 12 GB, 3080, 4090, A4000, A5000, L4…) | The models use ~3–5 GB VRAM. A 3090 is the best value; a 4090 is faster but costs about twice as much. |
| **Number of GPUs** | 1 | 1 | The app uses one GPU. Extra GPUs are wasted money. |
| **Disk (container storage)** | **40 GB** | 30 GB | Python + CUDA libraries ≈ 4 GB, AI models ≈ 1.6 GB, plus your uploaded and output videos. You **cannot grow disk later** on vast.ai, so don't go too small. |
| **CUDA version (filter)** | **≥ 12.4** | 12.0 | Needed by the GPU build of ONNX Runtime. The setup script detects the driver and picks the right build (CUDA 12 or CUDA 13). |
| **RAM** | 16 GB+ | 8 GB | |
| **CPU** | 8+ cores | 4 cores | Video decoding/encoding (ffmpeg) runs on the CPU. |
| **Internet download** | ≥ 200 Mbps | 50 Mbps | First setup downloads ~5 GB. Uploading phone videos is faster too. |
| **Reliability** | ≥ 98 % | 95 % | Fewer surprise disconnects. |

**Rough speed (1080p video, GFPGAN enhancer on):**

| GPU | Speed | 1-min 30 fps clip (1800 frames) |
|---|---|---|
| RTX 4090 | ~20–30 frames/s | ~1–1.5 min |
| RTX 3090 | ~12–20 frames/s | ~2 min |
| RTX 3060 | ~6–10 frames/s | ~4 min |
| CPU only | ~0.3 frames/s | ~1.5 hours (don't do this) |

These are estimates; most of the time goes on the face enhancer. Set *Face enhancer = Off* for about twice the speed.

**Cost:** an RTX 3090 is usually about $0.15–0.35/hour (a 4090 is about $0.30–0.60/hour), plus a few cents/day for storage.
Setup plus a few test videos fits easily in **$1–3**. **Destroy the instance when finished** (stopped instances still pay for storage).

---

## 2. Rent the machine

### Option A – vast.ai website (easiest for a human)

1. Create an account at <https://cloud.vast.ai> and add credit ($5–10 is plenty).
2. Go to **Templates** and choose a plain CUDA/Ubuntu template, e.g. **"NVIDIA CUDA"** (vastai/base-image) or
   edit any template to use the image **`nvidia/cuda:12.4.1-runtime-ubuntu22.04`**.
   - Launch type: **SSH** (Jupyter also works – you get a terminal in the browser).
   - (Optional, for Option 2 in §5) add `-p 7860:7860` to **Docker options** to open the web-app port.
3. Set **Disk space** to **40 GB** (slider in the left panel) **before** renting.
4. Filters: GPU = **RTX 3090**, **#GPUs = 1**, **CUDA ≥ 12.4**, reliability ≥ 98 %, sort by price.
5. Click **RENT** on a cheap, reliable offer. Wait until the instance shows **Running**.
6. Click the **terminal / SSH** button on the instance to get the SSH command (looks like
   `ssh -p 41234 root@123.45.67.89 -L 8080:localhost:8080`) or open the Jupyter terminal.

### Option B – vast.ai command line (for an agent)

```bash
pip install vastai
vastai set api-key <API_KEY_FROM_https://cloud.vast.ai/account>

# find offers: 1x RTX 3090, >=40 GB disk, CUDA >= 12.4, reliable, fast internet; cheapest first
vastai search offers 'gpu_name=RTX_3090 num_gpus=1 disk_space>=40 cuda_vers>=12.4 reliability>0.98 inet_down>200 rentable=true' -o 'dph'

# rent one (use an ID from the first column)
vastai create instance <OFFER_ID> \
  --image nvidia/cuda:12.4.1-runtime-ubuntu22.04 \
  --disk 40 --ssh --direct \
  --env '-p 7860:7860'

vastai show instances          # wait until status = running
vastai ssh-url <INSTANCE_ID>   # gives ssh://root@IP:PORT
```

(An SSH key must be added in the vast.ai account → Keys page, or with `vastai create ssh-key`, before SSH works.)

If no RTX 3090 offers show up, use `gpu_name=RTX_4090` or `gpu_name=RTX_3090_Ti`, or remove `gpu_name` and add `gpu_ram>=10`.

---

## 3. Install (on the rented machine)

SSH in, then:

```bash
git clone -b claude/wonderful-ride-9lcvkr https://github.com/TMoiseyenko06/funny.git
cd funny
bash setup_vast.sh
```

> **Private repo?** If `git clone` asks for a password, either (a) make the repo public for the week, (b) use a GitHub
> personal access token: `git clone https://<TOKEN>@github.com/TMoiseyenko06/funny.git`, or (c) copy the files from
> your computer: `scp -P <PORT> -r funny root@<IP>:/root/`.

`setup_vast.sh` does everything automatically (~5–10 minutes):

1. Installs `ffmpeg` with apt.
2. Installs `uv` and creates a Python 3.12 virtualenv in `.venv` (it doesn't touch the system Python).
3. Reads the driver's CUDA version from `nvidia-smi` and installs the matching ONNX Runtime GPU build
   (`onnxruntime-gpu[cuda,cudnn]==1.26.0` for CUDA 12.x drivers, the newest version for CUDA 13+ drivers). The CUDA and cuDNN
   libraries come from pip, so the Docker image doesn't need them.
4. Downloads the models into `models/` (sha256-checked):
   - `inswapper_128.onnx`: the face-swap model
   - `gfpgan_1.4.onnx`, `codeformer.onnx`: face enhancers that sharpen the face
   - `det_10g.onnx`, `w600k_r50.onnx`: face detector and face recognizer (InsightFace buffalo_l)
5. Runs `check_gpu.py`. **The last lines must say `OK: GPU is working.`**

---

## 4. Start the web app

```bash
APP_PASSWORD='choose-a-password' nohup bash start.sh > app.log 2>&1 &
sleep 60
grep -E "gradio.live|LOGIN|Running on" app.log
```

You'll see something like:

```
  LOGIN  ->  username: anything   password: choose-a-password
* Running on public URL: https://abcd1234efgh.gradio.live
```

Open the **https://…gradio.live** link on a phone or laptop, type any username plus the password, and it's ready.

- It keeps running after you close SSH because of `nohup … &`.
- To stop it: `pkill -f app.py`
- To see logs: `tail -f app.log`
- The gradio.live link lasts 1 week and changes on every restart.

---

## 5. Other ways to reach it (if the gradio.live link doesn't work)

1. **Cloudflare tunnel** (also https, works on phones anywhere):
   `TUNNEL=cloudflare APP_PASSWORD='pw' nohup bash start.sh > app.log 2>&1 &` then
   `grep PUBLIC app.log` → `https://something.trycloudflare.com`
2. **Direct port** (needs `-p 7860:7860` set when renting):
   `TUNNEL=none APP_PASSWORD='pw' nohup bash start.sh > app.log 2>&1 &`.
   In the vast.ai console, click the instance's **IP/port** button to see which public port maps to 7860, then open
   `http://<PUBLIC_IP>:<MAPPED_PORT>`.
3. **SSH tunnel** (laptop only): `ssh -p <PORT> root@<IP> -L 7860:localhost:7860`, then open <http://localhost:7860>.

---

## 6. Using it (phone or desktop)

1. **Your video:** tap to pick a video from the camera roll (iPhone .mov/HEVC and portrait videos are fine).
2. **The new face:** a clear, front-facing photo. Optionally add 2–5 more photos of the same person for a better likeness.
3. **Who gets replaced:** tap **Find people in the video**, then tap the person to replace. (Or choose
   *The biggest face* / *Everyone in the video*.)
4. Tap **Preview one frame** to check the result in a few seconds.
5. Tap **Swap faces**. A progress bar shows the time left. When it's done, tap **Download video**.

The job keeps running on the server even if the phone locks or the tab closes. Open the **My results** tab
later to watch and download finished videos.

**Quality settings** (in the ⚙️ section):

| Setting | Default | Meaning |
|---|---|---|
| Face enhancer | GFPGAN | Sharpens the swapped face. CodeFormer restores more strongly. Off is ~2× faster. |
| Enhancer strength | 0.8 | 1.0 = fully enhanced; lower = more of the raw swap. |
| Output resolution | 1080p | "Original" keeps 4K videos at 4K (slower). |
| Video quality | High (CRF 17) | "Very high" = CRF 14. |
| Match strictness | 0.35 | Lower it if the person is missed in some frames; raise it if other people get swapped. |
| Anti-jitter | 0.5 | Smooths the face position between frames so it doesn't shake. |

### Command line (optional)

```bash
source .venv/bin/activate
python faceswap.py scan -v input.mp4                                   # saves people/person_0.jpg, person_1.jpg …
python faceswap.py -v input.mp4 -s new_face.jpg -t people/person_1.jpg -o out.mp4
python faceswap.py -v input.mp4 -s face1.jpg face2.jpg --mode all --enhancer codeformer -o out.mp4
python faceswap.py --help
```

Copy files to and from the server with `scp -P <PORT> file root@<IP>:/root/funny/` (and the reverse).

---

## 7. Verification checklist (for the agent)

Run these and confirm each one before telling the user it's done:

```bash
cd ~/funny   # or wherever it was cloned
nvidia-smi                                   # shows the GPU
.venv/bin/python check_gpu.py                # -> "OK: GPU is working."
ls -la models/                               # 5 .onnx files: inswapper_128, gfpgan_1.4, codeformer, det_10g, w600k_r50
pgrep -f app.py && grep -E "gradio.live|trycloudflare|LOGIN" app.log
curl -s -o /dev/null -w "%{http_code}\n" http://localhost:7860/   # 200 (the login page)
```

Optional end-to-end test with the CLI (makes a 3-second test clip, swaps every face and checks the output):

```bash
source .venv/bin/activate
ffmpeg -y -f lavfi -i testsrc=duration=3:size=1280x720:rate=30 -f lavfi -i sine=duration=3 -shortest /tmp/t.mp4
python faceswap.py -v /tmp/t.mp4 -s <ANY_FACE_PHOTO.jpg> --mode all -o /tmp/out.mp4   # testsrc has no faces -> runs, swaps 0 faces
ffprobe -v error -show_entries stream=codec_type -of csv /tmp/out.mp4                # video + audio present
```

For a real test, use any short video with a person in it plus a face photo, and check `frames_with_swap > 0`.

Then send the user: **the link, the password, and a reminder to destroy the instance when finished.**

---

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `check_gpu.py` says FAIL / app says "Running on CPU" | Run `nvidia-smi`. If it fails, the instance has no working GPU: destroy it and rent another. If it shows `CUDA Version: 12.x`, reinstall: `uv pip install --python .venv/bin/python --reinstall 'onnxruntime-gpu[cuda,cudnn]==1.26.0'`. With 11.x (old driver), rent a machine with CUDA ≥ 12.4. |
| `libcudnn` / `libcublas` not found | `uv pip install --python .venv/bin/python nvidia-cudnn-cu12 nvidia-cublas-cu12` (CUDA 12 driver), then restart the app. |
| No `gradio.live` link appears / "could not create share link" | Use `TUNNEL=cloudflare` or the direct port (§5). |
| "No face found in the photo" | Use a clearer, front-facing photo where the face is not tiny. |
| Selected person isn't swapped in some frames | Lower **Match strictness** (e.g. 0.25). |
| Other people get swapped too | Raise **Match strictness** (e.g. 0.45). |
| Face looks too smooth / plastic | Lower **Enhancer strength** to 0.5–0.6, or switch to CodeFormer. |
| Upload is slow from the phone | Phone 4K videos are big; record or trim to 1080p, or use Wi-Fi. |
| `No space left on device` | Delete old results: `rm outputs/*.mp4`. Gradio's upload cache is in `/tmp/gradio`, so `rm -rf /tmp/gradio/*` also helps. |
| Model download fails | Re-run `python download_models.py` (it resumes and tries a mirror for inswapper). |
| Port 7860 in use | `pkill -f app.py`, or `PORT=7861 bash start.sh`. |

---

## 9. How it works (for the project write-up)

For each frame of the video:

1. **Face detection:** SCRFD-10G (InsightFace) finds every face and 5 facial landmarks (eyes, nose, mouth corners).
2. **Face recognition:** ArcFace (ResNet-50 trained on WebFace600K) turns each face into a 512-number identity
   vector. The target person is chosen by **cosine similarity** to the person tapped in the UI. *Hysteresis*
   (a lower threshold for a face that was already being tracked) stops it flickering on and off when the head turns.
3. **Temporal smoothing:** the landmarks are smoothed with an adaptive moving average (strong smoothing for tiny
   jitter, none for real movement), so the new face doesn't shake.
4. **Face swap:** *inswapper_128* takes the aligned 128×128 target face and the source identity vector (from the
   photo; several photos are averaged) and generates the target face with the new identity, keeping its pose,
   expression and lighting. It's blended back into the frame with a feathered mask.
5. **Face restoration:** GFPGAN v1.4 (or CodeFormer) re-generates the face at 512×512 to add sharp detail
   (eyes, teeth, skin texture), which hides the low 128 px resolution of the swap model. It's blended in at a
   chosen strength.
6. **Video I/O:** ffmpeg decodes the video (handles phone HEVC, rotation, variable frame rate) and re-encodes it with
   H.264 (CRF 17) **with the original audio**. Decoding, AI processing and encoding run in parallel threads.

All models run on **ONNX Runtime with CUDA** (no PyTorch needed). The web UI is **Gradio** (mobile-responsive,
password-protected), and jobs run in background threads so a phone disconnecting doesn't kill the job.

**Files**

| File | What it is |
|---|---|
| `faceswap_core.py` | The engine: detector, recognizer, swapper, enhancer, tracking, video pipeline |
| `app.py` | Mobile-friendly web app |
| `faceswap.py` | Command-line tool |
| `download_models.py` | Downloads and verifies the models |
| `setup_vast.sh` | One-shot installer for vast.ai |
| `start.sh` | Starts the app with a public link |
| `check_gpu.py` | Checks that the GPU is actually used |

**Licences / ethics:** inswapper_128 is released by InsightFace for **non-commercial research only**. GFPGAN is
Apache-2.0 and CodeFormer is S-Lab (non-commercial). This is fine for a school project. Only use faces of people who
have agreed to it, and label results as AI-generated.
