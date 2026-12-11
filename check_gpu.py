"""Verify that ONNX Runtime can really use the GPU (runs a tiny model on CUDA)."""
import sys

import numpy as np

from faceswap_core import MODELS_DIR, get_providers, make_session

providers = get_providers("auto")
names = [p[0] if isinstance(p, tuple) else p for p in providers]
print("ONNX Runtime providers:", names)
if "CUDAExecutionProvider" not in names:
    sys.exit("FAIL: CUDAExecutionProvider not available -> GPU is NOT being used.")
sess = make_session(MODELS_DIR / "det_10g.onnx", providers)
used = sess.get_providers()
sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 640, 640), np.float32)})
print("Session is using:", used)
if used[0] != "CUDAExecutionProvider":
    sys.exit("FAIL: CUDA provider failed to initialise (driver/CUDA/cuDNN mismatch).")
print("OK: GPU is working.")
