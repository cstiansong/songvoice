"""ASR check for long clips (>30 s): chunked Whisper transcription."""
import os
import sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import torch
from transformers import pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ASR = os.path.join(ROOT, "model", "whisper-large-v3-turbo")

pipe = pipeline("automatic-speech-recognition", model=ASR, device="cuda:0", torch_dtype=torch.float16)
out = pipe(sys.argv[1], chunk_length_s=28, stride_length_s=4, return_timestamps=True)
print("TRANSCRIPT:", out["text"])
for c in out.get("chunks", []):
    ts = c["timestamp"]
    print("  [%5.1f -> %5.1f] %s" % (ts[0] or 0, ts[1] or 0, c["text"]))