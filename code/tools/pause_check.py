"""Measure internal silence gaps of a wav (energy VAD) to verify a pause exists."""
import sys

import numpy as np
import soundfile as sf

FRAME = 0.02  # 20 ms


def gaps(path, thresh_db=35.0, min_gap=0.10):
    wav, sr = sf.read(path)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    hop = int(sr * FRAME)
    n = len(wav) // hop
    rms = np.array([np.sqrt(np.mean(wav[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
    db = 20 * np.log10(rms + 1e-12)
    peak = db.max()
    voiced = db > (peak - thresh_db)
    out = []
    i = 0
    while i < n:
        if not voiced[i]:
            j = i
            while j < n and not voiced[j]:
                j += 1
            start, dur = i * FRAME, (j - i) * FRAME
            if dur >= min_gap and start > 0.05 and (n - j) * FRAME > 0.05:
                out.append((start, dur))
            i = j
        else:
            i += 1
    return len(wav) / sr, out


for p in sys.argv[1:]:
    dur, g = gaps(p)
    print("%-34s dur=%5.2fs  internal gaps: %s" % (p.split("\\")[-1], dur,
          ", ".join("%.2fs@%.2fs" % (d, s) for s, d in g) or "none"))