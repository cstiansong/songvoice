"""Lengthen the internal pause of a generated clip (post-process, keeps prosody).

Usage: python extend_pause.py in.wav out.wav [target_pause_seconds] [search_lo] [search_hi]
"""
import sys

import numpy as np
import soundfile as sf

src, dst = sys.argv[1], sys.argv[2]
target = float(sys.argv[3]) if len(sys.argv) > 3 else 0.55
lo = float(sys.argv[4]) if len(sys.argv) > 4 else 0.10
hi = float(sys.argv[5]) if len(sys.argv) > 5 else 0.60

wav, sr = sf.read(src)
if wav.ndim > 1:
    wav = wav.mean(axis=1)

FRAME = 0.02
hop = int(sr * FRAME)
n = len(wav) // hop
rms = np.array([np.sqrt(np.mean(wav[i * hop:(i + 1) * hop] ** 2) + 1e-12) for i in range(n)])
db = 20 * np.log10(rms)
peak = db.max()

# quiet frames inside the search window
i0, i1 = int(lo * n), int(hi * n)
quiet = db < (peak - 22)
best = (0, 0)  # (start_frame, length)
i = i0
while i < i1:
    if quiet[i]:
        j = i
        while j < n and quiet[j]:
            j += 1
        if (j - i) > best[1]:
            best = (i, j - i)
        i = j
    else:
        i += 1

if best[1] == 0:
    print("no internal quiet run found; writing copy")
    sf.write(dst, wav, sr)
    sys.exit(0)

start, length = best
cur = length * FRAME
insert = max(0.0, target - cur)
center = int((start + length / 2) * hop)

print("quiet run at %.2fs, %.2fs -> target %.2fs, insert %.2fs" % (start * FRAME, cur, target, insert))

fade = int(sr * 0.01)
fade = min(fade, max(1, min(center, len(wav) - center)))
ramp = np.linspace(0, 1, fade)
left = wav[:center].copy()
right = wav[center:].copy()
left[-fade:] *= 1 - ramp
right[:fade] *= ramp
out = np.concatenate([left, np.zeros(int(sr * insert), dtype=wav.dtype), right])
out = np.clip(out, -1.0, 1.0)
sf.write(dst, out, sr)
print("wrote %s  new duration %.2fs" % (dst, len(out) / sr))