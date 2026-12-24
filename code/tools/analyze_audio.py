"""Simple energy-based speech segmentation for the extracted 24 kHz mono WAVs.

Usage: python analyze_audio.py <wav> [more.wav ...]
Prints total duration, speech ratio, and candidate speech regions (start,end,dur,rms_db).
"""
import sys
import wave

import numpy as np

FRAME_MS = 20
SR = 24000


def load_wav(path):
    with wave.open(path, "rb") as w:
        assert w.getframerate() == SR and w.getnchannels() == 1, (w.getframerate(), w.getnchannels())
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return data


def frame_rms_db(x, frame=480):
    n = len(x) // frame
    f = x[: n * frame].reshape(n, frame)
    rms = np.sqrt((f ** 2).mean(axis=1) + 1e-12)
    return 20 * np.log10(rms + 1e-12)


def main():
    for path in sys.argv[1:]:
        x = load_wav(path)
        dur = len(x) / SR
        db = frame_rms_db(x)
        # adaptive threshold: floor = 20th percentile, peak = 95th percentile
        floor = np.percentile(db, 20)
        peak = np.percentile(db, 95)
        thr = max(floor + 10, peak - 22)
        active = db > thr
        # merge gaps < 0.35 s
        gap = int(350 / FRAME_MS)
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            print(f"{path}: no active frames, floor={floor:.1f} peak={peak:.1f}")
            continue
        segs = []
        s = idx[0]
        prev = idx[0]
        for i in idx[1:]:
            if i - prev > gap:
                segs.append((s, prev + 1))
                s = i
            prev = i
        segs.append((s, prev + 1))
        # drop tiny segments (<0.3s)
        segs = [(a, b) for a, b in segs if (b - a) * FRAME_MS / 1000 >= 0.3]
        speech_sec = sum((b - a) for a, b in segs) * FRAME_MS / 1000
        print(f"== {path}")
        print(f"   dur={dur:.1f}s  floor={floor:.1f}dB peak={peak:.1f}dB thr={thr:.1f}dB  speech={speech_sec:.1f}s ({speech_sec/dur*100:.0f}%)  segs={len(segs)}")
        for a, b in segs:
            t0, t1 = a * FRAME_MS / 1000, b * FRAME_MS / 1000
            mean_db = float(db[a:b].mean())
            print(f"   {t0:7.2f} -> {t1:7.2f}  ({t1 - t0:5.2f}s)  mean {mean_db:6.1f} dB")


if __name__ == "__main__":
    main()