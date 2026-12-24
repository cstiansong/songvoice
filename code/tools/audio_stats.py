"""轻量声学统计（仅 numpy）：F0 中位数、基频范围、频谱质心、响度，用来客观对照参考音与克隆音。

用法: python audio_stats.py <wav> [wav...]
"""
import sys
import wave

import numpy as np

SR = 24000


def read_wav(path):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    return x, sr


def frames(x, flen, hop):
    n = 1 + max(0, (len(x) - flen) // hop)
    idx = np.arange(flen)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def f0_track(x, sr, fmin=60, fmax=420, flen_ms=40, hop_ms=10):
    flen, hop = int(sr * flen_ms / 1000), int(sr * hop_ms / 1000)
    fr = frames(x, flen, hop)
    fr = fr - fr.mean(axis=1, keepdims=True)
    rms = np.sqrt((fr ** 2).mean(axis=1) + 1e-12)
    thr = max(np.percentile(rms, 20) * 2.0, 1e-3)
    lmin, lmax = int(sr / fmax), int(sr / fmin)
    wins = fr * np.hanning(flen)[None, :]
    spec = np.fft.rfft(wins, n=2 * flen, axis=1)
    ac = np.fft.irfft(np.abs(spec) ** 2, axis=1)[:, :flen]
    ac = ac / (ac[:, :1] + 1e-9)
    f0, cent = [], []
    for i in range(len(fr)):
        if rms[i] < thr:
            continue
        seg = ac[i, lmin:lmax]
        k = int(np.argmax(seg)) + lmin
        if ac[i, k] > 0.45:
            f0.append(sr / k)
            mag = np.abs(np.fft.rfft(wins[i], n=2 * flen))
            freqs = np.fft.rfftfreq(2 * flen, 1 / sr)
            cent.append(float((mag * freqs).sum() / (mag.sum() + 1e-9)))
    return np.array(f0), np.array(cent), float(20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9))


def main():
    for p in sys.argv[1:]:
        x, sr = read_wav(p)
        assert sr == SR, sr
        dur = len(x) / SR
        f0, cent, rms_db = f0_track(x, sr)
        if len(f0) == 0:
            print(f"{p}: dur={dur:.2f}s no voiced frames, rms={rms_db:.1f}dB")
            continue
        print(f"{p.split(chr(92))[-1]:26s} dur={dur:5.2f}s rms={rms_db:6.1f}dB  "
              f"F0 median={np.median(f0):6.1f}Hz (p10 {np.percentile(f0,10):5.1f} ~ p90 {np.percentile(f0,90):5.1f})  "
              f"centroid={np.mean(cent):5.0f}Hz  voiced={len(f0)/(dur*100)*100:.0f}%")


if __name__ == "__main__":
    main()