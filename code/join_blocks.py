# -*- coding: utf-8 -*-
"""把逐段生成的分段 wav 按"语义块"拼成几条可以直接发的语音。

为什么还要再合一次：QQ 语音条一条别太长（60 s 是硬上限，实际 45 s 以上就不适合听），
但一条一句又太碎。折中成 3 条左右，每条 30–40 s，切点放在语气转折处。

用法：
  python join_blocks.py --seg_dir data/samples/qingshu_segs --out_dir data/samples/qingshu_qq ^
      --blocks 1-4,5-6,7-8 --join 0.55 --edge 0.25
"""
import argparse
import os

import numpy as np
import soundfile as sf


def fade(x, sr, d=0.01):
    k = max(1, int(d * sr))
    if x.size < 2 * k:
        return x
    ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
    x = x.copy()
    x[:k] *= ramp
    x[-k:] *= ramp[::-1]
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seg_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--blocks", required=True, help='如 "1-4,5-6,7-8"（1 基、闭区间）')
    p.add_argument("--join", type=float, default=0.55, help="块内段间静音（秒）")
    p.add_argument("--edge", type=float, default=0.25, help="每条开头结尾留白（秒）")
    p.add_argument("--name", default="qingshu")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    sr = None
    made = []
    for bi, part in enumerate(a.blocks.split(","), start=1):
        lo, hi = (int(v) for v in part.strip().split("-"))
        pieces = []
        for i in range(lo, hi + 1):
            path = os.path.join(a.seg_dir, f"seg{i:02d}.wav")
            w, s = sf.read(path, dtype="float32")
            sr = sr or s
            assert s == sr, f"{path} 采样率不一致"
            pieces.append(fade(w, sr))
        gap = np.zeros(int(a.join * sr), dtype=np.float32)
        audio = np.zeros(int(a.edge * sr), dtype=np.float32)
        for i, w in enumerate(pieces):
            if i:
                audio = np.concatenate([audio, gap])
            audio = np.concatenate([audio, w])
        audio = np.concatenate([audio, np.zeros(int(a.edge * sr), dtype=np.float32)])
        peak = np.abs(audio).max()
        if peak > 0:
            audio = audio / peak * 0.95
        out = os.path.join(a.out_dir, f"{a.name}_{bi:02d}.wav")
        sf.write(out, audio, sr)
        print(f"{out}  seg{lo}-{hi}  {audio.size / sr:.2f}s")
        made.append(out)
    print("total blocks:", len(made))


if __name__ == "__main__":
    main()