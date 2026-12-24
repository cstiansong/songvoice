# -*- coding: utf-8 -*-
"""分段朗读长文：按段生成 + 控制段间停顿时长 + 拼成一条。

为什么不直接整篇丢给 model.generate：
  1) 整篇会触发 auto-chunk（audio_chunk_threshold=30s，按 audio_chunk_duration=15s
     在标点处切），切点由字符数比例决定，语气在每个切点重置，段间静音也固定；
  2) 逐段生成可以让"段"落在语义边界上（本脚本按空行/换行切段，一段一句群），
     并且每段之间插入我们指定的停顿（句号 0.3s 还是段落 0.8s，自己定）；
  3) 还能逐段回听、逐段重生成，某段读坏了不用整篇重跑。

用法：
  python gen_paragraphs.py --prompt_in model/song_voice.pt \
      --text_file data/texts/qingshu_20220709.txt \
      --out data/samples/qingshu_full.wav --seg_dir data/samples/qingshu_segs \
      --pause 0.55 --long_pause 0.9 --last_idx -1 --seed 20221223
"""
import argparse
import os
import time

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import soundfile as sf
import torch


def trim(x, sr, margin=0.06, rel_db=-38.0):
    """掐掉首尾静音，保留 margin 秒的呼吸。"""
    if x.size == 0:
        return x
    win = max(1, int(0.02 * sr))
    n = x.size // win
    if n < 2:
        return x
    frames = x[: n * win].reshape(n, win)
    rms = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1) + 1e-12)
    peak = rms.max()
    thr = peak * (10 ** (rel_db / 20.0))
    voiced = np.where(rms >= thr)[0]
    if voiced.size == 0:
        return x
    s = max(0, int(voiced[0] * win - margin * sr))
    e = min(x.size, int((voiced[-1] + 1) * win + margin * sr))
    return x[s:e]


def fade(x, sr, d=0.01):
    """10ms 淡入淡出，避免拼接点爆音。"""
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
    p.add_argument("--model_dir", default=os.path.join(PROJECT, "model", "OmniVoice"))
    p.add_argument("--prompt_in", default=os.path.join(PROJECT, "model", "song_voice.pt"))
    p.add_argument("--text_file", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seg_dir", default=None, help="每段单独存一份 wav，便于逐段验收")
    p.add_argument("--language", default="中文")
    p.add_argument("--num_step", type=int, default=32)
    p.add_argument("--guidance_scale", type=float, default=2.0)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=20221223)
    p.add_argument("--pause", type=float, default=0.55, help="段间静音（秒，插入值）")
    p.add_argument("--long_pause", type=float, default=0.9, help="长停顿（秒，插入值）")
    p.add_argument("--long_before", type=int, default=-1,
                   help="在哪一段之前用 long_pause（0 基下标，-1 表示最后一段）")
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()

    with open(a.text_file, encoding="utf-8") as f:
        segs = [ln.strip() for ln in f if ln.strip()]
    assert segs, "text_file 是空的"

    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

    from omnivoice import OmniVoice, VoiceClonePrompt

    model = OmniVoice.from_pretrained(
        a.model_dir, device_map=a.device, dtype=torch.float16, use_kernels=False
    )
    prompt = VoiceClonePrompt.load(a.prompt_in, map_location="cpu")
    sr = model.sampling_rate
    print(f"model ready, sr={sr}, segments={len(segs)}", flush=True)

    if a.seg_dir:
        os.makedirs(a.seg_dir, exist_ok=True)

    pieces = []
    for i, text in enumerate(segs):
        torch.manual_seed(a.seed + i)  # 同 seed 起点，段间音色更一致
        t0 = time.time()
        wav = np.asarray(
            model.generate(
                text=text,
                language=a.language,
                voice_clone_prompt=prompt,
                num_step=a.num_step,
                guidance_scale=a.guidance_scale,
                speed=a.speed,
            )[0],
            dtype=np.float32,
        )
        wav = fade(trim(wav, sr), sr)
        if a.seg_dir:
            sf.write(os.path.join(a.seg_dir, f"seg{i + 1:02d}.wav"), wav, sr)
        print(
            f"  seg{i + 1:02d} {len(text):3d}字 {wav.size / sr:5.2f}s "
            f"gen={time.time() - t0:4.1f}s  {text[:16]}…",
            flush=True,
        )
        pieces.append(wav)

    long_idx = len(segs) - 1 if a.long_before < 0 else a.long_before
    out = []
    for i, w in enumerate(pieces):
        if i > 0:
            gap = a.long_pause if i == long_idx else a.pause
            out.append(np.zeros(int(gap * sr), dtype=np.float32))
        out.append(w)
    audio = np.concatenate(out)

    audio = audio / max(1e-6, np.abs(audio).max()) * 0.95
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sf.write(a.out, audio, sr)
    print(f"wrote {a.out}  total {audio.size / sr:.2f}s", flush=True)


if __name__ == "__main__":
    main()