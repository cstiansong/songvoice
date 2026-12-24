"""songvoice · 三个参考片段横向对比：同一句话分别用 cand_v01/v02/v03 克隆。

输出 data/samples/refcmp_v0X.wav + data/samples/refcmp.json（转写、时长、RTF、基频统计）。
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(PROJECT, "model", "OmniVoice")
ASR_DIR = os.path.join(PROJECT, "model", "whisper-large-v3-turbo")
REF_DIR = os.path.join(PROJECT, "data", "ref")
OUT_DIR = os.path.join(PROJECT, "data", "samples")
TEXT = "你好，这是一段零样本声音克隆的测试。"
REFS = ["cand_v01.wav", "cand_v02.wav", "cand_v03.wav"]


def main():
    from omnivoice import OmniVoice

    model = OmniVoice.from_pretrained(
        MODEL_DIR, device_map="cuda:0", dtype=torch.float16, use_kernels=False
    )
    model.load_asr_model(ASR_DIR, device="cuda:0")
    meta = []
    for ref in REFS:
        path = os.path.join(REF_DIR, ref)
        tag = os.path.splitext(ref)[0].replace("cand_", "")
        t0 = time.time()
        prompt = model.create_voice_clone_prompt(ref_audio=path, ref_text=None)
        ref_text = model.transcribe(path)
        dur_ref = sf.info(path).duration
        audios = model.generate(text=TEXT, language="zh", voice_clone_prompt=prompt,
                                num_step=32, guidance_scale=2.0)
        wav = np.asarray(audios[0], dtype=np.float32)
        out = os.path.join(OUT_DIR, f"refcmp_{tag}.wav")
        sf.write(out, wav, model.sampling_rate)
        dur = len(wav) / model.sampling_rate
        heard = model.transcribe(out)
        meta.append({"ref": ref, "ref_s": round(dur_ref, 2), "ref_transcript": ref_text,
                     "out": out, "dur_s": round(dur, 2), "gen_s": round(time.time() - t0, 2),
                     "rtf": round((time.time() - t0) / dur, 3), "heard": heard})
        print(f"[{tag}] ref {dur_ref:.1f}s {ref_text}\n      -> {dur:.2f}s in {time.time()-t0:.1f}s heard: {heard}", flush=True)

    with open(os.path.join(OUT_DIR, "refcmp.json"), "w", encoding="utf-8") as f:
        json.dump({"text": TEXT, "items": meta}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()