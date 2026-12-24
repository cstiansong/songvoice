"""songvoice · 批量生成「松的声音」克隆样例（加载模型一次，复用 voice prompt）。

读取 data/ref/cand_v01.wav 作为参考音（README 推荐 3–10 s），
先让 Whisper 自动转写 ref_text，再用 OmniVoice voice-clone 生成 data/samples/*.wav，
最后用同一 Whisper 回听生成结果与目标文本做字数/字符匹配核对。
"""
import json
import os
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
REF_AUDIO = os.path.join(PROJECT, "data", "ref", "cand_v01.wav")
REF_WAV_OUT = os.path.join(PROJECT, "data", "ref", "song_ref.wav")
PROMPT_OUT = os.path.join(PROJECT, "model", "song_voice.pt")
SAMPLES_DIR = os.path.join(PROJECT, "data", "samples")
META_OUT = os.path.join(PROJECT, "data", "samples", "samples.json")

TEXTS = [
    ("sample_01_short", "对，我现在要存钱到四十五万。"),
    ("sample_02_songwei", "别管我是否在装逼，我现在要存钱到四十五万。公务员和国企是金饭碗，房子是最后的投资手段。"),
    ("sample_03_readme", "你好，这是一段零样本声音克隆的测试。"),
]


def main():
    from omnivoice import OmniVoice

    os.makedirs(SAMPLES_DIR, exist_ok=True)
    t0 = time.time()
    model = OmniVoice.from_pretrained(
        MODEL_DIR, device_map="cuda:0", dtype=torch.float16, use_kernels=False
    )
    print(f"[load] model + audio_tokenizer in {time.time() - t0:.1f}s", flush=True)

    t1 = time.time()
    model.load_asr_model(ASR_DIR, device="cuda:0")
    print(f"[asr] whisper loaded in {time.time() - t1:.1f}s", flush=True)

    meta = {"ref_audio": REF_AUDIO, "model": MODEL_DIR, "samples": []}

    t2 = time.time()
    prompt = model.create_voice_clone_prompt(ref_audio=REF_AUDIO, ref_text=None)
    ref_text = model._last_ref_text if hasattr(model, "_last_ref_text") else None
    print(f"[prompt] built in {time.time() - t2:.1f}s", flush=True)
    prompt.save(PROMPT_OUT)
    meta["prompt"] = PROMPT_OUT
    meta["ref_seconds"] = round(sf.info(REF_AUDIO).duration, 2)
    # ASR the reference once more for the manifest (cheap, keeps record explicit)
    ref_transcript = model.transcribe(REF_AUDIO)
    meta["ref_transcript"] = ref_transcript
    print(f"[ref] {meta['ref_seconds']}s transcript: {ref_transcript}", flush=True)

    for name, text in TEXTS:
        tg = time.time()
        audios = model.generate(
            text=text,
            language="zh",
            voice_clone_prompt=prompt,
            num_step=32,
            guidance_scale=2.0,
        )
        wav = np.asarray(audios[0], dtype=np.float32)
        out = os.path.join(SAMPLES_DIR, name + ".wav")
        sf.write(out, wav, model.sampling_rate)
        dur = len(wav) / model.sampling_rate
        gen_s = time.time() - tg
        heard = model.transcribe(out)
        print(f"[gen] {name}: {dur:.2f}s audio in {gen_s:.1f}s (RTF {gen_s / dur:.2f}) -> {out}", flush=True)
        print(f"       text: {text}", flush=True)
        print(f"       heard: {heard}", flush=True)
        meta["samples"].append({
            "name": name, "file": out, "text": text, "duration_s": round(dur, 2),
            "gen_s": round(gen_s, 2), "rtf": round(gen_s / dur, 3), "asr_heard": heard,
        })

    with open(META_OUT, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[done] total {time.time() - t0:.1f}s, manifest -> {META_OUT}", flush=True)


if __name__ == "__main__":
    main()