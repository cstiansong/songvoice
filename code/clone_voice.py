"""songvoice · OmniVoice zero-shot voice cloning CLI (follows the project README).

Examples
--------
# 1) clone straight from a reference clip (Whisper auto-transcribes ref_text)
python code/clone_voice.py --ref_audio data/ref/cand_v01.wav \
    --text "对，我现在要存钱到四十五万。" --out data/samples/demo.wav

# 2) save the encoded prompt once and reuse it
python code/clone_voice.py --ref_audio data/ref/cand_v01.wav --prompt_out model/song_voice.pt
python code/clone_voice.py --prompt_in model/song_voice.pt --text "..." --out out.wav

# 3) only transcribe the reference (sanity check before cloning)
python code/clone_voice.py --ref_audio data/ref/cand_v01.wav --transcribe_only
"""
import argparse
import logging
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

# transformers 5.27 tries to pull optional Hub kernels (kernels-community/rotary, ...)
# on model load; this project runs fully offline against local weights, so disable it.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = os.path.join(PROJECT, "model", "OmniVoice")
DEFAULT_ASR = os.path.join(PROJECT, "model", "whisper-large-v3-turbo")


def build_parser():
    p = argparse.ArgumentParser(description="songvoice OmniVoice voice-clone CLI")
    p.add_argument("--model_dir", default=DEFAULT_MODEL)
    p.add_argument("--asr_dir", default=DEFAULT_ASR)
    p.add_argument("--ref_audio", default=None)
    p.add_argument("--ref_text", default=None)
    p.add_argument("--text", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--prompt_in", default=None, help="VoiceClonePrompt .pt to reuse")
    p.add_argument("--prompt_out", default=None, help="save VoiceClonePrompt .pt here")
    p.add_argument("--language", default="中文", help="language name or code for target text")
    p.add_argument("--num_step", type=int, default=32)
    p.add_argument("--guidance_scale", type=float, default=2.0)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    p.add_argument("--transcribe_only", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    return p


def main():
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO, force=True)
    a = build_parser().parse_args()
    if a.seed is not None:
        torch.manual_seed(a.seed)

    from omnivoice import OmniVoice, VoiceClonePrompt

    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[a.dtype]

    t0 = time.time()
    # use_kernels=False: transformers 5.27 would otherwise try to pull optional
    # kernels-community/rotary from the Hub (we run fully offline against local weights).
    model = OmniVoice.from_pretrained(a.model_dir, device_map=a.device, dtype=dtype, use_kernels=False)
    logging.info("model loaded from %s in %.1fs (dtype=%s, device=%s)", a.model_dir, time.time() - t0, a.dtype, a.device)

    # Whisper is only needed when ref_text is missing or --transcribe_only.
    need_asr = a.transcribe_only or (a.prompt_in is None and a.ref_text is None)
    if need_asr:
        model.load_asr_model(a.asr_dir, device=a.device)

    if a.transcribe_only:
        assert a.ref_audio, "--transcribe_only needs --ref_audio"
        print("TRANSCRIPT:", model.transcribe(a.ref_audio))
        return

    prompt = None
    if a.prompt_in:
        prompt = VoiceClonePrompt.load(a.prompt_in, map_location="cpu")
        logging.info("reused VoiceClonePrompt %s", a.prompt_in)
    else:
        assert a.ref_audio, "need --ref_audio or --prompt_in"
        t1 = time.time()
        prompt = model.create_voice_clone_prompt(ref_audio=a.ref_audio, ref_text=a.ref_text)
        logging.info("voice prompt built from %s in %.1fs", a.ref_audio, time.time() - t1)
        if a.prompt_out:
            os.makedirs(os.path.dirname(os.path.abspath(a.prompt_out)), exist_ok=True)
            prompt.save(a.prompt_out)
            logging.info("saved prompt -> %s", a.prompt_out)

    if not a.text:
        return

    t2 = time.time()
    audios = model.generate(
        text=a.text,
        language=a.language,
        voice_clone_prompt=prompt,
        num_step=a.num_step,
        guidance_scale=a.guidance_scale,
        speed=a.speed,
    )
    wav = np.asarray(audios[0], dtype=np.float32)
    out = a.out or "out.wav"
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    sf.write(out, wav, model.sampling_rate)
    logging.info("generated %.2fs audio in %.1fs -> %s", len(wav) / model.sampling_rate, time.time() - t2, out)


if __name__ == "__main__":
    main()