"""Measure OmniVoice fp16 VRAM footprint (load + one generation)."""
import os
import torch

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from omnivoice import OmniVoice, VoiceClonePrompt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
torch.cuda.reset_peak_memory_stats()
model = OmniVoice.from_pretrained(os.path.join(ROOT, "model", "OmniVoice"), device_map="cuda:0", dtype=torch.float16, use_kernels=False)
torch.cuda.synchronize()
free0, total0 = torch.cuda.mem_get_info()
print("after load  allocated=%.0f MiB reserved=%.0f MiB  nvidia-used=%.0f MiB" % (
    torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20, (total0 - free0) / 2**20))
prompt = VoiceClonePrompt.load(os.path.join(ROOT, "model", "song_voice.pt"), map_location="cpu")
audios = model.generate(text="我现在要存钱到四十五万，公务员和国企是金饭碗，房子是最后的投资手段，我还要继续写我的诗，出我的书。",
                        language="zh", voice_clone_prompt=prompt, num_step=32, guidance_scale=2.0)
torch.cuda.synchronize()
free, total = torch.cuda.mem_get_info()
print("after gen   allocated=%.0f MiB reserved=%.0f MiB peak=%.0f MiB  nvidia-used=%.0f MiB  audio=%.2fs" % (
    torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20,
    torch.cuda.max_memory_allocated() / 2**20, (total - free) / 2**20, len(audios[0]) / model.sampling_rate))