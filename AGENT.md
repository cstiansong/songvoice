# AGENT.md — 给 AI Agent 的执行手册

> 你（Agent）要做的只有一件事：**给定一段中文文本，用「松」的声音输出 wav，并且听起来像同一个人在自然朗读。**
> 声音本身已经固定（`model/song_voice.pt` + `data/ref/song_ref.wav`），不要重新挑参考音、不要改 seed 试运气。
> 这份手册是踩过坑之后的操作规范，按它走能一次过。

---

## 0. 开工前自检（30 秒，别跳）

```powershell
# Windows PowerShell
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader   # 需要 ~2.5 GB 空闲
Test-Path model/OmniVoice, model/whisper-large-v3-turbo, model/song_voice.pt, data/ref/song_ref.wav
python -c "import torch, transformers, omnivoice; print(torch.__version__, transformers.__version__)"
```

```bash
# Linux / macOS
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader
ls model/OmniVoice model/whisper-large-v3-turbo model/song_voice.pt data/ref/song_ref.wav
python -c "import torch, transformers, omnivoice; print(torch.__version__, transformers.__version__)"
```

任一项缺失 → 先按 README「权重」补，不要跳过直接跑（会报 `OSError: not a local folder`）。

---

## 1. 决策树：用哪个脚本

```
要念的东西
├─ ≤ 30 s（约 150 字以内），一次说完 ────────────→ code/clone_voice.py
├─ 长文 / 多段 / 有语气层次 ────────────────────→ code/gen_paragraphs.py
│   └─ 需要拆成多条（单条 ≤ 60 s）──────────────→ 再跑 code/join_blocks.py 并条
├─ 只想听某个候选参考音像不像 ───────────────────→ code/compare_refs.py
└─ 已经有一段音，只是某一处停顿太短 ─────────────→ code/tools/extend_pause.py（不要重生成）
```

**铁律：不要整篇丢 `model.generate`。** 超过 30 s 会触发上游 auto-chunk（`audio_chunk_threshold=30s`、
`audio_chunk_duration=15s`），按字符比例在标点处切、每段语气重置，听起来像三个人接力。

---

## 2. 标准流程 A：一句话

```bash
python code/clone_voice.py \
  --prompt_in model/song_voice.pt \
  --text "大家好，我是田松，我是一个诗人作家。" \
  --language zh \
  --out data/samples/hello.wav
```

- 参数用默认（`num_step=32`、`guidance_scale=2.0`、`fp16`、`seed=20221223`），**不要自己调大 num_step**：
  32→64 听感提升极小，时间翻倍。
- 想改语气快慢用 `--speed 0.95/1.05`，改完必须回听（见第 4 节）。
- `--language` 写 **`zh`**，写「中文」会报 `Language '中文' is not recognized` 并退回无语种。

## 3. 标准流程 B：长文（分段 → 并条）

1）准备文本：**一行一句**，空行表示更大的停顿。分段要落在语义边界（谁在说、说什么、为什么），
不要按字数硬切。

2）逐段生成：

```bash
python code/gen_paragraphs.py \
  --text_file data/texts/demo_long.txt \
  --out data/samples/demo_long.wav \
  --seg_dir data/samples/demo_segs \
  --pause 0.55 --long_pause 0.9 --language zh --seed 20221223
```

- `--pause` 段间静音，`--long_pause` 段落级停顿；每段单独落盘，**方便只重跑坏掉的那段**。
- seed 是 `起始值 + 段号`，同一段重跑结果一致。

3）并条（单条 ≤ 60 s）：

```bash
python code/join_blocks.py --seg_dir data/samples/demo_segs \
  --out_dir data/samples/demo --blocks "1-2,3-4" --name demo
```

`--blocks` 按**语气转折**分组（例：提问 / 承诺 / 告别），别按条数平均分。
一条 45 s 左右最稳（语速 4.2~5.3 字/秒 → 约 200 字）。

---

## 4. 验收 SOP（必须做完再交付）

| 步骤 | 命令 | 通过标准 |
|---|---|---|
| 1 时长/语速/F0 | `python code/tools/audio_stats.py out.wav` | 语速 4.2~5.3 字/秒；F0 中位 ≈ 112~118 Hz |
| 2 回听转写 | `python code/tools/asr_long.py out.wav` | 逐句与原文一致，无「靈樣本 / 您样本」这类串音 |
| 3 内部停顿 | `python code/tools/pause_check.py out.wav` | 句间有 0.3~0.7 s 静音；一句到底 = 不合格 |
| 4 参考音对照 | `python code/tools/analyze_audio.py data/ref/song_ref.wav` | 语音占比 > 70%（VAD） |

- 第 2 步需要 `ffmpeg` 在 PATH（`asr_long.py` 会调它解码）。Windows 上如果没装，把 ffmpeg 所在目录加进 PATH 再跑。
- 转写结果**必须自己逐句比**，不要只看"大致对"——克隆最典型的失败是尾音串到下一句。
- 三步都过才发。任何一步不过：先只重跑问题段，不要整篇重来。

---

## 5. 已知坑（现象 → 原因 → 处理）

| 现象 | 原因 | 处理 |
|---|---|---|
| 报 `kernels-community/rotary not in local cache` | transformers 5.27 会去 Hub 拉 kernels | 脚本已设 `USE_HUB_KERNELS=NO`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1` + `use_kernels=False`；自己写脚本时照抄 |
| `Language '中文' is not recognized` | 只认语种代码 | 用 `--language zh` |
| 念出来一顿到底，没有句间停顿 | OmniVoice 对逗号几乎不生成停顿（≈0） | 文本改句号/问号；仍不够用 `extend_pause.py` 插静音到 0.55~0.65 s |
| 长文语气突变、像换人 | 触发 auto-chunk | 用 `gen_paragraphs.py` 自己按语义分段 |
| 参考音换了以后串音 | 参考音质量/时长不合适 | 只用 `data/ref/song_ref.wav`（9.73 s、F0 115.9 Hz）；`cand_v02/v03` 会串成「靈樣本」 |
| `--transcribe_only` 直接崩 | 找不到 ffmpeg | 把 ffmpeg 目录加进 PATH |
| 下载权重卡住 | 直连 HF/GitHub 超时 | 走镜像（ModelScope）或本地代理，别用 hf-mirror（~30 KB/s） |
| `Fatal Python error: preconfig_init_utf8_mode` | `cmd /c ... set PYTHONUTF8=1 && ...` 把值带成 `"1 "` | 写成 `set "PYTHONUTF8=1"` |

---

## 6. 硬约束（别做）

1. **不要**重新挑选/裁剪参考音，除非用户明确要求；声音一致性靠 `model/song_voice.pt`。
2. **不要**整篇 `generate`，也不要为了"更自然"把 `audio_chunk_threshold` 调大。
3. **不要**把逗号当停顿用。
4. **不要**把权重（`model/OmniVoice`、`model/whisper-large-v3-turbo`）提交进 git；只提交 `model/song_voice.pt`。
5. **不要**把这条声音用于伪造他人身份、冒充本人发言、诈骗或商业用途；参考音归属田松本人。

---

## 7. 交付规范

- 落地目录：`data/samples/`（短句、对照实验）、`data/samples/poems/`（念诗）、`data/samples/demo/`（长文并条）。
- 命名：`sample_NN_<内容>.wav`；对照实验用 `pause_<标点>.wav`；念诗 `HHMMSS_<诗名>_<段号>.wav`。
- 每批产出在 `runs/*.log` 留一行摘要（文本、字数、时长、seed、耗时），便于回溯。
- 报告里的数字必须是**实测**（`audio_stats.py` / `asr_long.py` 的输出），不要估。

---

## 8. 一句话版本

> 短句走 `clone_voice.py`，长文走 `gen_paragraphs.py`（自己按语义分段）+ `join_blocks.py`（≤45 s 一条），
> 停顿靠句号 + `extend_pause.py`，每次交付前用 `audio_stats` + `asr_long` + `pause_check` 三件套验一遍。