# 田松声音复刻

用 **9.73 秒**参考音，让 [OmniVoice](https://github.com/k2-fsa/OmniVoice) 用「松」的声音念任意中文。
本仓库是上游的 fork，田松这套东西直接铺在仓库根；`omnivoice/`、`examples/`、`tests/` 是上游原样。

```
├─ AGENT.md               给 AI Agent 的执行手册
├─ code/                  clone_voice / gen_paragraphs / join_blocks / tools/
├─ data/raw/              原始三段素材（抖音视频转出的 wav）
├─ data/ref/              song_ref.wav 定稿参考音 9.73 s（+ cand_v01~03）
├─ data/samples/          测过的样例
├─ data/texts/demo_long.txt
├─ model/song_voice.pt    VoiceClonePrompt，17 KB
└─ docs/001_声音复刻执行报告.md
```

## 跑起来

```bash
pip install -e .
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install transformers==5.27.1 soundfile pydub
# 权重不进库，自己下到 model/：OmniVoice（约 2.5 GB）+ whisper-large-v3-turbo（约 1.5 GB，只回听/转写要用）
modelscope download --model <repo> --local_dir model/OmniVoice
```

```bash
# 一句话
python code/clone_voice.py --prompt_in model/song_voice.pt \
  --text "大家好，我是田松，我是一个诗人作家。" --language zh --out out.wav

# 长文：一行一句、按语义分段，段间 0.55 s
python code/gen_paragraphs.py --text_file data/texts/demo_long.txt \
  --out data/samples/demo_long.wav --seg_dir data/samples/demo_segs \
  --pause 0.55 --long_pause 0.9 --language zh --seed 20221223

# 要切成多条（单条 ≤ 60 s）
python code/join_blocks.py --seg_dir data/samples/demo_segs \
  --out_dir data/samples/demo --blocks "1-2,3-4" --name demo
```

默认参数已调好：`num_step=32`、`guidance_scale=2.0`、`fp16`、`seed=20221223`，同文本同 seed 输出确定。

## 两个坑

- **逗号几乎不停顿**（≈0）：要停顿就写句号（0.32 s）或问号（0.30 s），还不够用
  `python code/tools/extend_pause.py in.wav out.wav 0.65` 插静音。
- **别把整篇丢给 generate**：超过 30 s 会触发上游 auto-chunk，每段语气重置、像换了个人。
  用 `gen_paragraphs.py` 自己分段。语种写 `zh`，写「中文」会报 `Language '中文' is not recognized`。

## 验收

```bash
python code/tools/audio_stats.py out.wav    # 语速 4.2~5.3 字/秒，F0 中位 112~118 Hz
python code/tools/asr_long.py out.wav       # 转写后逐句比对，抓串音
python code/tools/pause_check.py out.wav    # 句间 0.3~0.7 s 静音
```

实测（RTX 2080 Ti 22 GB，fp16）：RTF 0.15~0.45，短句 3.4~3.9 s，136 字长文 32.6 s，441 字 8 段 109 s。
样例都在 `data/samples/`。

## 上游同步

```bash
git fetch upstream && git merge upstream/master   # 同名文件冲突时以本仓库为准
```