# LANlisten「真流式」升级评估

评估日期：2026-12-06 ｜ 对象：本仓库（Python 3.12 + faster-whisper / sherpa-onnx / Ollama / Win32 overlay）
实测硬件：16 GB 显存笔记本 GPU

> **2026-12-16 后续状态（本文保留为设计基线，不再代表当前实现）**：Whisper 常驻
> 路线的 L1 真增量原文已经接入，译文仍只在 VAD 句末整句生成；流式草稿不冒充终稿。
> 固定音频的真实延迟、准确率与内存数据见
> [benchmarks/README.md](benchmarks/README.md)。中文/粤语/日语仍走各自离线引擎，
> 本页第 4.1 节所列 sherpa 流式模型尚未接入主路由；CPU 路线实测 RTF>4，
> 因此运行时只保留句末整句识别，不挂逐字草稿。

---

## 一、结论（TL;DR）

1. **现状不是流式识别，而是「低延迟分句识别」。** 一句话说完 → 静音切句 → 整句 ASR → 整句翻译 → 上屏。实测端到端 **0.44~0.65 s**（README 主表；另一处口径 0.65~1.0 s）。
2. **「真流式」有意义，但收益分层。** 对看电影/视频（有句间停顿）收益有限；对连续讲话、会议、直播同传收益明显——首字延迟可从 **~0.6~1.3 s 降到 0.25~0.4 s**。
3. **推荐只做「原文流式 + 译文整句」（L1）。** 约 **1 周**工作量，性价比最高；译文增量（L2）再加 3~5 天且质量风险大；词级同步（L3）不建议。
4. **真正的瓶颈不在 ASR，在翻译。** 中文/日语语序差异让「逐片段翻译再拼接」不可读，而整句重译一次要 250~350 ms（qwen3.5:9b）；因此译文保持整句、只把原文做成流式，是收益/成本的最优拐点。

---

## 二、现状链路与延迟账本

### 2.1 数据通路

```
WASAPI loopback（系统声音，20 ms/帧）
  → Silero VAD（每 150 ms 一次）
  → 分句（静音 200 ms 切句 / 最长 10.5 s）
  → ASR（ja/zh/yue: sherpa-onnx 离线 CPU；en/ko: faster-whisper large-v3 CUDA）
  → 翻译（Ollama qwen3.5:9b，整句，串行单消费者）
  → PIL 合成字幕层（provisional 逐帧刷新 / final 定稿）
```

| 环节 | 代码位置 | 关键参数 | 备注 |
|---|---|---|---|
| 采集 | `capture.py:11` | `FRAME_MS=20`（320 样本 @16k） | WASAPI 回环，优先直接 16k |
| VAD | `vadseg.py` | `tick_ms=150`、`silence_ms` 默认 460、`max_seg_s=10.5` | 影视 BGM 场景用 Silero，不用能量阈值 |
| 切句 | `config.py:46` | `silence_ms=200` | 整句延迟的大头之一 |
| partial 节流 | `vadseg.py` | `partial_interval_s=0.9` + 增长 ≥1600 样本（100 ms） | **每 0.9 s 才出一次 partial** |
| partial 门槛 | `LANlisten.py:48` | `MIN_PARTIAL_CHARS=5` | 识别满 5 字才上屏 |
| ASR 队列 | `LANlisten.py:120` | `maxsize=3`，满则丢最旧 | partial 堆积时会丢帧 |
| ASR 路由 | `asr_router.py` | ja→sherpa-ja；zh/yue→SenseVoice；ko/en/auto→whisper large-v3 | 均为**离线整段**识别 |
| 翻译 | `mt.py:335` | `stream=False`、`num_predict=160`、`num_ctx=2048`、temp 0 | 单消费者 + final 抢占取消 partial |
| 渲染 | `overlay.py` | PIL 合成，1932 px 宽约 5~10 ms | 已有 committed 前缀双色 |

### 2.2 延迟公式（按代码）

- **整句延迟** = 静音 200 ms + VAD tick ≤150 ms + 排队 + ASR + MT
  - 实测 0.44~0.65 s（ja/zh/yue，16 GB 显存笔记本 GPU）
- **首字延迟** = tick ≤150 ms + partial 节流（平均 450 ms / 最坏 900 ms）+ ASR（30~300 ms）
  - 即 **0.6~1.3 s 后**才第一次看到文字
- **每个 partial 都是整句重跑**（音频最长 10.5 s），成本随句长线性增长——这正是 partial 只能 0.9 s 一次的根本原因。

### 2.3 三个关键事实

1. **UI 已经是「半流式」**：`overlay.py` 支持 `provisional=True` + `committed_len` 双色（稳定前缀亮色），`LANlisten.py:367-377` 用 LCP 维护 `_utt_committed`。缺的是 ASR 侧的增量输出与更密的节流，不是 UI。
2. **译文默认不参与 partial**（`translate_partial=False`），整句翻译保证稳定；这是当前可读性的关键设计。
3. **partial 与 final 走同一条离线 ASR 路径**：sherpa 的 `OfflineRecognizer` / whisper 的整段 `transcribe`，没有增量状态，所以「流式」只能靠重复整段重算。

---

## 三、「真流式」的四种档位

| 档位 | 原文 | 译文 | 用户感知 | 难度 | 风险 |
|---|---|---|---|---|---|
| **L0 现状** | 静音切句后整句出 | 整句 | 0.44~0.65 s 后整句蹦出 | — | — |
| **L1 原文流式** | 0.2~0.3 s 刷新、稳定前缀不回退 | 整句（等 final） | 边听边出字，译文晚 1 拍 | 中 | 低 |
| **L2 译文增量** | 同 L1 | 译文分段/尾部重译 | 双语都跟得上 | 高 | 高（抖动、语序） |
| **L3 词级同步** | 词级时间戳/逐词 | 与原文对齐 | 卡拉 OK 式 | 很高 | 很高 |

> 观影场景下，L1 已能覆盖 90% 的「等待感」；L2 的价值主要在无停顿的长篇讲话。

---

## 四、逐环节改造方案

### 4.1 ASR（核心，也是可行性最高的一环）

**中文 / 粤语 / 韩语：换 sherpa 流式模型**

sherpa-onnx 已有现成的流式 zipformer（HuggingFace 实际可检索到）：

| 语言 | 候选模型 |
|---|---|
| 中文 | `sherpa-onnx-streaming-zipformer-zh-2025-06-30`（int8/fp16/xlarge/ctc 变体） |
| 中英 | `sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20` |
| 中/粤/英 | `sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en` |
| 韩语 | `sherpa-onnx-streaming-zipformer-korean-2024-06-16` |

用法：`OnlineRecognizer` + 每 20 ms `accept_waveform` + `decode`，取 `result.text`；sherpa 自带 endpoint 检测（`is_endpoint`），可以顺带替代部分静音切句逻辑。

**日语：没有独立的流式 zipformer**

检索到的含 ja 的流式模型只有多语种 `sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10`（质量待评）。两条可行路线：

- **A**：接这个多语种流式模型，先在日语影视语料上测 WER；
- **B**（保守）：保留 ReazonSpeech 离线模型，把 partial 改成「0.3~0.4 s 一次的滚动窗口重算」——只喂最近 3~6 s，成本 30~100 ms/次，观感已接近流式。

**英语（以及 ko 备选）：faster-whisper + LocalAgreement-2**

- buffer 增长 → 每 0.3~0.5 s 用 `beam_size=1` 重跑最近 ≤6 s 窗口；
- 连续两次假设取最长公共前缀作为「稳定输出」，只增长不回退；
- GPU 上 large-v3 的 1~3 s 窗口预计 80~200 ms（需实测；README 整句为 30~300 ms）。

**统一接口**：`AsrStream.update(frame) -> (text, stable_len)` / `flush() -> final`；路由按语言选择引擎，失败回退现有离线路径。

> 工作量：sherpa online 接入 1.5~2 d；日语方案二选一 1~1.5 d；whisper LA-2 1~1.5 d；路由/回退/语言锁 1 d；调参与压测 1 d → **合计 5.5~7 人日**。

### 4.2 VAD 与分句

- `partial_interval_s` 0.9 → **0.3**；`tick_ms` 150 → **100**（需压测 CPU，Silero 每 tick 成本约 1~2 ms，可承受）。
- partial 队列改为「最新优先」：现有 `maxsize=3` 丢最旧，流式下应保证最新帧不丢（或单槽覆盖）。
- 静音阈值 200 ms 降到 120~150 会让句子更碎、MT 质量下降；更优解是用流式 ASR 的 endpoint 切句，静音阈值只作为兜底。
- 工作量：**0.5 人日**。

### 4.3 翻译（真正的瓶颈）

现状：整句翻译，250~350 ms/句，质量与稳定性最好。

全流式翻译的三个坑：

1. **语序差异**：日→中（SOV→SVO）逐片段翻译拼接不可读；
2. **算力**：每 0.5 s 重译整句 = 持续 250~350 ms 的 GPU 负载，与 whisper 争用；
3. **抖动**：同一句两次译文不同，观众会看到译文「闪改」。

**折中方案（推荐）**：

- 默认维持「译文整句」；
- 如必须 L2：每 0.6~0.8 s 重译整句 → 两次译文取 LCP 作为稳定前缀，只替换尾部；回退到 `qwen3.5:2b/4b`（预计 80~150 ms）或加并发槽位，才能支撑 0.5 s 节奏；
- `translate_partial` 的「抢跑」只用于前 20 字，且不写入历史/字幕文件。

> 工作量：译文 LCP 稳定 1 d；调度（debounce/cancel/去重）1 d；小模型与并发 0.5~1 d；评测集与 prompt 调优 1~2 d → **3.5~5 人日**。

### 4.4 渲染与交互

- 已有 `provisional` + `committed_len` 双色，L1 基本可直接复用；
- 需补：partial 更新不 `push_history`、不抖高度（共享 `max_height_ratio` 已缓解）、可选打字机平滑；
- 0.3 s 节奏下 PIL 合成 5~10 ms/次，可承受；但每秒 3 次重绘要注意 GDI 对象复用（当前每次新建图层，需确认无句柄泄漏）。
- 工作量：**0.5~1 人日**。

### 4.5 调度

- ASR 队列最新优先；
- MT 侧：新 partial 取消旧 partial（现有「final 取消 partial」已实现，需扩展）；
- 语言切换时清空流式状态（现有 `apply_settings` 已清 `_utt_committed` 等）。
- 工作量：**0.5 人日**。

### 4.6 语言路由

- `asr_engine` 增加 `"stream"` 模式：zh/yue→streaming zipformer，ko→streaming zipformer，en→whisper LA-2，ja→多语种流式或离线滚动窗口；
- 自动语言检测仍只在 final 阶段生效（现有 2 票锁定逻辑），partial 阶段用当前语言；
- 回退路径：流式引擎失败 → 现有离线引擎（保证可用性）。
- 工作量已含在 4.1。

---

## 五、工作量估算

| 阶段 | 内容 | 人日 | 累计 | 首字延迟 |
|---|---|---|---|---|
| **P0 参数与防抖** | partial 0.3 s、tick 100、不抖历史、抢跑译文可选 | 0.5~1 | ~1 d | ~0.8 s |
| **L1 原文流式** | sherpa online（zh/ko）+ whisper LA-2（en）+ ja 方案二选一 + 路由/回退 | 5.5~7 | ~8 d | **0.3~0.5 s** |
| **L2 译文增量** | 译文 LCP + 小模型/并发 + 评测集 | 3.5~5 | ~13 d | 0.5~0.8 s（双语） |
| **L3 词级** | 时间戳对齐、逐词渲染 | 3~5 | ~18 d | 0.2~0.3 s |

> 人日为熟悉该仓库的单人估算，含自测，不含 UI 美化；L1 与 L2 可分开发布（feature flag）。

---

## 六、风险与缓解

| 风险 | 说明 | 缓解 |
|---|---|---|
| 显存/算力 | whisper large-v3（~3 GB）+ qwen 9B（~6~7 GB）+ 高频 partial，16 GB 笔记本接近上限 | 中文/粤/韩走 sherpa CPU；en/ko 才用 whisper；`ollama_keep_alive` 保持常驻避免重载 |
| partial 抖动 | 流式 partial 的 WER 高于 final，尾部会跳；日语音节/中文分词边界易变 | LCP 保证「已上屏不回退」，尾部视觉上轻微跳动；提供关闭开关 |
| 译文质量 | 增量翻译拼接不可读；整句重译抖动 | 默认译文整句；L2 只对「无停顿长句」开放 |
| 可读性 | 0.3 s 刷新对影视字幕可能「跳字」，未必更好 | 做成可选项（`asr_engine=stream`），默认保持现状 |
| 复杂度 | 三引擎 × 两种流式路径，路由/回退组合爆炸 | 统一 `AsrStream` 接口 + feature flag + 现成离线兜底 |
| 依赖 | sherpa-onnx 2.0.3 的 `OnlineRecognizer` API 与模型目录结构；新增模型 150~300 MB | 下载脚本扩展 `download_models.py`；模型缺失时自动回退 |
| 粤语 | SenseVoice 流式版不存在 | 用 paraformer-trilingual（zh/粤/en） |
| 句尾截断 | 静音 200 ms 在快语速/连读时可能切在句中 | endpoint 优先 + 静音兜底；`min_seg_s=0.8` 已防碎片 |

---

## 七、推荐路线与验收指标

### 7.1 路线

1. **先做 P0（1 天）**：`partial_interval_s` 0.3、`tick_ms` 100、partial 不抖历史——零风险，立刻改善。
2. **再做 L1（约 1 周）**：中文/粤语/韩语换 sherpa 流式；英语用 whisper LA-2；日语先用「离线滚动窗口」保守方案（除非多语种模型评测达标）。
3. **L2 只在明确需要「会议同传」时做**，并默认关闭。
4. **不建议 L3**：词级对齐成本高，字幕场景收益低。

### 7.2 验收指标（建议写进测试）

- 首字延迟：p50 ≤ 0.4 s，p95 ≤ 0.8 s（现状 ~0.6~1.3 s）
- partial 刷新间隔：p50 ≤ 0.35 s
- 已上屏文字回退率：< 2%（LCP 保证）
- final WER：不高于现状（50~100 句 A/B）
- 同句译文改写次数：≤ 2（L2 才考核）
- 资源：显存峰值 ≤ 14 GB，GPU 利用率 ≤ 85%，CPU 增量 ≤ 30%

### 7.3 不要做的事

- 不要用 `whisper_streaming` 默认 0.5 s 节奏直接替换现管线（延迟目标变了，但 MT 仍整句，收益减半）；
- 不要同时跑两个 whisper worker 抢显存；
- 不要把静音阈值降到 150 ms 以下（句子碎片化，翻译质量下降）；
- 不要在没有评测集的情况下调 `partial_interval`（抖动感知因人而异）。

---

## 八、附录：模型清单与代码落点

### 8.1 现有模型（`models-asr/`，1.665 GB / 28 文件）

- `sherpa-onnx-zipformer-ja-en-reazonspeech-2025-01-17`（离线，ja）
- `sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17`（离线，zh/yue/…）
- `models--Systran--faster-whisper-large-v3`（离线整段，en/ko/auto）

### 8.2 需要新增

| 语言 | 模型 | 大小（约） |
|---|---|---|
| zh | `sherpa-onnx-streaming-zipformer-zh-2025-06-30`（int8） | 150~300 MB |
| ko | `sherpa-onnx-streaming-zipformer-korean-2024-06-16` | 150~250 MB |
| zh/粤/en | `sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en` | 200~400 MB |
| ja（可选） | `sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10` | 200~400 MB |

### 8.3 代码落点

| 文件 | 改动 |
|---|---|
| `asr_sherpa.py` | 新增 `SherpaStream`（OnlineRecognizer），保留现有离线类 |
| `asr.py` | 新增 `WhisperStream`（LocalAgreement-2） |
| `asr_router.py` | `asr_engine="stream"` 分支 + 回退 |
| `vadseg.py` | partial 节流参数、endpoint 切句 |
| `LANlisten.py` | `_handle` 接流式产出；队列最新优先；`translate_partial` 弃用或改造 |
| `mt.py` | L2 时才需要：译文 LCP、小模型并发 |
| `overlay.py` | 无需大改（已有 provisional/committed） |
| `download_models.py` | 新增流式模型下载项 |
| `config.py` | `asr_engine` 增加 `"stream"`；`partial_interval_s`、`tick_ms` 可配 |

---

*本报告基于 2026-12-06 的仓库状态（工作区含未提交改动 +241/−82）与 16 GB 显存笔记本 GPU 实测口径；人力为单人估算，实际以压测为准。*
