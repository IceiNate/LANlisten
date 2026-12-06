# LANlisten

边看边看懂的实时字幕工具：**监听本机正在播放的声音**，实时识别原语言，再实时翻译成中文，用一个可拖动的悬浮字幕框叠在画面上。

对标「沉浸式翻译」，但作用于**任何**正在出声的程序——浏览器、视频播放器、直播客户端、游戏、本地视频，只要声音从扬声器出来就行，不需要挂播放器插件。

---

## 它能做到什么

```
扬声器输出 ──WASAPI 回环采集──> Silero VAD 切句 ──> 分语种识别（sherpa / whisper）
  或单个进程                                                        │
                                            原文 + 中文译文 同时显示 <── 本机 Ollama 翻译
```

- **实时**：实测端到端 **0.65~1.0 秒**（切句 0.2s + 识别 0.1~0.3s + 翻译 0.25~0.35s）。
- **多语种**：日语 / 英语 / 韩语 / 中文 / 粤语，可自动判断，也可以手动锁死。
- **分语种识别引擎**：日语走 sherpa-onnx zipformer（专为日语训练，RTF 0.015，比 whisper 快一个数量级），中文/粤语走 SenseVoice（带标点与大小写），英语和韩语走 whisper large-v3。全部本机跑，不联网。
- **双语同屏**：原文一行、译文一行；也可以只显示中文。
- **不挡视线**：字幕框默认点击穿透，鼠标可以直接点后面的东西。
- **只翻整句**：说话过程中的半句不送翻译，一句说完才翻一次。省一半以上的翻译调用，译文也不会每半秒抖一次。
- **稳定前缀**：屏幕上已经出现的字不会被下一帧改写。亮白＝已确认，暗灰＝还在听，只有末尾几个字会变。
- **只抓一个程序的声音**：可以让它只听某个播放器或浏览器，别的程序（语音通话、游戏音效）不会干扰识别。
- **翻译在本机**：默认走本机 Ollama 的 qwen3.5:9b，不花钱、不联网、约 0.3 秒一句；没有 Ollama 或调用失败时自动退回云端。
- **弹幕式历史**：最近几句译文会以渐淡的方式堆在当前字幕上方，像弹幕一样能回看上一句说了什么；行数可调，也可以一键关掉。
- **长文模式**：原文/译文各最多显示 1~12 行，遇到长句自动折行撑高，不会把句子截断。
- **每次一个文件夹留档**：本次运行的所有字幕落在 `%APPDATA%\LANlisten\transcripts\日期_时分秒\`，里面有 `transcript.txt`、`subtitle.srt`、`subtitle.vtt`；退出时会问你「保留还是删除」，不会悄悄给你攒一堆文件。

---

## 为什么选这个

「实时字幕」这类项目基本分三种：要你自己喂音频再自己渲染的**流式识别服务**、只服务某一个播放器的**插件**、
或者压根是录麦克风做会议纪要的**会议助手**。这个是能直接用的桌面字幕层，而且下面的数字都是本机实测，不是宣传语。

| | LANlisten | WhisperLiveKit | LiveCaptions-Translator | my-translator | AudioScript | hayamimi |
|---|---|---|---|---|---|---|
| Star | — | 11.3k | 4.2k | 1.3k | 500 | 469 |
| 端到端延迟 | **0.44~0.65 秒**（实测） | 「超低延迟」，无具体数字 | 取决于系统 Live Captions | 云端约 2 秒 / 本地约 10 秒（其 README） | 未给出 | 均值约 0.24 秒，日语约 0.1 秒（其 README） |
| 采集方式 | 系统混音**或单个进程** | 自己送音频进去 | 系统（走 Live Captions） | 系统 | 系统 / 麦克风 / 单应用 | 麦克风 / 系统 |
| 字幕浮层 | 有，点击穿透，内置 | 无（服务 + 网页界面） | 有 | 有 | 有 | 终端 |
| 翻译 | 有，本机大模型 | 可选 | 有 | 有 | 只内置中英互译 | 无 |
| 完全离线 | 默认就是 | 看配置 | 要联网 | 仅本地模式 | 是 | 是 |
| 花钱 | 0 | 0 ~ API 费 | API 费 | API 费 | 0 | 0 |

具体领先在哪：

- **延迟是量出来的。** 16 GB 显存的笔记本 GPU 上端到端 0.44~0.65 秒：切句 0.2 秒 + 识别 30~300 毫秒 + 本机翻译
  150~350 毫秒。作为参照，`my-translator` 自己写的是「本地模式约 10 秒」。
- **分语种路由，不是一个模型打天下。** 日语走 sherpa-onnx zipformer（同一批音频 RTF ≈ 0.015，比
  Whisper large-v3 快约 14 倍；日语 CER **3.8%**，而 `whisper-large-v3-turbo` 是 13.8%），中文/粤语走
  SenseVoice（自带标点和大小写），英语和韩语走 Whisper large-v3。别人不做这件事。
- **边际成本为零。** 识别在本机、翻译在本机 9B 模型上，看两小时视频一分钱不花，音频一次都不出机器。
- **进程级采集。** 只听一个程序，别的全忽略——不用装虚拟声卡，也不用把别的窗口静音。
- **为「读」设计，不是为演示设计。** 稳定前缀（已确认的字永不重写）、只翻整句、弹幕式渐淡历史、
  1~12 行折行、每场运行自动落一份 SRT/VTT/TXT/MD/实时 HTML。

也要说清楚**它不是**什么：不是流式识别研究项目。句子要等一个静音阈值才出，所以最后一句话说完到字幕出现
有 0.5~0.8 秒。想要逐字上屏，去看 WhisperLiveKit 的 AlignAtt / LocalAgreement——这块差距我不掩饰。

---

## 安装

**只发源码，不发预编译包。** 装好模型后整个目录约 5.4 GB（其中 whisper 模型 2.9 GB 且几乎不可压缩），
超出 GitHub Release 的单文件上限，所以没有 Release 资产——自己跑两条命令就行：

```powershell
git clone https://github.com/IceiNate/LANlisten.git
cd LANlisten
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
python download_models.py          :: 约 3.2 GB，一次性，可断点续传
python LANlisten.py
```

`download_models.py` 只下载缺的那部分：`--check` 列出已有文件，`--whisper turbo` 换成小一号的
Whisper（省 1.3 GB，精度略降）。除此之外不需要手动配置任何东西。

想自己打成 `LANlisten.exe`，看「[重新打包](#重新打包)」。

---

## 怎么用

1. 双击 `LANlisten.exe`。
2. 托盘出现图标，屏幕底部出现字幕框。
3. 直接播放你想看的东西，字幕自动出来。

第一次启动要加载 whisper 模型，**约 3~8 秒**（本机实测 2.8~4.3 秒），这期间字幕框会显示「正在加载语音模型…」。

### 调整字幕框

托盘菜单 → **调整字幕框**（或点字幕框本身进不去，因为它是穿透的）：

| 操作 | 效果 |
|---|---|
| 拖动 | 移动位置（跨屏也行，会自动认显示器） |
| 滚轮 | 缩放字号（0.6x ~ 2.2x） |
| 右键 | 退出调整模式，恢复点击穿透 |

调整模式下字幕框会显示青色边框和四角把手，方便你看清边界。位置和字号会自动记住，下次启动不变。

### 托盘菜单

- **暂停/继续监听**
- **调整字幕框**
- **显示原文**（勾选=双语，不勾=只有中文）
- **保留历史字幕**（勾选=历史句堆在上方，不勾=只显示当前一句）
- **设置…**：打开设置面板（识别语言、字号、背景不透明度、宽度、自动清除时间）
- **清空字幕**
- **打开日志** / **打开数据目录**
- **打开字幕文件夹**：直接打开本次运行的 `transcripts\日期_时分秒\`
- **实时全文（Markdown）**：在浏览器里开一个自动刷新的全文页面，边听边往下长
- **退出**

### 历史字幕（弹幕式）

最近几句译文会以小一号、渐淡的字体堆在当前字幕上方，越旧越淡：

- 行数由 `history_count` 控制，默认 3，最大 8；填 0 等于关闭（等价于托盘里不勾「保留历史字幕」）。
- 堆叠高度最多占屏幕 74%，超了自动丢掉最旧的一条。
- 调整字幕框模式下历史会暂时隐藏，方便你看清边框。
- 只保留**译文**，不重复显示原文，避免占太多屏幕。

### 长文模式

`max_lines` 控制原文和译文各自最多几行（1~12，默认 2）。长句会自动折行并向上撑高字幕框，不会截断。

- 想当「长文阅读器」用：把 `max_lines` 调到 6~8，同时把 `idle_clear_s` 调大（比如 30），句子留得久一点。
- 折行宽度固定为屏宽的 92%，缩得太窄的话长文会撑得很高，程序会按屏幕高度 72% 自动限行。

### 字幕文件留档

**每次运行一个文件夹**，路径带启动时间：

```
%APPDATA%\LANlisten\transcripts\2026-12-06_050556\
    transcript.txt     ← 纯文本，[时:分:秒] (语种) 原文 + 缩进译文
    transcript.md      ← 同上的 Markdown 版，方便贴进笔记或丢给 AI
    live.html          ← 自动刷新（2 秒）的全文阅读页，浏览器打开就是实时长文
    subtitle.srt       ← 标准 SRT，译文在上、原文在下
    subtitle.vtt       ← 同上，WebVTT 格式
```

`transcript.md` 长这样：

```markdown
# LANlisten 字幕全文

- 开始：2026-12-06 14:43:07
- 句数：3

**[14:43:07]** (ja) 日本語ちゃんと聞き取れますか
> 能听懂我说的日语吗？
```

想边跑边看全文：托盘 → **实时全文（Markdown）**，它会打开 `live.html`——浏览器自己每 2 秒重载一次，所以文字会一段段往下长，并且自动滚到底。用 HTML 当壳子的原因很实际：浏览器不认 `.md`，直接打开只会看到一堆源码。

内容长这样：

```
[02:14:02] (en) I cannot believe you would say something like that.
                        真不敢相信你居然说出这种话
[02:14:05] (en) Let us go home now.
                        我们现在回家吧
```

- 同一天开多次不会混在一起，每次都是独立文件夹，方便你只删某一次的。
- 时间码是真实语音位置，`subtitle.srt` 可以直接挂进播放器，也可以 `ffmpeg -i 视频 -vf subtitles=subtitle.srt 输出.mp4` 烧进画面。
- **退出时会问一句「本次共 N 句字幕…要保留吗？」**，选「否」直接删掉这个文件夹。不想被问就把 `ask_keep_transcript` 设成 `false`（那样就总是保留）。
- 整个功能关掉：把 `settings.json` 里的 `"save_transcript"` 改成 `false`（txt/srt/vtt 一起关）。
- 想恢复「半句也先翻一版」（更即时但会抖）：把 `"translate_partial"` 改成 `true`。

### 只听一个程序的声音

默认抓的是整机混音（扬声器输出）。要只抓某个播放器：

```powershell
LANlisten.exe --process PotPlayerMini
```

`--process` 后面写进程名（不带 `.exe` 也行）或进程 ID。抓到的是这个进程**以及它的子进程**渲染的音频，别的程序出声不会被识别。

- 配置项：`capture_mode`（`system` / `process`）、`target_process`、`target_tree`。
- 找不到进程时会退回整机混音，只在日志里记一行 `[boot] 找不到进程 xxx，退回系统声音`。
- 需要 Windows 10 2004（build 19041）以上，实测 22631 正常。

### 翻译后端

默认本机 Ollama：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `mt_backend` | `local` | `local` 用本机 Ollama；`cloud` 用自填的 OpenAI 兼容服务 |
| `ollama_base` | `http://127.0.0.1:11434` | Ollama 地址 |
| `ollama_model` | `qwen3.5:9b` | 本机模型名 |
| `ollama_keep_alive` | `24h` | 多久不活动才卸载，避免每次重载 |
| `ollama_num_ctx` | `2048` | 上下文长度。**必须和已加载实例一致**，否则每句重载模型（+5 秒） |
| `ollama_autostart` | `true` | 没在跑时自动 `ollama serve` |
| `mt_fallback_cloud` | `true` | 本地失败时退回云端（需要有凭据） |

- 首次唤醒约 5 秒，之后每句 **0.25~0.35 秒**。
- **重要**：`num_ctx` 要与 Ollama 常驻实例一致（默认 2048）。不一致时 Ollama 会重载模型，每句多花 5 秒左右。实测 2048 与 4096 的显存只差 70MB（5.54 vs 5.61 GB）、速度一样（72 vs 71 tok/s），所以取小值即可——字幕单句很短，2048 远远够用。
- 质量取舍：日常对话和云端基本一致；俗语、俚语明显不如云端（「机不可失」会被译成「睡懒觉就会输」）。想换回云端把 `mt_backend` 改成 `cloud`。

### 设置面板

| 项目 | 说明 |
|---|---|
| 识别语言 | 自动识别 / 日语 / 英语 / 韩语 / 中文。**知道语种就先选上**，准确率和速度都更好 |
| 字号 | 0.6 ~ 2.2 倍 |
| 背景不透明度 | 0.15 ~ 0.95 |
| 字幕宽度 | 占屏幕宽度比例 0.3 ~ 1.0 |
| 空闲清除 | 多久没新字幕就自动隐藏（秒） |
| 显示器 | 字幕框放在哪块屏（多屏时） |

### 字幕显示配置

改 `%APPDATA%\LANlisten\settings.json`，改完重启程序生效（也能在设置面板里改一部分）：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `max_lines` | `2` | 原文/译文各自最多几行（1~12）。调到 4~6 即「长文模式」 |
| `history_count` | `3` | 历史字幕保留几句（0~8），0 = 关闭 |
| `history_saved` | `3` | 上面那个开关被关掉后，记着原来的行数，方便再打开 |
| `idle_clear_s` | `7.0` | 多久没有新字幕就清空当前句（历史仍然保留），秒 |
| `save_transcript` | `true` | 关掉就不写 txt/srt/vtt |
| `ask_keep_transcript` | `true` | 退出时问「保留还是删除本次字幕」 |
| `translate_partial` | `false` | 改成 `true` 则半句也先翻一版（更即时但译文会抖） |

---

## 文件放哪

```
LANlisten\                  ← 整个文件夹随便挪
├─ LANlisten.exe
├─ cuda\                    ← NVIDIA CUDA 运行库（GPU 识别需要）
│   ├─ cublas64_12.dll 等
├─ _internal\               ← PyInstaller 运行时，别动
└─ models\                  ← whisper 模型（可选，见下）
    └─ models--Systran--faster-whisper-large-v3\
```

用户数据在 `%APPDATA%\LANlisten\`：`settings.json`（配置）、`LANlisten.log`（日志）、`transcripts\`（每次运行一个子文件夹）。

### 模型

whisper large-v3 模型 **不打包进 exe**（近 3 GB），放在 exe 同级的 `models\` 里随文件夹一起走。查找顺序：

1. 配置里 `model_dir` 指定的路径
2. `%APPDATA%\LANlisten\models\models--Systran--faster-whisper-large-v3\snapshots\<hash>\`
3. `LANlisten.exe` 同级的 `models\...`（发布包里就是这个布局）
4. `models-asr\` 同级目录（源码运行时，从仓库根目录找）

只要某层目录里能直接或经 `snapshots\<hash>\` 找到 `model.bin` 就行。找不到会弹窗提示。

---

## 命令行参数

从命令行跑（会输出到控制台而不是日志文件）：

```bat
LANlisten.exe --lang ja            :: 锁定日语
LANlisten.exe --no-orig            :: 只显示中文
LANlisten.exe --list               :: 列出可采集的回环设备
LANlisten.exe --device "扬声器"      :: 指定采集哪块声卡
LANlisten.exe --seconds 30         :: 30 秒后自动退出（调试用）
LANlisten.exe --file a.wav         :: 用音频文件代替系统声音（调试用）
LANlisten.exe --process PotPlayer  :: 只抓这个进程的声音
LANlisten.exe --reset              :: 重置配置后启动
```

`--process` 可以直接给进程名，也可以给 PID；等价于在 `settings.json` 里设
`"capture_mode": "process"` 和 `"target_process": "PotPlayerMini"`。

---

## 已知限制

- **只认扬声器输出的声音**。戴耳机也能采集（耳机同样是回环设备），但如果是某些走独占模式的 ASIO 程序，可能采不到。
- **翻译默认在本机跑**，需要本机已安装 Ollama 且拉过 `qwen3.5:9b`；没装则自动退回云端（需要凭据），两者都没有时只显示原文。
- **本机翻译显存吃紧**：whisper 约 3GB + qwen3.5:9b 约 5.6GB，16GB 显存的机器够用；`num_ctx` 不要超过 2048，否则可能每句都重载模型（+5 秒）。
- **韩语走 whisper**：SenseVoice 在短句上会把韩语音节之间插空格，所以韩语路由回 whisper（慢一些但正确）。
- **同一时间只能跑一个实例**（防止两份字幕抢屏幕）。第二次启动会提示已在运行。
- 游戏全屏独占（exclusive fullscreen）模式下可能盖不住字幕，请用无边框窗口模式。
- 背景音乐、音效也会被采集，偶尔会识别出奇怪的东西，靠 VAD 和幻觉词表过滤，不保证 100% 干净。
- **进程级捕获只在 Windows 10 2004+ 可用**；该进程必须真的在渲染音频，静音的进程抓不到东西。

---

## 从源码跑

```bat
cd /d <仓库目录>
python LANlisten.py
```

依赖：`faster-whisper`、`ctranslate2`、`sherpa-onnx`、`soundcard`、`pystray`、`Pillow`、`numpy`、`soundfile`、`onnxruntime`、`httpx`。
先 `pip install -r requirements.txt`，再用 `python download_models.py` 拉模型。

## 重新打包

```bat
cd /d <仓库目录>
python -m PyInstaller --noconfirm LANlisten.spec
```

打包前**必须**先把 `dist\LANlisten\models`（2.95 GB）和 `dist\LANlisten\cuda`（1.95 GB）移出去，因为 `--noconfirm` 会把整个 `dist\LANlisten` 删掉：

```powershell
Move-Item dist\LANlisten\models _stash_models
Move-Item dist\LANlisten\cuda   _stash_cuda
```

打包后**记得**把 CUDA 运行库拷进 `dist\LANlisten\cuda\`（发布包里已经附好，共 1.95 GB），否则 GPU 识别会报
`Library cublas64_12.dll is not found or cannot be loaded`：

```powershell
$sp  = python -c "import site; print(site.getsitepackages()[0])"
$dst = "dist\LANlisten\cuda"
New-Item -ItemType Directory $dst -Force
Copy-Item "$sp\nvidia\cublas\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cudnn\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cuda_runtime\bin\*.dll" $dst
Copy-Item "$sp\nvidia\cuda_nvrtc\bin\*.dll" $dst
```

sherpa 的多语模型由 `LANlisten.spec` 自动从 `models-asr\` 收进 `_internal\models-asr\`（约 300 MB，只带 int8 权重与 tokens.txt）。
注意 PyInstaller 的 `datas` 第二项是**目录**，写成文件路径会多套一层。

---

## 模块一览

| 文件 | 职责 |
|---|---|
| `LANlisten.py` | 入口、单实例、托盘/面板装配、退出清理 |
| `capture.py` | WASAPI 回环采集，重采样到 16k 单声道 320 样点帧 |
| `pcapture.py` | 进程级音频捕获（单进程或进程树），接口与 `capture.py` 一致 |
| `vadseg.py` | Silero VAD 切句，产出 partial / final |
| `asr.py` | faster-whisper 封装、CUDA→CPU 回退、语言投票锁、幻觉过滤 |
| `asr_sherpa.py` | sherpa-onnx 识别：日语 zipformer / SenseVoice（中英日韩粤） |
| `asr_router.py` | 按语言路由到上面两个引擎，失败自动退回 whisper |
| `mt.py` | 翻译客户端：本机 Ollama（`LocalTranslator`）/ 自填云端（`Translator`）+ 自动降级 |
| `overlay.py` | Win32 分层窗口字幕层、显示器锚定、拖动/缩放/调整模式 |
| `tray.py` | 托盘图标与菜单 |
| `panel.py` | tkinter 设置面板 |
| `liveview.py` | 实时全文：写 `transcript.md` 与自动刷新的 `live.html` |
| `config.py` | 路径、默认配置、模型查找 |
| `cuda_dlls.py` | 把 CUDA DLL 目录注册进搜索路径（必须在 ctranslate2 之前 import） |

---

## 排查

看日志：托盘 → 打开日志，或 `%APPDATA%\LANlisten\LANlisten.log`。

| 现象 | 处理 |
|---|---|
| 启动失败：找不到模型 | 按上面「模型」一节放好，或用 `model_dir` 指过去 |
| `cublas64_12.dll is not found` | `cuda\` 目录缺失，按「重新打包」一节拷 DLL |
| 每句翻译要 5~8 秒 | `num_ctx` 和已加载的 Ollama 实例不一致导致每次重载，改回 2048 |
| 字幕一直是「正在连接翻译服务…」 | 本机 Ollama 没起且云端也不可用，看日志里的 HTTP 状态 |
| 识别出英文却显示日文乱码 | 设置里把识别语言手动锁定 |
| `--process` 抓不到声音 | 目标进程当时没在出声；或系统低于 Windows 10 2004 |
| 字幕框一直空着 / 时有时无 | `idle_clear_s` 到了就会清空当前句；如果把 `history_count` 也设成 0，框就整个隐藏了 |
| 退出时没问「保留字幕」 | 只在监听模式问；`--file` / `--seconds` 这类调试模式不问，`ask_keep_transcript` 为 false 也不问 |
| 字幕框不见了 | 托盘 → 调整字幕框，看是不是被拖到屏幕外 |

---

## 性能实测（16 GB 显存笔记本 GPU）

| 环节 | 耗时 |
|---|---|
| VAD 切句 | 200~300 ms（`silence_ms: 200`） |
| 识别（日语 sherpa zipformer） | 85~304 ms（RTF 0.015~0.018） |
| 识别（SenseVoice 中/粤） | 140~240 ms |
| 识别（whisper large-v3 英语/韩语） | 265~350 ms |
| 翻译（本机 qwen3.5:9b） | 250~350 ms |
| **端到端** | **0.65~1.0 s** |
