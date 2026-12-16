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

- **低延迟**：传统静音切句→整句识别→整句翻译路线曾实测端到端约 **0.65~1.0 秒**；升级后的流式原文草稿会先出现，但首字延迟、定稿延迟与准确率随语种、GPU/CPU 和模型而变，旧数字不能外推到所有路线。
- **多语种**：日语 / 英语 / 韩语 / 中文 / 粤语，可自动判断，也可以手动锁死。
- **分语种识别引擎**：日语走 sherpa-onnx zipformer（专为日语训练，RTF 0.015，比 whisper 快一个数量级），中文/粤语走 SenseVoice（带标点与大小写），英语和韩语走 whisper large-v3。全部本机跑，不联网。
- **双语同屏**：原文一行、译文一行；也可以切成「仅原文」或「仅译文」，托盘菜单和设置面板都能一键切换。
- **不挡视线**：字幕框默认点击穿透，鼠标可以直接点后面的东西。
- **原文流式预览（Whisper 路线）**：常驻 Whisper 时，同一份已加载的权重随新增音频连续解码，用 LocalAgreement 更新临时原文；亮白只标出经过多帧确认的稳定前缀，尚未确认的尾部保持暗灰。已确认前缀只增长，但**整条草稿仍可能缩短或改写**；亮白不是不可推翻的权威，最终以整句识别为准。
- **整句定稿**：VAD 切出一句后，仍用完整句音频做一次权威识别，再按整句翻译（译文默认不做逐片段翻译）。草稿里的犹豫、重复和猜测不会写进字幕文件或字幕库；最终原文以整句识别为准。默认译文仍是整句，译文跟着原文一句一句出。
- **稳定前缀，不冻结猜测**：Whisper 尾部暂缓点亮几个词/字，等后续音频再次确认，降低把「续写猜测」当成稳定文字的风险；句末的整句回正仍可改掉草稿里的猜测。
- **字幕库与编辑器**：可额外保存只含文字、不含音频的可搜索字幕库（SQLite）；按场次、语言、关键词查原文/译文，支持改正文、修正翻译、删除整场与重命名说话人。手动编辑会先提醒未保存更改；使用前仍建议备份库文件。
- **可选说话人标签**：自带 CAM++ 说话人嵌入模型（`_internal\models-speaker`，Apache-2.0，约占包 27 MB，仅用于标签）；缺失时尽力标注自动关闭，不影响识别、翻译或字幕显示。
- **只抓一个程序的声音**：可以让它只听某个播放器或浏览器，别的程序（语音通话、游戏音效）不会干扰识别。
- **翻译在本机**：默认走本机 Ollama 的 qwen3.5:9b，不花钱、不联网、约 0.3 秒一句；没有 Ollama 或调用失败时自动退回云端。
- **弹幕式历史**：最近几句译文会以渐淡的方式堆在当前字幕上方，像弹幕一样能回看上一句说了什么；行数可调，也可以一键关掉。
- **可调字幕框**：行数（1~12）、宽度（屏宽 40~100%）、最大高度（屏高 30~90%）、字号、背景、位置都可调；长句自动折行撑高，但整框高度不会越界。
- **每次一个文件夹留档**：本次运行的所有字幕落在 `%APPDATA%\LANlisten\transcripts\日期_时分秒\`，里面有 `transcript.txt`、`transcript.md`、`live.html`、`subtitle.srt`、`subtitle.vtt`；退出时会问你「保留还是删除」，不会悄悄给你攒一堆文件。日志里不写字幕正文，详见 [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md)。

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

也要说清楚流式的**范围**：默认 `streaming_asr: "whisper"` 在 Whisper 常驻且运行于 CUDA 时，
复用同一份权重随新增音频连续解码；走 SenseVoice / sherpa 离线模型的路线（例如
`asr_engine: "auto"` 且语言明确为 zh/yue/ja）仍沿用已有时长节流的整段草稿，并不会凭空变成流式。
CPU 上的 Whisper 实测 RTF 4.08~4.32（比实时慢四倍多），逐字重解码只会越落越远，所以运行时自动
不挂草稿，直接用句末整句识别。草稿是临时字幕，只有 VAD 句末后的整句识别才写历史、导出文件与
字幕库。固定英文/中文样本的延迟、准确率与内存见
[docs/benchmarks/README.md](docs/benchmarks/README.md)；其他设备和语种仍应复跑同一套基准，
不能把本机数字或旧宣传延迟外推到所有机器。原文草稿早于译文，不能称为逐词对齐的同声传译。

CUDA 上也不会对每个模型都用同一个刷新频率：草稿步长按模型自动取 large-v3 `750 ms`、
medium/turbo `500 ms`、small `250 ms`。large-v3 在参考机上以 750 ms 步长实测首稿约 1.8 秒、
RTF 0.40~0.50；250 ms 时 RTF 升到 1.32~1.44，会越追越远。`streaming_step_ms` 可显式覆盖，
但更低不等于更好。

---

## 安装

两种装法，**都不带 ASR 权重**：whisper large-v3 光权重就 2.9 GB，几个模型的许可各不相同
（见 `THIRD_PARTY_NOTICES.md`），随包分发权重不是这个仓库该做的事。权重交给 `download_models.py`
或应用里的「模型向导」去下。

### 安装包或便携包

从 <https://github.com/IceiNate/LANlisten/releases> 下：

- `LANlisten-Setup-1.0.0.exe` 与 `LANlisten-Setup-1.0.0-1.bin`——两个文件必须放在同一个目录，
  安装器把载荷切在分卷里。默认装到 `%LOCALAPPDATA%\Programs\LANlisten`。
- `LANlisten-1.0.0-windows-x64-portable.zip`——解压即用，不写注册表。

两者都自带 17 个 CUDA 12 / cuDNN 9 运行时 DLL（约 1.95 GB，放在 `cuda\`），所以装完不用再装
CUDA 工具包；NVIDIA 驱动仍要自己装。没有可用 GPU 的机器会走 CPU 档（Whisper 实测 RTF 4.08~4.32，见 [docs/benchmarks/README.md](docs/benchmarks/README.md)）。
Release 同时给了 `SHA256SUMS.txt`，下完可以自己核：

```powershell
Get-FileHash .\LANlisten-Setup-1.0.0.exe -Algorithm SHA256
```

> 验收记录（2026-12-17，本机）：安装器在 `%TEMP%` 的空目录里安装 98.9 秒、落地 1179 个文件，
> 卸载后目录与注册表都没有残留；便携包在隐藏桌面跑 765 秒真实英文音频，72 条定稿、0 崩溃。
> 注意**在仓库的 `release\` 目录里直接双击安装器会立刻失败**（同一个文件复制到空目录就正常），
> 下载到本地空目录再装即可。

### 从源码跑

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

调整模式下字幕框会显示青色边框和四角把手，方便你看清边界。位置、字号、行数、宽度、最大高度都会自动记住，下次启动不变；也可以在托盘 → **设置…** 里用滑块调。

### 托盘菜单

- **暂停/继续监听**
- **调整字幕框**
- **显示内容**：原文 + 译文 / 仅原文 / 仅译文，三选一
- **保留历史字幕**（勾选=历史句堆在上方，不勾=只显示当前一句）
- **设置…**：打开设置面板（识别语言、显示内容、导出内容、字号、背景不透明度、行数、宽度、最大高度、自动清除时间）
- **清空字幕**
- **打开日志** / **清空日志** / **打开数据目录**
- **打开字幕文件夹**：直接打开本次运行的 `transcripts\日期_时分秒\`
- **实时全文（Markdown）**：在浏览器里开一个自动刷新的全文页面，边听边往下长
- **复制 OBS 源地址**：把带 token 的 `http://127.0.0.1:8765/?token=YOUR_TOKEN&show=partial&lang=both` 复制到剪贴板，直接粘进 OBS 的「浏览器源」
- **退出**

### 历史字幕（弹幕式）

最近几句（双语模式取译文、仅原文模式取原文）会以小一号、渐淡的字体堆在当前字幕上方，越旧越淡：

- 行数由 `history_count` 控制，默认 3，最大 8；填 0 等于关闭（等价于托盘里不勾「保留历史字幕」）。
- 堆叠高度最多占屏幕 74%，超了自动丢掉最旧的一条。
- 调整字幕框模式下历史会暂时隐藏，方便你看清边框。
- 历史行跟随显示模式：双语模式只堆译文，仅原文模式堆原文，避免占太多屏幕。

### 长文模式

`max_lines` 控制原文和译文各自最多几行（1~12，默认 2）。长句会自动折行并向上撑高字幕框，不会截断。

`max_height_ratio` 是整框的总高度上限（占屏幕高度，默认 0.72，范围 0.30~0.95）。原文和译文**共享**这一份预算，超了会自动截掉末尾几行，不会把框顶出屏幕。

- 想当「长文阅读器」用：把 `max_lines` 调到 6~8，同时把 `idle_clear_s` 调大（比如 30），句子留得久一点。
- 折行宽度是屏宽的 92%（同时受 `width_ratio` 限制），缩得太窄长文会撑得很高，靠 `max_height_ratio` 兜底。

### 只看原文（不翻译）

字幕模式选**仅原文**时，程序**根本不会调用翻译**——没有 Ollama 请求、不占显存、不加延迟，端到端就是 `切句 + ASR`。适合看日语/英语直播只想看原文字幕、或翻译模型本来就不擅长的场合。

这时导出的 `transcript.txt/.md/.html` 和 `subtitle.srt/.vtt` 里也**只有原文**，不会有空行或空的译文段。

翻译后端本身不可用时（Ollama 没在跑、模型没拉下来、云端 key 被拒）也走同一条退路：**识别出来的句子照常上屏、照常写进存档和历史，只是没有译文**，并弹一次错误提示说明原因。以前这种情况会整句被丢掉——字幕框一直不出现，看起来像「什么都没识别出来」。

如果你的需求是「屏幕上看双语，但存档只留原文」，把**导出内容**设成**仅原文**、显示内容保持**原文 + 译文**即可：

| 显示内容 | 导出内容 | 结果 |
|---|---|---|
| 原文 + 译文 | 跟随显示内容（默认） | 屏幕双语，存档双语 |
| 仅原文 | 跟随显示内容（默认） | 屏幕原文，存档原文，**不调用翻译** |
| 原文 + 译文 | 仅原文 | 屏幕双语，存档只留原文 |
| 原文 + 译文 | 仅译文 | 屏幕双语，存档只留译文 |

> 设置面板里的每一项目标都只在**你真的点了**之后才写进 `settings.json`。程序自己触发的重填（托盘里切显示内容、改热词、调历史行数都会让面板重画一遍控件）不会再被当成你的选择写回去——以前这一步会让「原文 + 译文」莫名其妙变成「仅原文」，字幕框看起来就只剩原文了。

### OBS / 直播：干净字幕源

托盘菜单里的 **复制 OBS 源地址** 会把一个带 token 的本机地址放到剪贴板，粘进 OBS 的「浏览器源」就能把字幕叠到画面上：

```
http://127.0.0.1:8765/?token=YOUR_TOKEN&show=partial&lang=both
```

这一页和 `live.html` 是两套东西：`live.html` 是给人在浏览器里读的（深色背景、时间戳、历史全文），
而这一页是**给镜头看的**——透明背景、没有任何控件、只画当前这一句，字号大、带描边阴影，压在任何画面上都看得清。

| 参数 | 取值 | 说明 |
|---|---|---|
| `show` | `partial`（默认） | 当前句：还在说话时画草稿，说完就画定稿 |
| | `final` | 只画定稿，草稿不出现 |
| `lang` | `orig` | 只画原文 |
| | `trans` | 只画译文 |
| | `both`（默认） | 原文一行、译文一行 |
| `size` | 10~200 | 原文字号（px，默认 34），译文自动是它的 0.82 倍 |
| `bg` | CSS 颜色 | 只是方便你在浏览器里预览时看背景，**OBS 里别传**，否则会把透明吃掉 |

- 地址里带一个 **token**（首次启动生成后存进 `settings.json`，之后一直沿用）：不带 token 或 token 不对，`/state`、`/events` 一律返回 `403`。直接粘托盘「复制 OBS 源地址」给的完整地址，别手打。
- 页面用 **SSE** 推送，字幕一变就刷新，屏幕上是真的实时；没有新内容时连接挂着不动，不占 CPU。浏览器/网络断开会自动重连。
- 服务只绑 `127.0.0.1`，局域网里的其他机器连不上；端口由 `obs_port` 配置（默认 8765），被占用时自动顺延到后面的空闲端口，日志里会打印实际地址。
- 不想开这个服务就把 `obs_source` 设成 `false`。
- OBS 里建议：宽高拉满屏幕，「刷新浏览器当场景被激活时」勾上，自定义 CSS 保持默认（透明背景）。

### 引擎常驻与显存（LRU）

三套引擎（whisper large-v3 / sherpa-ja / SenseVoice）全常驻会吃掉大量显存。现在最多常驻
`asr_max_engines`（默认 2）套：

- 切语种时先复用已在内存里的那套，切回来**零加载**；
- 需要第三套时按最近最少使用卸载一套，日志打 `[asr] 卸载引擎 ja（LRU，常驻 1/2）`；
- **正在处理句子的引擎永不卸载**：真腾不出位置就临时超出上限（日志
  `[asr] 引擎都在处理句子，暂不卸载`），宁可多占一点显存，也不打断正在识别的那一句；
- `asr_max_engines: 1` 最省显存（等于回到「一次只留一套」的旧行为），`3`~`4` 适合频繁中日英混播。

### 多语言并显

默认译文只有简体中文。`target_langs` 给两个语言就同时上屏两种译文：

```json
{ "target_langs": ["zh", "ja"] }
```

```bat
LANlisten.exe --target-langs zh,ja
```

- **一次请求出两种**：不是跑两遍翻译。提示词要求模型按 `zh:` / `ja:` 各输出一行，程序再按标签拆开，
  所以延迟基本只增加出第二行的那几十个 token，不会翻倍。
- 两种译文在字幕框里**各占一行**（`max_lines` 是两种合起来的总行数上限）；一行放不下时**先缩字号**
  （28 → 20），缩到最小仍然放不下才逐行截断，不会出现「中文占满屏幕、日语整个消失」。
- 解析是**宽容**的：模型没按标签输出就按行序对位；只回来一种语言就只显示那一种，绝不拼接错位的文本。
- 存档、SRT/VTT、`live.html`、OBS 字幕源都会带上两种译文（两行）。
- 最多两种语言；配置里写了三种会打日志并只用前两种。

### 麦克风 + 系统混音

默认 `mic_mode: "off"`，只抓系统声音（和以前一样）。想让**自己的声音**也进字幕（联机解说、
跟着视频念、开会时两边都记），有两种用法：

| `mic_mode` | 抓什么 | 适合 |
|---|---|---|
| `off` | 只有系统声音 | 看直播、追剧（默认） |
| `mix` | 系统声音 + 麦克风，逐帧相加 | 一边放视频一边自己讲解 |
| `only` | 只有麦克风 | 纯口述、录音转字幕 |

- 混音是**逐帧相加**（两路各自重采样到 16 kHz 后对齐相加），不是简单拼接，所以两边的声音都会完整保留。
- 相加会超过 1.0 削波，所以走一层**软限幅**（0.55 以下完全不动，以上平滑压到 0.98），正常说话的音量一点不受影响。
- 麦克风比系统声音慢或者掉线时**不会卡住字幕**：系统声音作为主时钟，麦克风缺的部分补零；反过来 `only` 模式就以麦克风为主时钟。
- `mic_device` 填名字片段即可（`--list` 会把回环设备和麦克风都列出来），不填用系统默认麦克风。
- `mic_gain` 只作用于麦克风，不影响系统声音；系统声音太大声、自己太小就调它。
- 已知限制：`capture_mode: "process"`（只抓单个程序）时**不能**混麦克风，会打日志忽略 `mic_mode`——进程级捕获走的是另一套 API。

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
- 整个功能关掉：把 `settings.json` 里的 `"save_transcript"` 改成 `false`——上面五个文件（txt/md/html/srt/vtt）**一起停止写入**，不是只关文本那两个。只想关字幕文件就用 `save_subtitle_file`。日志是另外一份，不写字幕正文，详见 [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md)。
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
| `unload_model_on_exit` | `true` | 退出时把模型从显存卸载（Ollama 服务继续跑，下次启动仍快） |
| `exit_drain_s` | `6.0` | 退出前最多等这么多秒，让最后几句翻译落地；等不到的按原文记入字幕文件 |
| `mt_fallback_cloud` | `true` | 本地失败时退回云端（需要有凭据） |

- 首次唤醒约 5 秒，之后每句 **0.25~0.35 秒**。
- **重要**：`num_ctx` 要与 Ollama 常驻实例一致（默认 2048）。不一致时 Ollama 会重载模型，每句多花 5 秒左右。实测 2048 与 4096 的显存只差 70MB（5.54 vs 5.61 GB）、速度一样（72 vs 71 tok/s），所以取小值即可——字幕单句很短，2048 远远够用。
- 质量取舍：日常对话和云端基本一致；俗语、俚语明显不如云端（「机不可失」会被译成「睡懒觉就会输」）。想换回云端把 `mt_backend` 改成 `cloud`。

### 热词词典（人名、作品名不再被听错）

设置面板 → **编辑热词**，或直接改 `%APPDATA%\LANlisten\hotwords.txt`。保存后**下一条字幕**就按新规则显示，已经上屏的字幕不会回头改。

一行一条，两种写法：

| 写法 | 作用 | 例子 |
|---|---|---|
| `错=对` | 后置替换：定稿文本里把错词换成正确写法 | `兰里森=LANlisten`、`泰坦尼可号=泰坦尼克号` |
| 只写一个词 | 热词：参与**模糊修复**，把听错一两个假名的写法拉回来 | `ハイタイ`、`タイタニック` |

- **热词不会改变识别结果本身**，它只在识别完之后修文本。这是刻意的：Whisper 在不采样时几乎是确定性的，给它提示只能「加」词，安静的段落会被提示词带出幻觉，而 Whisper 本来就会在静音上打转。
- 替换规则只在词边界开始；模糊修复只在**假名**上做，最多差两个字、至少 3 个字才动手，所以不会把正常词改坏。
- 中文的错别字请写进 `错=对`（一个汉字就是一个音节，`泰坦尼可`和`泰坦尼克`属于两个词，模糊修复故意不碰）。
- 规则可以带标点和符号，不会在句末被截断（`Wi-Fi`）。
- 上限 500 条，超出部分忽略。

规则也可以直接写进 `%APPDATA%\LANlisten\settings.json`，和文件里的合并：
`hotwords`（字符串列表，等同只写一个词）与 `replace_rules`（`{"错": "对"}` 或 `[["错", "对"]]`，等同 `错=对`）。文件更适合日常维护，配置项适合随配置一起分发。

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `hotword_fuzzy` | `true` | 是否启用模糊修复 |
| `hotword_fuzzy_sim` | `0.70` | 相似度阈值。误伤正常词就调高（`0.85`），漏修就调低 |

### 数字与句读（三 → 3，日语补句号）

两个开关默认都开，改 `%APPDATA%\LANlisten\settings.json` 后重启生效（设置面板里没有这两个开关，只能改配置文件）：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `normalize_numbers` | `true` | 中文/日语里的数字转成阿拉伯数字：`三千五百块` → `3500块`，`百分之三十` → `30%` |
| `ja_punctuate` | `true` | 日语结果补标点：转折词后补「、」，句尾缺「。」时补上 |

- 原则是**宁可少转，不可改坏**：惯用语不转（`一流`、`万一`、`十分`、`一切`、`乱七八糟`…）；单个数字只有后面跟量词（`个月`、`円`、`人`）才转，所以「一般人」不会被改成「1般人」；`十分钟` 这类时长会正常转成 `10分钟`。
- 只对中文和日语生效（`lang` 是 `zh` / `ja` / `auto` 时），英、韩不动；只改原文，不影响译文。

### 全局热键

程序在后台、字幕框没有焦点时也能用。默认开着，一共五个：

| 默认组合 | 动作 | 说明 |
|---|---|---|
| `Ctrl+Alt+P` | 暂停 / 继续 | 识别和翻译都停，字幕框留在屏幕上 |
| `Ctrl+Alt+O` | 切显示模式 | 原文+译文 → 仅原文 → 仅译文，循环 |
| `Ctrl+Alt+H` | 切历史字幕 | 显示 / 隐藏历史行 |
| `Ctrl+Alt+C` | 清屏 | 清掉当前句，历史保留 |
| `Ctrl+Alt+Q` | 退出 | 等同托盘「退出」 |

改 `settings.json` 里的 `hotkeys` 换组合，动作名只有 `pause` / `mode` / `hist` / `clear` / `quit`：

```json
"hotkeys": {"ctrl+shift+p": "pause", "ctrl+alt+m": "mode"}
```

- **必须带至少一个修饰键**（`ctrl` / `alt` / `shift` / `win`）。像 `f10` 这种裸键会被拒绝注册，免得抢走正常输入。
- 组合被别的程序占用、或写法不认识时，程序不会崩，只在启动日志里记一行 `[hotkey] 未注册 <组合>: <原因>`。
- 想彻底关掉热键，把 `hotkeys` 设成 `{}`。

### 设置面板

| 项目 | 说明 |
|---|---|
| 识别语言 | 自动识别 / 日语 / 英语 / 韩语 / 中文。**知道语种就先选上**，准确率和速度都更好 |
| 显示内容 | 原文 + 译文 / 仅原文 / 仅译文 |
| 导出内容 | 跟随显示内容（默认）或强制 原文 + 译文 / 仅原文 / 仅译文 |
| 字号 | 0.6 ~ 2.4 倍 |
| 背景不透明度 | 0.15 ~ 0.95 |
| 行数 | 每块最多几行，1 ~ 12 |
| 字幕宽度 | 占屏幕宽度比例 0.40 ~ 1.00 |
| 最大高度 | 整框不超过屏幕高度的 30 ~ 90% |
| 空闲清除 | 多久没新字幕就自动隐藏（秒） |
| 显示器 | 字幕框放在哪块屏（多屏时） |

### 字幕显示配置

改 `%APPDATA%\LANlisten\settings.json`，改完重启程序生效（也能在设置面板里改一部分）：

| 配置项 | 默认值 | 说明 |
|---|---|---|
| `subtitle_mode` | `both` | 显示内容：`both` 双语 / `orig` 仅原文 / `trans` 仅译文 |
| `export_mode` | `auto` | 导出内容：`auto` 跟随 `subtitle_mode` / `both` / `orig` / `trans`。只影响 txt、md、html、srt、vtt 落盘内容，不影响屏幕显示 |
| `max_lines` | `2` | 原文/译文各自最多几行（1~12）。调到 4~6 即「长文模式」 |
| `max_height_ratio` | `0.72` | 整框最大高度占屏高比例（0.30~0.95），原文+译文共享 |
| `history_count` | `3` | 历史字幕保留几句（0~8），0 = 关闭 |
| `show_original` | `true` | **旧键，仅兼容**：读旧配置时映射成 `subtitle_mode`，保存时自动回写 |
| `history_saved` | `3` | 上面那个开关被关掉后，记着原来的行数，方便再打开 |
| `idle_clear_s` | `7.0` | 多久没有新字幕就清空当前句（历史仍然保留），秒 |
| `save_transcript` | `true` | 关掉就五个文件全不写（txt/md/html/srt/vtt）；只关字幕文件用 `save_subtitle_file` |
| `ask_keep_transcript` | `true` | 退出时问「保留还是删除本次字幕」 |
| `translate_partial` | `false` | 改成 `true` 则半句也先翻一版（更即时但译文会抖） |
| `tick_ms` | `100` | VAD 多久看一次缓冲。越低草稿出得越快，CPU 也越忙（100 = 每个 tick 5 帧） |
| `partial_interval_s` | `0.30` | 同一句两次草稿之间的最小间隔（秒）。调到 `0.6~0.9` 可省 CPU |
| `partial_min_growth_ms` | `150` | 草稿之间至少要有多少**新语音**（毫秒）。停顿时不重复识别同一段 |
| `min_partial_chars` | `4` | 草稿短于这个字数就不上屏，避免一两个字闪来闪去 |
| `obs_source` | `true` | 是否开本地 OBS 字幕源（`obs.py`），关掉就不占端口 |
| `obs_port` | `8765` | OBS 字幕源的端口，被占用时自动往后顺延 |
| `mic_mode` | `off` | 麦克风：`off` 只抓系统声音 / `mix` 系统声音 + 麦克风混在一起 / `only` 只听麦克风 |
| `mic_device` | `""` | 麦克风名字片段或设备 id，空 = 系统默认麦克风 |
| `mic_gain` | `1.0` | 麦克风混入前的增益（1.0 原样），自己声音偏小就调 1.5~2.5 |
| `target_langs` | `[]` | 译文语言列表，空 = 简体中文；给一个换目标语；给两个（如 `["zh","ja"]`）**同时显示两种译文** |
| `asr_max_engines` | `2` | 常驻 ASR 引擎上限（1~4），超出按 LRU 卸载；正在识别的那一套永不卸载 |
| `streaming_asr` | `"whisper"` | 原文增量草稿：`whisper` 仅复用常驻 CUDA Whisper；`off` 关闭。SenseVoice/sherpa 仍走整段节流草稿 |
| `streaming_step_ms` | `0` | 逐次解码的最小步长（毫秒）。0 = 按模型自动（large-v3 750 / medium 与 turbo 500 / small 250），显式值限制在 250~5000 |

#### 草稿字幕怎么滚

讲话过程中画面上的原文是**实时草稿**，但不同路由的生成方式不同：

- **Whisper + CUDA（真增量）**：常驻模型只对新到的音频续解，LocalAgreement 只把连续多帧相同的
  前缀算作已确认；已确认前缀只增长。Whisper 最后两个词/字会暂缓点亮，等更多音频同意才释放，
  所以暗色尾巴仍可能缩短或改写。small 模型在 GPU 上实测英文 RTF 0.309、中文 0.257；large-v3
  在 750 ms 步长下英文 RTF 0.40~0.50、首稿约 1.8 秒。模型越大，自动步长越保守。
- **Whisper + CPU（句末整句）**：实测 RTF 4.08~4.32，不挂逐字草稿，避免越识别越落后。
- **SenseVoice / sherpa 离线路线**：仍按 `partial_interval_s` 对当前整段音频做时长节流草稿；
  日语/中文的 CPU sherpa 草稿实测每句约 30~120 毫秒。
- **定稿**：停口 200 毫秒触发 VAD 句末，**整句离线识别是唯一权威原文**，随后整句翻译、写历史
  和字幕库。流式草稿即使标了 final 也不落盘；若草稿整段被静音或幻觉过滤掉，仍会回退到整句识别。
- **队列**：草稿只保留最新，整句终稿不能丢；退出时会先冲掉未结束的句子再释放模型。

想调整整段草稿的间隔：`partial_interval_s` 调 `0.6` 更省 CPU，`0.5~0.9` 更稳但更慢。
固定音频的完整延迟/准确率/内存矩阵、CPU 8 线程反而更慢的原因与复现命令见
[docs/benchmarks/README.md](docs/benchmarks/README.md)。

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

sherpa 的轻量模型（日语 zipformer ~70 MB、SenseVoice ~240 MB）由 `LANlisten.spec` 收进
`_internal\models-asr\`，运行时按下面的顺序找 `<模型目录名>`：

1. `_internal\models-asr\`（打包版自带；PyInstaller 6 把 data 放这里）
2. `LANlisten.exe` 同级的 `models-asr\`（手动放，或自己打包时一起塞进去）
3. `%APPDATA%\LANlisten\models-asr\`
4. 源码运行时的仓库根 `models-asr\`

少一个就会退回 whisper。中文退回 whisper 时，whisper 会在音乐/静音段复述加标点用的
initial_prompt，字幕就变成「这是中文字幕，请加标点」「字幕由中文字幕提供」这类假台词。

---

## 命令行参数

从命令行跑（会输出到控制台而不是日志文件）：

```bat
LANlisten.exe --lang ja            :: 锁定日语
LANlisten.exe --no-orig            :: 只显示译文（subtitle_mode=trans）
LANlisten.exe --orig-only          :: 只显示原文（subtitle_mode=orig）
LANlisten.exe --max-lines 6        :: 每块最多 6 行（1~12）
LANlisten.exe --export orig        :: 存档只留原文（auto/both/orig/trans）
LANlisten.exe --list               :: 列出可采集的回环设备
LANlisten.exe --device "扬声器"      :: 指定采集哪块声卡
LANlisten.exe --seconds 30         :: 30 秒后自动退出（调试用）
LANlisten.exe --file a.wav         :: 用音频文件代替系统声音（调试用）
LANlisten.exe --process PotPlayer  :: 只抓这个进程的声音
LANlisten.exe --mic mix            :: 系统声音 + 麦克风一起识别（off/mix/only）
LANlisten.exe --mic-device "麦克风"  :: 指定用哪个麦克风
LANlisten.exe --target-langs ja   :: 译文用日语（默认简体中文）
LANlisten.exe --target-langs zh,ja :: 中英日双语并显，两种译文同时上屏
LANlisten.exe --model my-cloud-model :: 云端翻译后端用的模型名，和本地识别模型无关
LANlisten.exe --list               :: 列出回环设备**和**麦克风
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

正式发布请用 `python scripts\build_release.py`（默认不带任何 ASR 权重）。它会运行 PyInstaller，随后从当前 Python 环境的 `site-packages\nvidia\` 自动把 cuBLAS、cuDNN、CUDA Runtime 与 NVRTC 的 DLL（17 个，约 1.95 GB）放进 `dist\LANlisten\cuda\`，缺文件会直接失败，不产出一个到 GPU 才炸的包。权限文本随 `licenses\nvidia-cuda\` 与 `licenses\nvidia-cudnn\` 一并打包。

需要更小的 CUDA 裁剪便携包时，显式运行 `python scripts\build_release.py --variant slim`，产出 `release\LANlisten-<版本>-windows-x64-slim.zip`。它不再把 cuDNN、CUDA Runtime 和 NVRTC 复制进 `cuda\`，该目录只保留 `cublas64_12.dll` 与 `cublasLt64_12.dll`；`_internal\ctranslate2\cudnn64_9.dll` 是 ctranslate2 wheel 自带的轻量加载器，原样保留。已用 faster-whisper large-v3 的 CUDA float16 真实识别验证；其他 ASR 引擎、设备、模型格式或量化未覆盖，不适用时请改用默认 full。slim 只提供便携 ZIP，不能和 `--installer` 一起使用。

只在手动运行 `python -m PyInstaller --noconfirm LANlisten.spec` 时需自行处理 CUDA 库。先移走已有 `dist\LANlisten\models`，因为 `--noconfirm` 会删除整个输出目录；PyInstaller 不会自动收集 pip 包的 NVIDIA 运行库，打包后按下面复制到 `dist\LANlisten\cuda\`（上面的正式脚本已自动完成，无需再手动跑）：

```powershell
Move-Item dist\LANlisten\models _stash_models
Move-Item dist\LANlisten\cuda   _stash_cuda
```

否则 GPU 识别会在第一次真正解码时失败并报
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
| 中文字幕总是「这是中文字幕，请加标点」「字幕由中文字幕提供」 | 中文没走到 SenseVoice，退回了 whisper 并复述 initial_prompt。检查 `models-asr\` 是否就位（见「模型」一节），日志里应有 `引擎 sensevoice 就绪`；只有 `引擎 sensevoice 失败` 才是真问题 |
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

---

## 隐私与录音

`mic_mode` 可以把麦克风和系统声音一起录进来，这意味着它可以录到通话另一头的人；`mix` 和 `only` 还会把屋里在场的人一并录进去。能不能这么做取决于所在地的法律，以及你所录内容的平台条款——这一点本工具无法替你判断。

具体细节都在 [PRIVACY.zh-CN.md](PRIVACY.zh-CN.md)（英文版 [PRIVACY.md](PRIVACY.md)）：它录什么、写到磁盘的什么位置、什么情况下才有内容离开本机（默认不会，默认走本机 Ollama）。简单说：音频不出本机，只有识别出的文字在你自己配置了云端翻译时才会发出去，且最多附上四组上文的原文与译文——`mt_send_context` 设成 `false` 就只发当前这一句。日志不含字幕正文，但可能留下设备名、模型名和端口。安全问题请按 [SECURITY.md](SECURITY.md) 的说明私下报告。
