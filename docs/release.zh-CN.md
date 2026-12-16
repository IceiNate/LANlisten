# Windows 构建、CI 与发布核验

本文说明 LANlisten 怎样从源码生成可分发的 Windows 产物。它记录的是仓库里
的打包规则和验证步骤，不代表已经创建或发布某个版本。实际产物只存在于构建
机器的 `release/`（已由 `.gitignore` 排除）；不要提交 ZIP、安装器或校验文件，
也不要在没有产物时补写校验值。

## 产物与默认内容

| 产物 | 何时生成 | 内容 |
|---|---|---|
| `release/LANlisten-<版本>-windows-x64-portable.zip` | `scripts/build_release.py`（默认 full） | `LANlisten/` 单目录程序、说明、许可文本与完整 CUDA 运行库；解压即可运行 |
| `release/LANlisten-<版本>-windows-x64-slim.zip` | `scripts/build_release.py --variant slim` | 同一个便携程序，但 `cuda/` 只带 cuBLAS/cuBLASLt 两个 DLL；不支持安装器 |
| `release/LANlisten-Setup-<版本>.exe`，必要时连同 `.bin` 分卷 | 构建时加 `--installer` | Inno Setup 6 安装器；有分卷时必须一起下载到同一目录 |
| `release/SHA256SUMS.txt` | 上述构建成功后 | 覆盖本次发布目录内每个便携包、安装器及其分卷 |

默认产物是应用代码、Python 运行时、许可证和必需的第三方运行库。**不含
Whisper、SenseVoice 或 ja-en/ReazonSpeech 的 ASR 推理权重**，即使检出目录的
`models-asr/` 已有模型。应用导入 faster-whisper 时必需的 Silero VAD v6 小模型
（约 1.25 MB，随 wheel 提供）不属于可下载的 ASR 权重，始终存在；其来源、
MIT 许可与位置见 `THIRD_PARTY_NOTICES.md` 和 `licenses/README.md`。

默认仍是 full。slim 是显式选择的便携变体：`cuda/` 只有 `cublas64_12.dll` 与
`cublasLt64_12.dll`，不收集 cuDNN、CUDA Runtime 和 NVRTC；ctranslate2 wheel
自带的轻量 `_internal/ctranslate2/cudnn64_9.dll` 保留。它的实测覆盖范围是
faster-whisper large-v3 的 CUDA float16 真实解码；其他 ASR 引擎、设备、模型
格式和量化未覆盖，不适用时改用 full。slim 仅供便携使用，拒绝 `--installer`。

### 2026-12-16 本机构建证据

本机以 full 变体生成了 1.0.0 的便携包与分卷安装器；这些文件只在构建目录，
尚未上传发布页。每个构建目录的 `SHA256SUMS.txt` 是该轮唯一的校验来源；
不要把这个文件里的摘要回写进包内文档，否则重打包又会产生另一轮摘要。

`scripts/check_dist.py release --installer --version 1.0.0` 通过：3 项校验、
ZIP CRC/文件清单/说明文件/17 个 CUDA DLL 均正常、无 ASR 权重、安装器与分卷
齐全。`scripts/smoke_portable.py` 在隔离配置中完成原生启动与干净退出（18.2 s）。
离线测试在 Python 3.12.13 上为 **469 passed, 1 skipped**；跳过项是未设置的
可选真人说话人 manifest。large-v3 CUDA 另外完成 **100 轮/318 s** 的流式
引擎浸泡：100/100 定稿含参考句，工作集 709.55–712.09 MiB，首尾仅增长
2.54 MB；这是引擎级，不是 GUI 采集长跑。这不是签名产物，也不是干净
Windows 虚拟机验收。

### 2026-12-17 本机补证（安装器端到端 + 便携包 GUI 采集浸泡）

`scripts/check_dist.py release --installer --version 1.0.0` 再次通过：3 项校验、
1176 个常规文件、无 ASR 权重、17 个 CUDA DLL、安装器与分卷齐全。

构建前置：默认 `full` 便携包要求构建机解释器的 `site-packages/nvidia/` 下已有
cuBLAS、cuDNN、CUDA Runtime、NVRTC 的 17 个运行时 DLL，缺一个
`scripts/build_release.py` 就拒绝构建。因此发布机与 CI 都需先
`python -m pip install -r requirements-cuda.txt`（`ci.yml` 的 package job 与
`release.yml` 的 build job 已内置该步骤，版本与 1.0.0 实测一致）。

- **安装/卸载端到端**：把安装器与其 `.bin` 分卷复制到 `%TEMP%` 后以
  `/VERYSILENT` 安装，退出码 0、耗时 98.9 s、落地 1179 个文件 /
  2,376,694,959 B，安装日志 444,716 B 且含 `Installation process succeeded`；
  随后用卸载程序 `/VERYSILENT` 卸载，退出码 0，安装目录与注册表项均无残留，
  `%APPDATA%\LANlisten` 用户数据未受影响。
- **带说话人模型重装复核**：同一流程在新构建上重跑，退出码 0、耗时 67.1 s、
  落地 1178 个文件 / 2,400,435,311 B（比上轮多 28 MB 的 CAM++ ONNX 及其
  Apache-2.0 文本）。装完 `SherpaSpeakerEmbedder` 直接可用：192 维，`zh`/`ja`/`en`
  三条测试音频的余弦相似度 0.083 / 0.008，不是恒定向量。启动后播放 `zh.wav`
  三次，新会话写入的字幕库行拿到 `spk-1`，且本段日志没有
  `说话人模型不可用`（那行只出现在上一版安装的旧段里）。
- **原地运行会失败**（已定因）：在仓库的 `release/` 目录内直接运行同一个安装器
  会在 0 s 内返回退出码 1 且不写日志，同一文件复制到 `%TEMP%` 即正常；安装器
  自己的 `/HELP` 在同一目录仍返回 0。验收与下载后的实际使用应在空目录进行，
  不要把仓库目录当成验收位置。
- **便携包 GUI 采集浸泡**：`LANlisten.exe --file <en.wav ×100 拼接，765.2 s>
  --mic off --orig-only --export auto --lang en`，隐藏桌面、隔离 `%APPDATA%`：
  72 条定稿、19 条丢弃、0 崩溃，导出 `subtitle.srt/vtt`、`transcript.md/txt`、
  `live.html` 齐全；工作集 817–2513 MB（载入阶段峰值 3186 MB），末段较首段
  −154 MB，GPU 占用 6.8–11.1 GB，线程与句柄数全程不增长。这是 GUI 采集链路，
  不是引擎级 `--loops` 浸泡。
- **说话人模型随包**（原缺口已补）：`_internal/models-speaker/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx`
  （28,281,165 B，Apache-2.0，来自 sherpa-onnx 的 `speaker-recongition-models`
  发布）由 `scripts/build_release.py` 的 `stage_speaker_model()` 校验大小与
  sha256 后复制，`audit_build_tree()` 只放行这一个文件名；`ci.yml` 与
  `release.yml` 在构建前用 curl 抓取，抓不到时构建仍成功（只打 NOTICE），
  运行时标签自动关闭。实测：安装后播放 `zh.wav` 与 `test_ja_1.wav`，字幕库
  `segments` 表出现 `speaker_id` `spk-2`/`spk-3`、`speaker_label`「说话人 2/3」。
- **说话人标签不进纯文本导出**：标签只走 overlay 与字幕库；导出的
  `transcript.txt/md` 没有说话人列（改名与编辑在字幕库/编辑器里做）。
- **安装器不含模型权重**：装完只装运行时。首个会话前要么新建
  `%APPDATA%\LANlisten\models`（`mklink /J` 指向已有权重），要么先跑
  `python download_models.py --wizard`，否则日志报
  `ModelNotInstalledError: 找不到 whisper large-v3 模型目录`。

### 2026-12-17 低配档实测（CPU int8 small）

隔离配置 `%APPDATA%\LANlisten\settings.json`：`asr_model=small`、`device=cpu`、
`asr_compute_type=int8`、`asr_max_engines=2`、`speaker_labels=false`，
`asr_model_dir` 指向 `models--Systran--faster-whisper-small/snapshots/536b0662…`。
载入 0.9 s、引擎就绪 3.3 s。循环播放 `zh.wav` 与 `en.wav` 共 129.3 s，日志 24 条
（zh 1 条、en 23 条）：en 的 ASR 平均 1.68 s（1.44–2.95）、端到端平均 4.23 s
（峰值 8.47）；zh 单条 ASR 2.84 s、端到端 6.96 s。按音频时长折算 RTF 约为
en 0.235 / zh 0.508。这只是参考值：本机是桌面 CPU，不代表低端笔记本或
4 GB 级小机的上限，也不是多路并发下的结论。

## 构建环境与首次构建

在 Windows x64、仓库根目录的 PowerShell 中执行。构建要求 CPython 3.12 x64
和**精确版本** PyInstaller 6.22.3；版本不符会直接失败，避免用未验证的打包器
产出发布文件。需要 Inno Setup 6 时才安装编译器：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt pytest pyinstaller==6.22.3

# 仅准备安装器时；已经安装过可跳过。
winget install --id JRSoftware.InnoSetup --exact --accept-source-agreements --accept-package-agreements

.\.venv\Scripts\python.exe scripts\build_release.py --dry-run
.\.venv\Scripts\python.exe scripts\build_release.py

# 可选：cuBLAS/cuBLASLt 便携包；先干跑时在命令末尾加 --dry-run。
.\.venv\Scripts\python.exe scripts\build_release.py --variant slim
```

`--dry-run` 只检查平台、PyInstaller 版本、版本号与输入文件，不构建、不写
`release/`。它会打印计划生成的路径；不会联网下载模型或编译器。

需要安装器时另加 `--installer`（也可用 `--iscc <ISCC.exe 的完整路径>`）；
`--iscc` 不能脱离 `--installer` 单独指定。脚本依次查找显式路径、`PATH`、
`%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe` 及默认 Program Files 位置。
找不到时会在删除旧产物前明确报错；不会伪造安装器。也可用上面的 winget
安装，再重新运行。安装器由脚本调用 ISCC 生成，版本通过 `/DMyAppVersion`
同时提供给安装器名、卸载登记与载荷。

真实构建会清理 `dist\LANlisten`、`build\LANlisten` 与 `release` 下旧产物，
然后以 `-m PyInstaller --clean --noconfirm` 重建。它不删除源码、虚拟环境、
`models-asr/` 或模型缓存。只应在专用构建目录运行；不要并行启动两个会清理
同一个 `dist/`、`build/`、`release/` 的构建。ZIP 使用固定文件时间戳、固定
入口顺序及 ZIP64，说明文件固定为 UTF-8 BOM/CRLF；原生 DLL 等二进制内容本身
未做跨机器逐字节复现承诺，因此以本次生成的 `SHA256SUMS.txt` 为准。

## 版本、校验与安装器

版本号优先级为 `--version`、环境变量 `LANLISTEN_VERSION`、
`install.iss` 的 `MyAppVersion`（当前缺省 1.0.0）。传给 `--version` 的版本
须为 `主.次.修订` 形式的 SemVer，可带预发布/构建后缀；发布标签可写
`v<版本>`，脚本会去掉这个前导 `v`。示例：

```powershell
$env:LANLISTEN_VERSION = '1.1.0-rc.1'
.\.venv\Scripts\python.exe scripts\build_release.py --installer
Remove-Item Env:\LANLISTEN_VERSION
```

不要只改 tag 而让资产仍叫旧版本。正式发布前更新版本来源，并确认便携包名、
安装器文件名和发布标签一致。安装器会注册到当前用户的 Programs and Features；
卸载删除安装目录，但保留 `%APPDATA%\LANlisten` 中的日志/转写等用户数据。
没有配置 Authenticode 证书，流水线不签名；不要把它描述成已签名安装包。

`SHA256SUMS.txt` 使用小写十六进制、两个空格和相对文件名。实际拿到成品后，
先确认校验文件与资产来自同一发布页，再核对；校验文件只能用于检查完整性或
发现损坏/错配，不能替代对发布者身份的信任。在**下载文件所在的空目录**中：

```powershell
# PowerShell: 任一行不符即报错；文件缺失也会报错。
$bad = $false
Get-Content -LiteralPath .\SHA256SUMS.txt | ForEach-Object {
    $expected, $name = $_ -split '  ', 2
    if ((Get-FileHash -Algorithm SHA256 -LiteralPath $name).Hash.ToLowerInvariant() -ne $expected) {
        Write-Error "SHA-256 mismatch: $name"; $bad = $true
    }
}
if ($bad) { throw 'Checksum verification failed' }
```

```sh
# Git Bash / WSL，在下载目录内：全部成功且无失败项才算通过。
sha256sum -c SHA256SUMS.txt
```

上例是拿到产物后的核验方法，不是当前仓库已有发布文件的证明。若安装器生成
`.exe` 和 `.bin`，两种命令都依赖文件保留原 basename 并位于同一目录。默认
便携包不含 ASR 权重；先按说明完成首次运行准备，再做识别冒烟测试。不要用
开发机的 `%APPDATA%` 缓存或开发目录中的权重替发布包“补齐”验证结果。

## 模型获取与首启说明

默认便携包不带权重。主程序已接入硬件扫描与缺失模型向导；本节记录当前
代码的入口和行为。**2026-12-16 已在参考机用向导真实补齐全套 gpu-high
模型（large-v3 5 个文件，网络传输 3,088,352,351 字节，SHA 校验通过），
并在源码环境用该权重完成 CUDA float16 基准；尚未在干净 Windows 用户中
从发布包完成同一流程与重启冒烟。** 因此下面的按钮可用不等于发布已通过
下面的验收清单。

### 入口与界面行为

1. 从托盘菜单或设置面板点 **硬件与模型…**，打开标题为
   “LANlisten · 硬件与模型”的窗口。识别翻译仍需本机 Ollama 服务；
   向导扫描和下载都不会启动或停止该服务，服务未运行时拉取会失败。
2. 打开或点 **重新扫描** 只检测硬件和本机文件，不下载。窗口显示 GPU/CPU
   信息、按显存取档的推荐档位、翻译模型和 ASR 模型/设备/精度，并列出每项
   是已存在还是待补齐。`auto` 档位来自实际硬件检测，不是仅按机器名硬编码。
3. 点 **补齐缺失模型并应用** 才联网：Ollama 标签经本机回环服务拉取，
   缺失的 Whisper 文件从 Hugging Face 固定 revision 获取，两个内置离线
   sherpa 包从 GitHub Release 获取。窗口异步显示进度；完成后重新扫描。
   关闭窗口会请求取消，已下载的完整文件仍保留供重试。
4. 全部成功才把档位写回配置并保存，提示需**重启 LANlisten** 生效。
   Ollama 不可达、网络/磁盘错误、校验失败或取消会显示失败；其他组件可能
   已安装，不会把该次操作报告为完成，也不会把新档位当作已应用。修正后
   重新扫描再补缺即可，不需要整个原样重下。

模型根目录由 `download_models.target_dir` 选择：程序/源码所在目录可写时用
其下 `models` 与 `models-asr`，否则退回 `%APPDATA%\LANlisten` 下的同名
目录；实际路径在扫描结果中列出。仅补缺失项：

- **Ollama**：按档位选择真实标签（如 `qwen3.5:9b`、`qwen3.5:4b-q4_K_M`、
  `qwen3.5:2b-q4_K_M`、`qwen3.5:0.8b`）。已由 `/api/tags` 列出则跳过；
  缺失则请求 `/api/pull`，结束后再查 `/api/tags` 确认标签存在。模型完整性
  由 Ollama 的拉取流程负责，向导不另行计算大权重哈希。
- **faster-whisper**：按档位选 `large-v3`、`medium` 或 `small`，下载其
  Hugging Face 固定 revision 下缺失/大小不符的文件；下载后校验目录中列出的
  SHA-256。已经完整存在的文件按大小跳过，不重新哈希数 GB 权重。
  HTTP 传输对瞬时断连、408/429/5xx 退避重试；若本机 Python 的 TLS
  ClientHello 被网络边缘持续重置，则改用 Windows 自带 `curl.exe` 的
  Schannel 栈续传，不会写死任何镜像域名。curl 仍失败才把该次操作报错。
- **内置离线 sherpa 包**：检查目标目录非空即视为已存在；缺失时下载归档，
  有上游公布或锁定的 SHA-256 就校验，没有公布的旧归档只能记录实际摘要并
  向结果附加警告；随后安全解包到临时目录，成功后才换入正式目录。失败会
  清理临时目录和该次归档，不把半文件当作有效权重。

可选的流式 sherpa 识别模型不在此默认向导中自动拉取；默认流式预览仅在
已常驻 Whisper 运行于 CUDA 时启用（CPU 实测 RTF>4，自动退回句末整句路径）；
大模型使用更慢的草稿解码步长（large-v3 默认 750 ms，small 250 ms）；
`streaming_step_ms` 可显式覆盖，
路由未选 Whisper 时自动跳过预览，不改写路由或额外加载权重。说话人标注模型也不由该向导下载或随包分发：配置
`speaker_models_dir`/`speaker_model_path`，或由开发者自备模型；缺失时该
功能停用并在日志说明，离线翻译和字幕不受影响。

### 获取模型的现行事实

- `scripts/build_release.py` 从不下载模型，也不把开发机的权重带进产物。
  它接受 `--bundle-models` 只用于另做经法务确认的 SenseVoice 变体；普通发布
  不加此开关。该变体不是默认发布内容，当前 v4 只允许 SenseVoice 的
  `model.int8.onnx` 与 `tokens.txt`，绝不收集 ja-en 权重、Whisper 权重或
  ONNX Runtime 的样例数据。
- 开发环境既有的 `download_models.py` 命令行支持 `--check` 和跳过某类模型
  等参数，与 GUI 向导是两个入口；不要把开发脚本的选项当成窗口按钮。
- 官方默认发布不转载 Whisper/SenseVoice/ja-en 权重。ja-en/ReazonSpeech 权重
  的再分发许可尚未确认，默认构建套件乃至显式 SenseVoice 构建都不收集它们；
  Whisper 各变体和 SenseVoice 也有各自的许可/归属条件。若向导将来从上游
  直接下载，应展示对应来源与条款，用户在自己的机器上完成获取。窗口目前
  有来源与许可约束提示，但没有逐包许可确认页；本项目不能因此声称这些权重
  视为 MIT 或可无条件再分发。

发布前实测清单（以下仍未全部完成，不能把本机干跑当成勾选依据）：

- [ ] 用真实入口写明命令或界面步骤；在全新 Windows 用户、无仓库、无开发
      `models-asr`/`%APPDATA%` 缓存的机器上验证。
- [ ] 无权重时应用明确提示需要什么，下载位置在用户可写目录；确认便携包
      解压目录可写/只读两种情况下的行为。
- [ ] 首启向导或 CLI 的准确参数（例如跳过语音合成/下载哪类模型）来自
      实际测试，不在文档猜测；不要承诺尚未存在的命令参数。
- [ ] 网络失败、空间不足、哈希不符和重试不留下会被当作有效权重的半文件；
      说明下载是否自动校验 SHA-256 以及失败时的用户动作。
- [ ] 许可确认/归属提示可见，明确下载源；说明可选说话人模型与流式模型的
      单独获取方式；验证不使用开发机残留模型完成测试。

## CI 与自动化发布

### 持续集成：`.github/workflows/ci.yml`

Windows runner、Python 3.12、只用读取仓库内容的最小权限，带路径/事件并发
组、每 job 超时与 pip 缓存。`unit` job 安装锁定运行依赖、pytest 与
PyInstaller 6.22.3，以无模型、无 GPU 的真实单元测试为目标；设置
`HF_HUB_OFFLINE=1` 和 `LANLISTEN_BUNDLE_MODELS=0`，积分/真实模型测试不应进入
该套件。`.gitignore` 只放行 `tests/conftest.py`、`tests/ui_test_support.py`
和 `conftest.py` 中 `_KEEP` 列出的 21 个 pytest 模块；其余依赖本机路径与
音频设备的开发探针继续忽略。`git add --dry-run tests` 应列出 23 个文件；
这些文件仍需进入新提交，CI 才能在新 checkout 中看到它们。工作流会拒绝收集
到零测试的假绿。PR 的 `package` job 做
干净 PyInstaller 构建、产物排除审计并跑无权重便携包启动冒烟；构建失败时
该 job 失败，不发布任何东西。`main` 的构建可用于人工下载校验，但不自动发
Release。

### 发布：`.github/workflows/release.yml`

仅 `workflow_dispatch` 或匹配 `v*` 的 tag push；使用同一 Windows/Python 3.12
工具链、最小 `contents: write` 权限、超时、非取消并发，且不依赖 PR 缓存。
流水线依次运行单元测试、带 `--installer` 的干净构建（runner 预装 Inno Setup
6）、检查安装器存在和校验文件，然后把本次运行新建的发布资产上传为 workflow
artifact。只在这个分支（tag 或手动指定已有 tag）上运行发布步骤，并用
GitHub CLI 创建/补齐对应 GitHub Release、上传 portable ZIP、安装器 exe/bin
及 `SHA256SUMS.txt`。不登录或发布到 PyPI，不在日志里输出 token。

仅发布负责人执行，代理不得代为 commit/push/tag/建 Release。建议流程：

1. 审定并提交测试、依赖锁定、本目录文档、通知与许可证；确认默认归档审计
   排除所有权重，确认法律清单中英特尔/NVIDIA 运行库、pystray 源码可替换性
   与可选模型归属事项已完成。不要仅凭 CI 通过认定法律义务已满足。
2. 更新版本来源；在干净的 Windows 构建机实跑 `--installer`，核对 `release/`
   文件列表、校验值、安装/卸载与无开发缓存时的首启行为，按上面的验收清单
   记录实测证据；尚未验证的项目不得改写为已通过。
3. 在包含全部修复的提交上创建例如 `v1.1.0` 的 tag 并推送，触发发布工作流；
   手动运行 `workflow_dispatch` 时也必须提供已有且指向该提交的 tag，不在
   旧提交的 tag 上临时发布新代码。校验失败或构建失败的上传 job 不发布。
4. 在发布页下载全部资产再跑上面的校验命令；可以把原始校验文本作为消息
   单独核对。记录实际标签、提交 SHA、文件大小和校验值，不把本地干跑或 CI
   检查通过写成“已发布”。若 GitHub Actions 有平台政策限制，由负责人按
   仓库实际权限处理，不在这里写入任何个人令牌或绕过方式。

实现细节以两个工作流及 `scripts/build_release.py --help` 为准；本文不提供
虚构的下载链接或安装器。上面的 2026-12-16 证据只证明本机构建与审计成功，
不代表已经提交、打 tag、上传或发布。
