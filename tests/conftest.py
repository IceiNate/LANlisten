"""pytest 收集策略。

tests/ 里混着两类东西：

* 真正的 pytest 用例（`def test_*` + 断言），可以 `pytest tests` 一把跑；
* 一次性探针脚本（模块级就开设备、读模型、执行 sys.exit），收集它们会让
  `pytest tests` 直接中断（IO 错误 / SystemExit / 缺硬件）。

这里只放行确定的 pytest 用例，其余一律不收集。新增 pytest 用例时把文件名加进
_KEEP 即可；探针脚本保持原样，仍然可以 `python tests/xxx.py` 单独跑。
"""

from __future__ import annotations

import os

_HERE = os.path.dirname(os.path.abspath(__file__))

# 纯 pytest 用例：不碰音频设备、不建 socket 以外的外部依赖、模块级无副作用
_KEEP = {
    "test_hot.py",           # 热词词典 + 后置替换 + 假名模糊修复
    "test_norm.py",          # 数字规范化 + 日语句读
    "test_hotkey.py",        # 热键解析与注册表
    "test_draft.py",         # 草稿字幕节流/最新优先/前缀单调
    "test_partial_cadence.py",  # 草稿节奏（假时钟）
    "test_capture_mix.py",   # 麦克风 + 系统混音总线
    "test_obs_api.py",       # OBS 字幕源（本地回环端口）
    "test_multilang.py",     # 多语言并显解析与分行预算
    "test_exit_cleanup.py",  # 退出：补写未译句、卸载模型、释放引擎
    "test_download_models.py",  # 模型下载的 sha256 表与校验路径
    "test_display_mode.py",  # 显示模式（原文/译文/双语）与托盘回写
    "test_panel_sync.py",    # 设置面板重填控件时不得写回配置
    "test_terms.py",         # 指定译名：解析、句内命中/语言过滤、预算、热重载
    "test_stream_asr.py",    # 真增量解码器、LocalAgreement 暂缓点亮与终稿释放
    "test_live_integration.py",  # 流式/整句定稿接线、退出清空、多译文分槽
    "test_subtitle_library.py",  # 只存文字的字幕库、检索、合并、编辑与持久化
    "test_library_ui.py",    # 字幕库隐藏 Tk：脏数据保护、实时合并、跨场次操作
    "test_speaker_id.py",    # 可选说话人嵌入与重命名；缺模型用例显式跳过
    "test_hardware.py",      # 本机 GPU/CPU 分档、配置回写与可解释性
    "test_upgrade_integration.py",  # 旧配置升级与新增选项的兼容接线
    "test_bench_streaming.py",  # 真实音频基准入口的音频/指标/流式计时纯逻辑
}

collect_ignore = [
    name
    for name in sorted(os.listdir(_HERE))
    if name.endswith(".py") and name != "conftest.py" and name not in _KEEP
]
