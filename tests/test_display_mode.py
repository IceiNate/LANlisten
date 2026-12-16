"""显示模式（双语 / 仅原文 / 仅译文）与字幕框行数、高度的回归测试。

不开窗口：直接调用 SubtitleOverlay._compose() 合成图像并比较尺寸。
运行：
    uv run --no-project --with pillow --with numpy --with pystray --python 3.12 \
        python tests/test_display_mode.py
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from overlay import SubtitleOverlay, display_mode  # noqa: E402

ORIG = ("The tribal chieftain called for the boy and presented him with fifty pieces "
        "of gold, saying that the boy had shown remarkable courage in the hunt.")
TRANS = ("部落首领把男孩叫到跟前，赏了他五十枚金币，说这孩子打猎时表现得异常勇敢，"
         "理应在全体族人面前受到褒奖。")

OUT = Path(__file__).resolve().parent / "tmp_test_display"
OUT.mkdir(exist_ok=True)


def compose(orig: str, trans: str, **over) -> tuple[object, SubtitleOverlay]:
    """Compose one frame with the given text and config overrides."""
    cfg = {"anchor_x": 0.5, "anchor_y": 0.915, "font_scale": 1.0,
           "width_ratio": 0.80, "bg_opacity": 0.58, "subtitle_mode": "both",
           "show_original": True, "max_lines": 2, "max_height_ratio": 0.72,
           "history_count": 0}
    cfg.update(over)
    ov = SubtitleOverlay(cfg)
    ov.set_subtitle(orig, trans, provisional=False)
    return ov._compose(), ov


def main() -> int:
    # display_mode: 新键优先，旧 show_original 仍兼容
    assert display_mode({"subtitle_mode": "orig"}) == "orig"
    assert display_mode({"show_original": False}) == "trans"
    assert display_mode({}) == "both"

    both, ov = compose(ORIG, TRANS)
    orig, _ = compose(ORIG, TRANS, subtitle_mode="orig")
    trans, _ = compose(ORIG, TRANS, subtitle_mode="trans")
    for name, img in (("both", both), ("orig", orig), ("trans", trans)):
        img.save(OUT / f"mode_{name}.png")
    print(f"screen={ov.screen_w}x{ov.screen_h}  both={both.size}  "
          f"orig={orig.size}  trans={trans.size}")
    assert orig.height < both.height, "仅原文应比双语矮（少了译文行）"
    assert trans.height < both.height, "仅译文应比双语矮（少了原文行）"

    one, _ = compose(ORIG, TRANS, subtitle_mode="orig", max_lines=1)
    four, _ = compose(ORIG, TRANS, subtitle_mode="orig", max_lines=4)
    print(f"orig rows=1 -> {one.size}   rows=4 -> {four.size}")
    assert four.height > one.height, "行数调大后字幕框应变高"

    long_orig, long_trans = ORIG * 20, TRANS * 10
    tall, ov2 = compose(long_orig, long_trans, max_lines=12, max_height_ratio=0.90)
    short, _ = compose(long_orig, long_trans, max_lines=12, max_height_ratio=0.35)
    print(f"height 0.90 -> {tall.size}   0.35 -> {short.size}  screen_h={ov2.screen_h}")
    assert tall.height > short.height, "高度上限调小后可用行数应减少"
    assert short.height <= int(ov2.screen_h * 0.35), "字幕框高度应受 max_height_ratio 约束"
    assert tall.height <= int(ov2.screen_h * 0.90), "高度上限应对整框生效（双语不超双倍）"
    for name, img in (("tall", tall), ("short", short)):
        img.save(OUT / f"height_{name}.png")

    # 仅译文模式：只有原文时什么都不画（返回 2x2 透明图）
    empty, _ = compose(ORIG, "", subtitle_mode="trans")
    print(f"trans-mode with orig only -> {empty.size}")
    assert empty.width <= 2 and empty.height <= 2, "仅译文模式不应绘制原文"

    # 旧配置迁移 + 保存时回写 show_original
    import config as C

    if True:
        td = str(Path(__file__).resolve().parent / "tmp_test_display2")
        Path(td).mkdir(exist_ok=True)
        p = Path(td) / "settings.json"
        p.write_text(json.dumps({"show_original": False}), encoding="utf-8")
        old = C.config_path
        C.config_path = lambda: p  # type: ignore[assignment]
        try:
            migrated = C.load()
            assert migrated["subtitle_mode"] == "trans", migrated["subtitle_mode"]
            assert migrated["show_original"] is False
            C.save(dict(migrated, subtitle_mode="orig"))
            saved = json.loads(p.read_text(encoding="utf-8"))
            assert saved["subtitle_mode"] == "orig" and saved["show_original"] is True
        finally:
            C.config_path = old
        print("config migration/save: ok")

    # 托盘菜单：三选一 radio 组
    try:
        from tray import Tray
    except Exception as e:  # noqa: BLE001
        print(f"tray skip: {e}")
    else:
        calls: list[str] = []
        t = Tray(on_toggle=lambda p: None, on_clear=lambda: None,
                 on_quit=lambda: None, on_adjust=lambda: None,
                 on_orig=lambda: None, on_settings=lambda: None,
                 on_open_log=lambda: None, on_open_dir=lambda: None,
                 on_mode=calls.append)
        t._choose_mode("orig")
        assert calls == ["orig"] and t.mode == "orig" and t.show_orig is True
        t.set_mode("trans")
        assert t.show_orig is False
        print("tray mode menu: ok")

    print(f"PNG: {OUT}")
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
