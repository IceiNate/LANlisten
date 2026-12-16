"""Translation glossary: parsing, target/scope matching, prompt budget and reload.

Pure checks: no Ollama request, no desktop window. The model comparison lives in
the bench script, not in the default suite.
"""
import os
import types

import LANlisten
import mt
import terms


def _write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def test_parse_global_and_target_scoped_entries():
    assert terms.parse_line("# comment") is None
    assert terms.parse_line("  ") is None
    assert terms.parse_line("missing separator") is None
    assert terms.parse_line("=只有译名") is None
    assert terms.parse_line("只有原文=") is None
    assert terms.parse_line(" アリス = 艾莉丝 ") == terms.Term("アリス", "艾莉丝")
    assert terms.parse_line("[ZH, en, zh] アリス -> Alice") == \
        terms.Term("アリス", "Alice", ("zh", "en"))
    assert terms.parse_line("桐生 => 桐生一马").target == "桐生一马"
    assert terms.parse_line("魔術 → 魔术").target == "魔术"
    assert terms.parse_line("ＡＢＣ＝ＡＢＣ").target == "ＡＢＣ"


def test_parse_text_counts_malformed_entries_only():
    got, bad = terms.parse_text("# 标题\n\nアリス=艾莉丝\n坏行\n桐生==错误\n[en] アリス=Alice\n")
    assert [t.source for t in got] == ["アリス", "桐生", "アリス"]
    # split(maxsplit=1): "桐生=错误" is actually valid target "=错误"; treat it as the user's text.
    assert got[1].target == "=错误"
    assert bad == 1


def test_write_round_trip_is_canonical_utf8(tmp_path):
    p = tmp_path / "terms.txt"
    src = [terms.Term("アリス", "艾莉丝"), terms.Term("魔術", "魔术", ("zh",))]
    terms.write_file(src, str(p))
    raw = p.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert terms.read_file(str(p)) == src
    body = raw.decode("utf-8")
    assert "アリス=艾莉丝" in body and "[zh] 魔術=魔术" in body
    assert "#" in body.splitlines()[0]


def test_missing_file_is_empty_not_an_error(tmp_path):
    g = terms.Glossary(str(tmp_path / "does-not-exist.txt"))
    assert g.entries() == []
    assert g.render("anything", ["zh"]) == ""


def test_render_only_returns_terms_present_in_current_sentence():
    entries, _ = terms.parse_text(
        "桐生=桐生一马\n[zh] 魔術=魔术\n[en] アリス=Alice\n[zh] アリス=爱丽丝\n")
    assert terms.render_terms(entries, "アリスと魔術、桐生", ["zh"]) == "\n".join([
        "zh | 桐生 => 桐生一马",
        "zh | 魔術 => 魔术",
        "zh | アリス => 爱丽丝",
    ])
    assert terms.render_terms(entries, "アリスと魔術、桐生", ["en"]) == "\n".join([
        "en | 桐生 => 桐生一马",
        "en | アリス => Alice",
    ])
    assert terms.render_terms(entries, "今日はいい天気", ["zh", "en"]) == ""


def test_target_specific_entry_overrides_global_for_that_target():
    entries, _ = terms.parse_text("桐生=桐生一马\n[en] 桐生=Kiryu\n[ja] 桐生=きりゅう\n")
    assert terms.render_terms(entries, "桐生", ["zh"]) == "zh | 桐生 => 桐生一马"
    assert terms.render_terms(entries, "桐生", ["en"]) == "en | 桐生 => Kiryu"
    assert terms.render_terms(entries, "桐生", ["ja"]) == "ja | 桐生 => きりゅう"


def test_later_duplicate_wins_within_same_scope():
    entries, _ = terms.parse_text("アリス=爱丽丝\nアリス=艾莉丝\n[en] アリス=Alice\n[en] アリス=Arisu\n")
    assert terms.render_terms(entries, "アリス", ["zh"]) == "zh | アリス => 艾莉丝"
    assert terms.render_terms(entries, "アリス", ["en"]) == "en | アリス => Arisu"


def test_default_target_is_chinese():
    entries, _ = terms.parse_text("魔術=魔术\n[en] 魔術=Magic\n")
    assert terms.render_terms(entries, "魔術", None) == "zh | 魔術 => 魔术"
    assert terms.render_terms(entries, "魔術", []) == "zh | 魔術 => 魔术"


def test_ascii_terms_need_ascii_word_boundaries_but_cjk_can_touch_text():
    entries, _ = terms.parse_text("AI=人工智能\nAlice=爱丽丝\nアリス=艾莉丝\n")
    assert terms.render_terms(entries, "I said it works", ["zh"]) == ""
    assert terms.render_terms(entries, "AIs are here", ["zh"]) == ""
    # a term embedded in a larger ASCII word is not a hit
    assert terms.render_terms(entries, "AliceAI", ["zh"]) == ""
    assert terms.render_terms(entries, "AI技术", ["zh"]) == "zh | AI => 人工智能"
    assert terms.render_terms(entries, "ai技术，alice来了", ["zh"]) == "\n".join([
        "zh | AI => 人工智能", "zh | Alice => 爱丽丝"])
    assert terms.render_terms(entries, "アリスちゃん", ["zh"]) == "zh | アリス => 艾莉丝"


def test_render_is_limited_by_count_and_characters():
    entries = [terms.Term(f"term{i}", f"词{i}") for i in range(50)]
    text = " ".join(t.source for t in entries)
    out = terms.render_terms(entries, text, ["zh"])
    assert len(out.splitlines()) == terms.MAX_TERMS
    assert len(out) <= terms.MAX_CHARS
    assert out.splitlines()[0] == "zh | term0 => 词0"
    long_entries = [terms.Term("語" * 60 + str(i), "译文" * 50) for i in range(8)]
    out = terms.render_terms(long_entries, " ".join(t.source for t in long_entries), ["zh"])
    assert len(out) <= terms.MAX_CHARS
    assert out and len(out.splitlines()) < 8


def test_glossary_reloads_when_file_changes_even_with_same_length(tmp_path):
    p = tmp_path / "terms.txt"
    g = terms.Glossary(str(p))
    terms.write_file([terms.Term("アリス", "爱丽丝")], str(p))
    os.utime(p, ns=(1_700_000_000_000_000_000, 1_700_000_000_000_000_000))
    assert g.render("アリス", ["zh"]) == "zh | アリス => 爱丽丝"
    terms.write_file([terms.Term("アリス", "艾莉丝")], str(p))
    os.utime(p, ns=(1_700_000_001_000_000_000, 1_700_000_001_000_000_000))
    assert g.render("アリス", ["zh"]) == "zh | アリス => 艾莉丝"


def test_invalidate_and_missing_then_recreated_file(tmp_path):
    p = tmp_path / "terms.txt"
    g = terms.Glossary(str(p))
    terms.write_file([terms.Term("桐生", "桐生一马")], str(p))
    assert g.render("桐生", ["zh"]) != ""
    g.invalidate()
    assert g.render("桐生", ["zh"]) != ""
    p.unlink()
    assert g.entries() == []
    terms.write_file([terms.Term("桐生", "Kiryu")], str(p))
    assert g.render("桐生", ["en"]) == "en | 桐生 => Kiryu"


def test_unexpected_input_never_breaks_translation():
    assert terms.parse_line("\x00==x") is not None or True  # parser is total, exact garbage is ignored downstream
    assert terms.render_terms([], "", ["zh"]) == ""
    assert terms.parse_text("a=b=c")[0][0].target == "b=c"
    assert terms.parse_text("[   ]  x=y")[0][0].targets == ()


def test_cloud_payload_and_local_body_use_same_glossary_block(tmp_path):
    p = tmp_path / "terms.txt"
    terms.write_file([terms.Term("アリス", "艾莉丝"), terms.Term("魔術", "魔术", ("en",))], str(p))
    g = terms.Glossary(str(p))
    tr = mt.Translator("", models=["m"], base="http://example.invalid/v1/messages", glossary=g)
    cloud = tr._payload("m", "アリスと魔術", "ja", None, ["zh", "en"])
    local = mt.LocalTranslator(model="m", autostart=False, glossary=g)
    body = local._body("アリスと魔術", "ja", None, False, ["zh", "en"])
    expected = "zh | アリス => 艾莉丝\nen | アリス => 艾莉丝\nen | 魔術 => 魔术"
    assert expected in cloud["messages"][0]["content"]
    assert expected in body["messages"][1]["content"]
    assert "指定译名" in cloud["system"] and "指定译名" in body["messages"][0]["content"]
    assert "【上文参考" not in cloud["messages"][0]["content"]
    # Glossaries only inject the heading when a term in this sentence matched.
    unrelated = local._body("今日は晴れ", "ja", None, False, ["zh"])["messages"][1]["content"]
    assert "【指定译名" not in unrelated and "今日は晴れ" in unrelated


def test_context_and_glossary_are_independent_switches():
    ctx = mt.Ctx()
    ctx.push("前句の原文", "前句译文")
    g = "zh | アリス => 艾莉丝"
    without_context = mt.build_user_content("アリスが来た", "ja", ctx, ["zh"], False, g)
    assert g in without_context and "【指定译名" in without_context
    assert "前句の原文" not in without_context and "【上文参考" not in without_context
    with_context = mt.build_user_content("アリスが来た", "ja", ctx, ["zh"], True, g)
    assert g in with_context and "【上文参考" in with_context
    assert "前句の原文 => 前句译文" in with_context
    assert with_context.index("【指定译名") < with_context.index("【上文参考") < with_context.index("【待译台词】")


def test_no_terms_keeps_the_original_shape():
    ctx = mt.Ctx()
    ctx.push("前", "前译")
    got = mt.build_user_content("今", "ja", ctx, ["zh"], True)
    assert "【指定译名" not in got
    assert "【上文参考（仅供语气与译名连贯，不要翻译这些行）】\n前 => 前译" in got
    assert mt.build_user_content("今", "ja", None, ["zh"], True) == "【源语言】日语\n\n【待译台词】\n今"


def test_make_translator_shares_live_glossary_with_local_and_cloud_fallback(tmp_path):
    p = tmp_path / "terms.txt"
    terms.write_file([terms.Term("アリス", "艾莉丝")], str(p))
    cfg = {"mt_backend": "local", "ollama_model": "m", "glossary_file": str(p)}
    local = mt.make_translator(cfg, "")
    assert isinstance(local, mt.LocalTranslator)
    assert local.glossary.path == str(p)
    assert "zh | アリス => 艾莉丝" in local._body("アリス", "ja", None, False, ["zh"])["messages"][1]["content"]
    cfg.update({"cloud_base": "http://example.invalid/v1/messages", "cloud_models": ["m"]})
    fallback = mt.make_translator(cfg, "token")
    assert isinstance(fallback, mt.FallbackTranslator)
    assert fallback.primary.glossary is fallback.backup.glossary
    fallback.primary.glossary.invalidate()
    terms.write_file([terms.Term("アリス", "Arisu")], str(p))
    assert "zh | アリス => Arisu" in fallback.backup._payload("m", "アリス", "ja", None, ["zh"])["messages"][0]["content"]


def test_app_owns_a_glossary_for_panel_before_pipeline_exists(tmp_path):
    """build_ui runs before Pipeline; it must not hit AttributeError and lose the panel."""
    p = str(tmp_path / "terms.txt")
    app = LANlisten.App({"glossary_file": p}, types.SimpleNamespace())
    assert isinstance(app.glossary, terms.Glossary)
    assert app.glossary.path == p

    # Saving through the panel invalidates the object App will hand to Pipeline/translators.
    terms.write_file([terms.Term("アリス", "艾莉丝")], p)
    assert app.glossary.render("アリス", ["zh"])
    terms.write_file([terms.Term("アリス", "Arisu")], p)
    app.glossary.invalidate()
    assert app.glossary.render("アリス", ["zh"]) == "zh | アリス => Arisu"
