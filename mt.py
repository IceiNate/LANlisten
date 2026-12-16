"""Cloud translation client (Anthropic Messages API compatible).

Enabled only when ``mt_backend`` is set to ``cloud`` (or when the local
backend fails and ``mt_fallback_cloud`` is on). The endpoint and model list
are read from the config file, so anyone can point it at their own
OpenAI/Anthropic-compatible provider.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field

import httpx

import terms as glossary_file

# Placeholder endpoint/model list: override in settings.json ->
#   "cloud_base": "https://your-provider/v1/messages"
#   "cloud_models": ["your-model-name"]
#   "cloud_token_env": "YOUR_API_KEY_ENV"
DEFAULT_BASE = ""
DEFAULT_MODELS = []

LANG_NAME = {"ja": "日语", "en": "英语", "ko": "韩语", "zh": "中文", "yue": "粤语"}

SYSTEM = (
    "你是资深影视字幕翻译。把用户给出的台词翻译成简体中文。"
    "硬性要求：只输出译文本身；不加引号、不加书名号、不解释、不注音、不写原文；"
    "保持口语与人物语气，台词宁短勿长；【指定译名】是强制约束：台词里出现表中原名时，"
    "对应译文必须原样写出指定译文，不得改用别的译法、简称或省略；"
    "表外的人名、地名、专有名词沿用【上文参考】里的写法；"
    "如果台词是歌词，就译成通顺的中文歌词。"
)


def system_prompt(targets: list[str] | None = None) -> str:
    """System prompt for one or several target languages.

    With two targets the model must answer with one labelled line per language, because
    a single free-form answer cannot be split back into per-language subtitles.
    """
    tgt = list(targets or [])
    if len(tgt) <= 1:
        one = tgt[0] if tgt else ""
        if one in ("", "zh"):
            return SYSTEM
        name = LANG_NAME.get(one, one)
        return SYSTEM.replace("翻译成简体中文", f"翻译成{name}") \
                     .replace("通顺的中文歌词", f"通顺的{name}歌词")
    names = "、".join(LANG_NAME.get(t, t) for t in tgt)
    order = "、".join(tgt)
    return (
        f"你是资深影视字幕翻译。把用户给出的台词分别翻译成{names}。"
        f"硬性要求：严格按【目标语言】给出的顺序（{order}），每种语言只输出一行，"
        "行首写语言代码、英文冒号和一个空格，行尾不加标点之外的任何内容；"
        "不加引号、不加书名号、不解释、不注音、不写原文；"
        "保持口语与人物语气，台词宁短勿长；【指定译名】是强制约束：台词里出现表中原名时，"
        "对应译文必须原样写出指定译文，不得改用别的译法、简称或省略；"
        "表外的人名、地名、专有名词沿用【上文参考】里的写法。"
    )


@dataclass
class Ctx:
    pairs: list[tuple[str, str]] = field(default_factory=list)  # (source, translation)

    def push(self, src: str, dst: str):
        self.pairs.append((src, dst))
        if len(self.pairs) > 4:
            self.pairs.pop(0)


_JUNK = [
    "ご視聴ありがとうございました",
    "ご視聴ありがとうございます",
    "チャンネル登録",
    "字幕は自動生成",
    "당신의 시청에 감사합니다",
    "Thanks for watching",
    "Thank you for watching",
    "请不吝点赞",
    "订阅频道",
    "打赏支持",
]


def clean_out(s: str) -> str:
    s = (s or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = s.replace("```", "").strip()
    s = re.sub(r"^(译文|翻译|简体中文|中文)\s*[:：]\s*", "", s)
    s = s.strip().strip('"').strip("“”").strip("「」").strip()
    # Drop the occasional explanatory line added by the model
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if len(lines) > 1:
        s = " ".join(lines)
    return s.strip()


def is_junk(src: str) -> bool:
    low = (src or "").strip()
    if not low:
        return True
    for j in _JUNK:
        if j in low:
            return True
    # Punctuation-only / single-character text
    core = re.sub(r"[\s\W_]+", "", low)
    if len(core) <= 1:
        return True
    return False


def clean_out_multi(s: str) -> str:
    """Like clean_out() but keeps line breaks: one line per target language."""
    s = (s or "").strip()
    s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
    s = s.replace("```", "").strip()
    return s


_LABEL_RE = re.compile(
    r"^\s*(?:[-*\u2022]\s*)?([A-Za-z]{2,3}|[\u4e00-\u9fff]{1,4})\s*[:\uff1a]\s*(.+)$")


def _norm_key(s: str) -> str:
    low = (s or "").strip().lower()
    for code, name in LANG_NAME.items():
        if low == code or low == name:
            return code
    return low


def parse_multi(out: str, targets: list[str]) -> str:
    """Split a labelled multi-language reply into one paragraph per target, in order."""
    if len(targets) <= 1:
        return out
    lines = [ln.strip() for ln in (out or "").splitlines() if ln.strip()]
    got: dict[str, str] = {}
    for ln in lines:
        m = _LABEL_RE.match(ln)
        if not m:
            continue
        key = _norm_key(m.group(1))
        val = m.group(2).strip().strip('"').strip("\u201c\u201d").strip("\u300c\u300d").strip()
        if key and val and key not in got:
            got[key] = val
    picked = [got.get(_norm_key(t)) for t in targets]
    if all(picked):
        return "\n".join(picked)  # type: ignore[arg-type]
    if any(picked):
        # Some languages were labelled and others were not: keep what we can trust
        return "\n".join(p for p in picked if p)
    # The model dropped the labels but kept one line per language: positional fallback
    if len(lines) == len(targets):
        return "\n".join(lines)
    # Cannot split it honestly -- show the single best translation instead of garbage
    return clean_out(out)


class Translator:
    def __init__(
        self,
        token: str,
        models: list[str] | None = None,
        session_id: str | None = None,
        timeout: float = 20.0,
        max_tokens: int = 320,
        base: str = "",
        send_context: bool = True,
        glossary: glossary_file.Glossary | None = None,
    ):
        self.token = token
        self.models = list(models or DEFAULT_MODELS)
        self.session_id = session_id or "LANlisten-" + str(int(time.time()))
        self.timeout = timeout
        self.max_tokens = max_tokens
        self.base = (base or DEFAULT_BASE).rstrip("/")
        # 是否把前面几句的原文+译文作为参考发给云端（config: mt_send_context）
        self.send_context = bool(send_context)
        # 用户维护的术语表；只把本句实际出现的词条放进请求
        self.glossary = glossary
        self._client: httpx.AsyncClient | None = None
        self.dead: set[str] = set()
        self.stats = {"ok": 0, "fail": 0, "ms": 0.0}

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_keepalive_connections=6, max_connections=12, keepalive_expiry=120),
            headers={
                "x-api-key": self.token,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
        )
        return self

    async def __aexit__(self, *a):
        if self._client:
            await self._client.aclose()

    def _payload(self, model: str, text: str, lang: str, ctx: Ctx | None,
                 targets: list[str] | None = None) -> dict:
        tgt = list(targets or [])
        term_block = self.glossary.render(text, tgt) if self.glossary else ""
        return {
            "model": model,
            "max_tokens": self.max_tokens * max(1, len(tgt)),
            "temperature": 0,
            "thinking": {"type": "disabled"},
            "system": system_prompt(tgt),
            "messages": [{"role": "user",
                          "content": build_user_content(text, lang, ctx, tgt,
                                                        self.send_context,
                                                        term_block)}],
        }

    def _pick_models(self) -> list[str]:
        ms = [m for m in self.models if m not in self.dead]
        return ms or self.models

    async def translate(self, text: str, lang: str = "en", ctx: Ctx | None = None,
                        targets: list[str] | None = None) -> str | None:
        text = (text or "").strip()
        if is_junk(text):
            return None
        tgt = list(targets or [])
        last_err = None
        for model in self._pick_models():
            t0 = time.monotonic()
            try:
                r = await self._client.post(
                    self.base, json=self._payload(model, text, lang, ctx, tgt))
                dt = (time.monotonic() - t0) * 1000
                if r.status_code != 200:
                    body = r.text[:220]
                    last_err = f"{model} HTTP {r.status_code} {body}"
                    if r.status_code in (400, 401, 402, 403, 404):
                        self.dead.add(model)
                    continue
                j = r.json()
                raw = "".join(b.get("text", "") for b in j.get("content", [])
                              if b.get("type") == "text")
                out = (parse_multi(clean_out_multi(raw), tgt) if len(tgt) > 1
                       else clean_out(raw))
                if not out:
                    last_err = f"{model} 空输出"
                    continue
                self.stats["ok"] += 1
                self.stats["ms"] += dt
                return out
            except Exception as e:  # noqa: BLE001
                last_err = f"{model} {type(e).__name__}: {e}"
                continue
        self.stats["fail"] += 1
        print(f"[mt] 失败: {last_err}", flush=True)
        return None

    @property
    def avg_ms(self) -> float:
        return self.stats["ms"] / max(1, self.stats["ok"])


def build_user_content(text: str, lang: str, ctx: Ctx | None,
                       targets: list[str] | None = None,
                       send_context: bool = True, term_block: str = "") -> str:
    """User message format shared by the cloud and local backends.

    ``send_context=False`` drops the previous sentences entirely: they are what leaves
    the machine (or reaches the local model) besides the line being translated, so
    users who do not want earlier dialogue sent can turn them off in settings.
    """
    parts = [f"【源语言】{LANG_NAME.get(lang, lang)}"]
    tgt = list(targets or [])
    if len(tgt) > 1:
        parts.append(f"【目标语言】共 {len(tgt)} 种，按此顺序各输出一行："
                     + "、".join(tgt))
        sample = "\n".join(f"{t}: ..." for t in tgt)
        parts.append("【输出格式】每行 `语言代码: 译文`，不要输出其它任何内容\n" + sample)
    elif len(tgt) == 1 and tgt[0] != "zh":
        parts.append(f"【目标语言】{LANG_NAME.get(tgt[0], tgt[0])}")
    if term_block:
        # 这是用户指定的译名，不是字幕正文；即使 mt_send_context=false 也应遵守
        parts.append("【指定译名（强制：原句含左侧原名时，译文必须原样写出右侧指定译文；"
                     "每行：目标语言 | 原文 => 指定译文）】\n"
                     + term_block)
    if send_context and ctx and ctx.pairs:
        ref = "\n".join(f"{s} => {d}" for s, d in ctx.pairs)
        parts.append("【上文参考（仅供语气与译名连贯，不要翻译这些行）】\n" + ref)
    parts.append("【待译台词】\n" + (text or "").strip())
    return "\n\n".join(parts)


# ---------------------------------------------------------------- local backend


OLLAMA_BASE = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen3.5:9b"
OLLAMA_KEEP_ALIVE = "24h"


def find_ollama_exe() -> str | None:
    """Locate ollama.exe; returns None if it cannot be found."""
    import shutil
    import sys

    env = os.environ.get("OLLAMA_EXE")
    if env and os.path.isfile(env):
        return env
    w = shutil.which("ollama")
    if w:
        return w
    cands = [
        os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs", "Ollama", "ollama.exe"),
        os.path.join(os.environ.get("PROGRAMFILES", ""), "Ollama", "ollama.exe"),
        os.path.join(os.environ.get("PROGRAMFILES(X86)", ""), "Ollama", "ollama.exe"),
        os.path.join(os.environ.get("USERPROFILE", ""), "AppData", "Local", "Programs", "Ollama", "ollama.exe"),
    ]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    if sys.platform.startswith("win"):
        return None
    return shutil.which("ollama")


def ollama_alive(base: str = OLLAMA_BASE, timeout: float = 1.5) -> bool:
    try:
        r = httpx.get(base.rstrip("/") + "/api/tags", timeout=timeout)
        return r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


def ensure_ollama(base: str = OLLAMA_BASE, wait: float = 30.0, autostart: bool = True) -> bool:
    """Start ollama if it is not running; waits at most ``wait`` seconds."""
    if ollama_alive(base):
        return True
    if not autostart:
        return False
    exe = find_ollama_exe()
    if not exe:
        print("[mt] 找不到 ollama.exe，无法自动唤醒", flush=True)
        return False
    print(f"[mt] ollama 未运行，拉起 {exe} serve", flush=True)
    try:
        import subprocess

        flags = 0
        if os.name == "nt":
            flags = 0x00000008 | 0x08000000  # DETACHED_PROCESS | CREATE_NO_WINDOW
        subprocess.Popen(
            [exe, "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            creationflags=flags,
            close_fds=True,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[mt] 拉起 ollama 失败: {e}", flush=True)
        return False
    t0 = time.monotonic()
    while time.monotonic() - t0 < wait:
        if ollama_alive(base):
            print(f"[mt] ollama 就绪 {time.monotonic() - t0:.1f}s", flush=True)
            return True
        time.sleep(0.5)
    print(f"[mt] ollama {wait:.0f}s 内没起来", flush=True)
    return False


class LocalTranslator:
    """Local ollama translation. Same interface as Translator."""

    def __init__(
        self,
        model: str = OLLAMA_MODEL,
        base: str = OLLAMA_BASE,
        keep_alive: str = OLLAMA_KEEP_ALIVE,
        timeout: float = 120.0,
        max_tokens: int = 160,
        num_ctx: int = 0,
        autostart: bool = True,
        send_context: bool = True,
        glossary: glossary_file.Glossary | None = None,
    ):
        self.model = model
        self.base = base.rstrip("/")
        self.keep_alive = keep_alive
        self.timeout = timeout
        self.max_tokens = max_tokens
        # 0 = 不发送 num_ctx，沿用 Ollama 常驻实例的默认值（见 config.ollama_num_ctx）
        try:
            self.num_ctx = max(0, int(num_ctx or 0))
        except (TypeError, ValueError):
            self.num_ctx = 0
        # 是否把前面几句的原文+译文放进 prompt（config: mt_send_context）
        self.send_context = bool(send_context)
        self.glossary = glossary
        # 只在第一次真正发请求时说明上下文设置，方便日后排查「模型重载」
        self._ctx_logged = False
        self._warned_reload = False
        self.autostart = autostart
        # True once this run actually had the model answering; only then is it worth asking
        # Ollama to unload it on exit (otherwise we would evict another app's model).
        self.used = False
        self._client: httpx.AsyncClient | None = None
        self.stats = {"ok": 0, "fail": 0, "ms": 0.0}
        self.last_err = ""
        self._need_think_retry = False

    async def __aenter__(self):
        self._client = httpx.AsyncClient(
            timeout=self.timeout,
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8, keepalive_expiry=120),
        )
        return self

    async def __aexit__(self, *a):
        if self._client:
            await self._client.aclose()

    # -------- ollama options --------
    def _ctx_options(self) -> dict:
        """``num_ctx`` 选项：0 表示不覆盖，交给 Ollama 的常驻实例自己决定。

        发送一个与常驻实例不同的 num_ctx，Ollama 会把模型卸载再按新长度重载，
        实测 37~85 秒，而这一句只值 1~2 秒。预热与正式请求必须共用这里，
        否则预热用一个值、请求用另一个值，照样每句重载。
        """
        return {"num_ctx": self.num_ctx} if self.num_ctx else {}

    def _log_ctx_once(self) -> None:
        """第一次真正发请求时说明上下文设置与模型名（排查重载的唯一线索）。"""
        if self._ctx_logged:
            return
        self._ctx_logged = True
        shown = self.num_ctx if self.num_ctx else "默认"
        print(f"[mt] ollama 上下文 num_ctx={shown}，模型 {self.model}", flush=True)

    # -------- warm-up --------
    async def warm(self) -> tuple[bool, str]:
        """Warm the model and system prompt into VRAM; returns (ok, detail)."""
        t0 = time.monotonic()
        if not ollama_alive(self.base):
            ok = await asyncio.to_thread(ensure_ollama, self.base, 30.0, self.autostart)
            if not ok:
                return False, "ollama 不可用"
        self._log_ctx_once()
        try:
            r = await self._client.post(
                self.base + "/api/generate",
                json={
                    "model": self.model,
                    "prompt": "",
                    "system": SYSTEM,
                    "stream": False,
                    "keep_alive": self.keep_alive,
                    "options": {"num_predict": 1, "temperature": 0, **self._ctx_options()},
                },
            )
        except Exception as e:  # noqa: BLE001
            return False, f"{type(e).__name__}: {e}"
        if r.status_code != 200:
            body = r.text[:200]
            # Gives a readable message when the model is not installed
            return False, f"HTTP {r.status_code} {body}"
        dt = (time.monotonic() - t0) * 1000
        self.used = True
        return True, f"{dt:.0f}ms"

    async def unload(self) -> bool:
        """Ask Ollama to drop the model from VRAM now.

        ``keep_alive: 0`` unloads the model at the end of this request; the ollama
        service keeps running, so the next launch still starts quickly.
        Returns True when the service answered.
        """
        if self._client is None or not self.used:
            return False
        try:
            r = await self._client.post(
                self.base + "/api/generate",
                json={"model": self.model, "prompt": "", "stream": False, "keep_alive": 0},
            )
        except Exception as e:  # noqa: BLE001
            self.last_err = f"{type(e).__name__}: {e}"
            return False
        return r.status_code == 200

    # -------- translate --------
    def _body(self, text: str, lang: str, ctx: Ctx | None, think: bool | None,
              targets: list[str] | None = None) -> dict:
        tgt = list(targets or [])
        term_block = self.glossary.render(text, tgt) if self.glossary else ""
        b = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt(tgt)},
                {"role": "user", "content": build_user_content(text, lang, ctx, tgt,
                                                               self.send_context,
                                                               term_block)},
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": 0,
                "num_predict": self.max_tokens * max(1, len(tgt)),
                "repeat_penalty": 1.05,
                **self._ctx_options(),
            },
        }
        if think is not None:
            b["think"] = think
        return b

    async def translate(self, text: str, lang: str = "en", ctx: Ctx | None = None,
                        targets: list[str] | None = None) -> str | None:
        text = (text or "").strip()
        if is_junk(text):
            return None
        tgt = list(targets or [])
        url = self.base + "/api/chat"
        self._log_ctx_once()
        # Always disable thinking first: with it on, all 200 tokens go to thinking,
        # which yields empty content and runs 10x slower. Drop the field for old ollama.
        for attempt, think in enumerate((False, None)):
            t0 = time.monotonic()
            try:
                r = await self._client.post(
                    url, json=self._body(text, lang, ctx, think, tgt))
                dt = (time.monotonic() - t0) * 1000
                if r.status_code == 400 and "think" in r.text.lower() and attempt == 0:
                    # Old ollama does not know the think parameter; retry without it
                    continue
                if r.status_code != 200:
                    self.last_err = f"HTTP {r.status_code} {r.text[:200]}"
                    print(f"[mt] 本地 {self.last_err}", flush=True)
                    break
                j = r.json()
                if (j.get("load_duration") or 0) > 2e9 and not self._warned_reload:
                    self._warned_reload = True
                    print(f"[mt] 模型重载 {j['load_duration']/1e9:.1f}s —— "
                          f"num_ctx={self.num_ctx} 与 Ollama 常驻实例不一致，"
                          f"或模型刚被卸载", flush=True)
                out = ((j.get("message") or {}).get("content") or "").strip()
                if not out and (j.get("message") or {}).get("thinking"):
                    # Model spent the whole budget thinking: this request must not send think
                    if attempt == 0:
                        self.last_err = "只出思考不出译文"
                        continue
                out = (parse_multi(clean_out_multi(out), tgt) if len(tgt) > 1
                       else clean_out(out))
                if not out:
                    self.last_err = "空输出"
                    break
                self.stats["ok"] += 1
                self.stats["ms"] += dt
                self.used = True
                return out
            except Exception as e:  # noqa: BLE001
                # Service died mid-request -> try waking it once, then retry
                if attempt == 0:
                    ok = await asyncio.to_thread(ensure_ollama, self.base, 30.0, self.autostart)
                    if ok:
                        continue
                self.last_err = f"{type(e).__name__}: {e}"
                print(f"[mt] 本地 {self.last_err}", flush=True)
                break
        self.stats["fail"] += 1
        return None

    @property
    def avg_ms(self) -> float:
        return self.stats["ms"] / max(1, self.stats["ok"])


class FallbackTranslator:
    """Local first, falls back to the cloud on failure."""

    def __init__(self, primary, backup):
        self.primary = primary
        self.backup = backup
        self.stats = {"ok": 0, "fail": 0, "ms": 0.0, "fallback": 0}
        self.last_err = ""

    async def __aenter__(self):
        await self.primary.__aenter__()
        await self.backup.__aenter__()
        return self

    async def __aexit__(self, *a):
        for t in (self.primary, self.backup):
            try:
                await t.__aexit__(*a)
            except Exception:  # noqa: BLE001
                pass

    async def warm(self):
        if hasattr(self.primary, "warm"):
            return await self.primary.warm()
        return False, "n/a"

    async def translate(self, text: str, lang: str = "en", ctx: Ctx | None = None,
                        targets: list[str] | None = None) -> str | None:
        out = await self.primary.translate(text, lang, ctx, targets)
        if out:
            return out
        self.stats["fallback"] += 1
        print("[mt] 本地失败，退回云端", flush=True)
        out = await self.backup.translate(text, lang, ctx, targets)
        return out

    @property
    def avg_ms(self) -> float:
        return self.primary.avg_ms if hasattr(self.primary, "avg_ms") else 0.0


def make_translator(cfg: dict, token: str,
                    glossary: glossary_file.Glossary | None = None):
    """Build a translator from config; local mode may fall back to cloud."""
    backend = str(cfg.get("mt_backend") or "local").lower()
    models = cfg.get("cloud_models") or cfg.get("models") or None
    base = cfg.get("cloud_base") or DEFAULT_BASE
    # 上一两句作为参考是否随请求发出（隐私开关）；本地与云端各自持有同一份设置
    send_context = bool(cfg.get("mt_send_context", True))
    glossary = glossary or glossary_file.Glossary(glossary_file.terms_path(cfg))
    if backend == "cloud":
        if not (token and base):
            raise RuntimeError(
                "cloud backend needs cloud_base + a token "
                "(env var named by cloud_token_env)"
            )
        return Translator(token, models=models, base=base, send_context=send_context,
                          glossary=glossary)
    local = LocalTranslator(
        model=cfg.get("ollama_model") or OLLAMA_MODEL,
        base=cfg.get("ollama_base") or OLLAMA_BASE,
        keep_alive=cfg.get("ollama_keep_alive") or OLLAMA_KEEP_ALIVE,
        num_ctx=int(cfg.get("ollama_num_ctx") or 0),
        autostart=bool(cfg.get("ollama_autostart", True)),
        send_context=send_context,
        glossary=glossary,
    )
    if cfg.get("mt_fallback_cloud", True) and token and base:
        return FallbackTranslator(local, Translator(token, models=models, base=base,
                                                    send_context=send_context,
                                                    glossary=glossary))
    return local


def load_token(cfg: dict | None = None) -> str:
    """Read the cloud API token from an env var or a credentials file.

    Looks at ``cloud_token_env`` (default ``LANLISTEN_API_KEY``), then falls
    back to ``~/.lanlisten/credentials`` with a ``token: xxx`` line.
    Returns an empty string when nothing is configured - the local backend
    works without any token at all.
    """
    import pathlib

    cfg = cfg or {}
    env_name = str(cfg.get("cloud_token_env") or "LANLISTEN_API_KEY")
    val = os.environ.get(env_name)
    if val:
        return val
    p = pathlib.Path(os.path.expanduser("~")) / ".lanlisten" / "credentials"
    if p.exists():
        txt = p.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"^\s*(?:token|api[_-]?key)\s*[:=]\s*(\S+)", txt, re.M)
        if m:
            return m.group(1)
    return ""


async def _selftest():
    tok = load_token()
    os_ctx = Ctx()
    async with Translator(tok) as tr:
        cases = [
            ("ja", "そんなはずないだろ、俺はちゃんと見てたんだ。"),
            ("ja", "お前、何者だ？"),
            ("en", "I never expected things to turn out this way."),
            ("ko", "지금 당장 여기서 나가야 해요."),
            ("en", "Look, we don't have much time left."),
        ]
        for lang, t in cases:
            t0 = time.monotonic()
            out = await tr.translate(t, lang, os_ctx)
            dt = (time.monotonic() - t0) * 1000
            print(f"[{lang}] {t}\n   -> {out}   ({dt:.0f}ms)", flush=True)
            if out:
                os_ctx.push(t, out)
        print(f"\n平均 {tr.avg_ms:.0f}ms, ok={tr.stats['ok']} fail={tr.stats['fail']}", flush=True)


if __name__ == "__main__":
    asyncio.run(_selftest())
