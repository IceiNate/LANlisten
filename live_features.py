"""Runtime integration for streaming ASR, speaker labels and the subtitle library.

All three services are best-effort: a missing optional model or a library error
is logged once and never takes the recorder or ordinary offline ASR down.
"""
from __future__ import annotations

import threading

ON = {"on", "true", "1", "yes", "whisper", "auto", "sherpa"}


def stream_step_s(cfg: dict) -> float:
    """Draft decode cadence, with a slower default for larger Whisper models."""
    raw = cfg.get("streaming_step_ms", 0)
    try:
        explicit = float(raw)
    except (TypeError, ValueError):
        explicit = 0.0
    if explicit > 0:
        return max(0.25, min(5.0, explicit / 1000.0))
    name = str(cfg.get("asr_model") or "").strip().lower()
    if "large" in name:
        # Measured on a 16 GB RTX 4090 laptop: a 7.152 s utterance took 9.47 s
        # and RTF 1.32-1.44 at the 250 ms cadence.  At 750 ms it took 2.86 s
        # and RTF 0.40 while still displaying its first draft at 1.8 s.
        return 0.75
    if "medium" in name or "turbo" in name:
        return 0.5
    return 0.25


class LiveFeatures:
    def __init__(self, cfg: dict, log=print):
        self.cfg = cfg
        self.log = log
        self.mode = str(cfg.get("streaming_asr") or "off").strip().lower()
        self.enabled = False
        self.error = ""
        self._router = None
        self._feed = None
        self._decoder = None
        self._stream_lock = threading.RLock()
        self._pin: tuple[object, str, object] | None = None
        self._synced_lang = None
        self._speaker = None
        self._speaker_failed = False
        self._labels: dict[int, tuple[str, str]] = {}
        self._lock = threading.RLock()
        self._lib = None
        self._lib_failed = False
        self._sid = None
        self._seq = 0
        self._prev_end = 0.0

    # ---------------- streaming recogniser ----------------
    def _detach_stream(self) -> None:
        """Drop decoder references and release its router liveness pin.

        The decoder owns the raw Whisper model directly.  Merely clearing the
        router's dict would leave that model allocated in VRAM, so keep the
        owning router entry busy for exactly as long as the decoder exists.
        """
        with self._stream_lock:
            self._feed = None
            decoder, self._decoder = self._decoder, None
            del decoder
            pin, self._pin = self._pin, None
            if pin is not None:
                router, kind, entry = pin
                try:
                    with router._lock:
                        if router._engines.get(kind) is entry and entry.busy > 0:
                            entry.busy -= 1
                except Exception:  # noqa: BLE001
                    pass

    def reset_stream(self) -> None:
        """Forget decoder audio state, e.g. on pause, clear or language change."""
        with self._stream_lock:
            self._detach_stream()
            self.enabled = False
            self._synced_lang = None

    def warm(self, router) -> None:
        """Attach the streaming decoder to an already constructed AsrRouter."""
        with self._stream_lock:
            self._detach_stream()
            self.enabled = False
            self._router = router
            if self.mode not in ON or router is None:
                return
            lang = getattr(router, "lang", None)
            self._synced_lang = lang
            try:
                from stream_asr import GrowingSliceFeed, SherpaOnline, WhisperLocalAgreement

                if self.mode == "sherpa":
                    path = (self.cfg.get("sherpa_stream_model_dir") or "").strip()
                    if not path:
                        raise ValueError("streaming_asr=sherpa needs sherpa_stream_model_dir")
                    decoder = SherpaOnline.from_model_dir(path)
                else:
                    # Only attach when Whisper is already the resident engine chosen
                    # by the current route.  Other routes use their whole-slice
                    # recogniser through AsrRouter instead of forcing Whisper.
                    kind = router.pick()
                    entry = router._engines.get("whisper")
                    model = getattr(getattr(entry, "impl", None), "model", None)
                    if kind != "whisper" or entry is None or model is None:
                        self.log(
                            f"[live] 当前识别路由为 {kind}，未常驻 Whisper；"
                            "流式预览跳过，继续整句识别", flush=True)
                        return
                    device = str(getattr(getattr(model, "model", None), "device", "") or "").lower()
                    if device == "cpu":
                        # A CPU int8 small/large model reruns the growing buffer
                        # every 300 ms.  Measured RTF is ~4-5 on the reference
                        # i9, so live drafts fall behind speech and the final
                        # waits far longer than one authoritative whole-slice
                        # decode.  Keep the low-latency sentence fallback only.
                        self.log(
                            "[live] Whisper 运行在 CPU；流式重解码实测慢于实时，"
                            "停用逐字草稿，使用句末整句识别", flush=True)
                        return
                    step_s = stream_step_s(self.cfg)
                    decoder = WhisperLocalAgreement(
                        model, lang=lang, min_step_s=step_s,
                    )
                    # Protect the raw model from LRU eviction while the decoder
                    # (not the router) is using it.  Released on reset/close/error.
                    with router._lock:
                        entry.busy += 1
                    self._pin = (router, "whisper", entry)
                self._decoder = decoder
                self._feed = GrowingSliceFeed(decoder)
                self.enabled = True
                self.log(
                    f"[live] 流式识别已启用 ({getattr(decoder, 'name', self.mode)}, "
                    f"步长 {stream_step_s(self.cfg) * 1000:.0f}ms)",
                    flush=True,
                )
            except Exception as exc:  # noqa: BLE001
                self._detach_stream()
                self.error = f"{type(exc).__name__}: {exc}"
                self.enabled = False
                self._feed = None
                self.log(f"[live] 流式识别不可用，回退整句识别: {self.error}", flush=True)

    def feed(self, kind: str, audio) -> list | None:
        """Return streaming updates, or None when the caller should use offline ASR."""
        with self._stream_lock:
            router = self._router
            if router is None:
                return None
            # A route/language change can arrive through set_lang directly.  Sync
            # even while disabled so switching back can reattach the decoder.
            if getattr(router, "lang", None) != self._synced_lang:
                self.warm(router)
            if not self.enabled or self._feed is None:
                return None
            try:
                return self._feed.feed(kind, audio)
            except Exception as exc:  # noqa: BLE001
                self.error = f"{type(exc).__name__}: {exc}"
                self._detach_stream()
                self.enabled = False
                self.log(f"[live] 流式识别中断，本句起回退整句: {self.error}", flush=True)
                return None

    @property
    def detected_lang(self):
        try:
            return getattr(self._feed.decoder, "detected_lang", None) or self._router.lang
        except Exception:  # noqa: BLE001
            return getattr(self._router, "lang", None)

    # ---------------- speaker labels ----------------
    def label_for(self, seq: int, audio) -> None:
        """Best-effort label for a finalized utterance; never raises."""
        if not self.cfg.get("speaker_labels", False) or self._speaker_failed:
            return
        try:
            with self._lock:
                if self._speaker is None:
                    from speaker_id import SpeakerTracker, create_speaker_embedder
                    from pathlib import Path

                    models_dir = self.cfg.get("speaker_models_dir") or None
                    if not models_dir and not self.cfg.get("speaker_model_path"):
                        bundled = Path(__file__).resolve().parent / "models-speaker"
                        if bundled.is_dir():
                            models_dir = str(bundled)
                    emb = create_speaker_embedder(
                        self.cfg.get("speaker_model_path") or None,
                        models_dir=models_dir,
                    )
                    if not getattr(emb, "available", False):
                        self._speaker_failed = True
                        self.log(f"[live] 说话人模型不可用，暂不标注: {getattr(emb, 'unavailable_reason', 'missing model')}", flush=True)
                        return
                    self._speaker = SpeakerTracker(emb, enabled=True)
                lab = self._speaker.label(audio=audio, sample_rate=16000)
                if lab.speaker_id and lab.display:
                    self._labels[int(seq)] = (str(lab.speaker_id), str(lab.display))
        except Exception as exc:  # noqa: BLE001
            self._speaker_failed = True
            self.log(f"[live] 说话人标注已停用: {type(exc).__name__}: {exc}", flush=True)

    def speaker_for(self, seq: int | None) -> tuple[str, str]:
        if seq is None:
            return ("", "")
        return self._labels.get(int(seq), ("", ""))

    # ---------------- local subtitle library ----------------
    def _library(self):
        if self._lib is not None or self._lib_failed:
            return self._lib
        if not self.cfg.get("subtitle_library", False):
            return None
        try:
            from subtitle_library import SubtitleLibrary, default_library_path

            path = self.cfg.get("subtitle_library_path") or default_library_path()
            self._lib = SubtitleLibrary(path, enable_fts=True, auto_open=True)
            self.log(f"[library] 字幕库已启用: {self._lib.path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            self._lib_failed = True
            self.log(f"[library] 字幕库不可用: {type(exc).__name__}: {exc}", flush=True)
        return self._lib

    def record_final(self, seq: int, session_dir, lang: str, source: str, translation: str,
                     end_s: float, dur_s: float) -> None:
        """Persist a final when both subtitle_library and save_transcript allow it.

        This is independent of the individual transcript formats, but never
        writes when the save_transcript master privacy switch is off.
        """
        if (not self.cfg.get("subtitle_library", False)
                or not self.cfg.get("save_transcript", True) or session_dir is None):
            return
        try:
            lib = self._library()
            if lib is None:
                return
            with self._lock:
                if self._sid is None:
                    self._sid = lib.start_session(str(session_dir))
                end = max(self._prev_end + 0.2, float(end_s))
                start = max(self._prev_end, end - max(0.6, float(dur_s)))
                if end - start > 12.0:
                    start = end - 12.0
                self._prev_end = end
                sid, label = self._labels.get(int(seq), ("", ""))
                slots = self._translation_slots(translation)
                # The library rejects passing both a scalar and the collection.
                # Two lines go through ``translations`` so each target can own
                # its proper column; one unsplittable reply stays the primary.
                multi = len(slots) > 1
                primary = (
                    next(iter(slots.values())) if slots and not multi
                    else (translation or "")
                )
                lib.record_segment(
                    self._sid, int(seq), int(round(start * 1000)), int(round(end * 1000)),
                    lang or "", source or "",
                    "" if multi else primary,
                    speaker_id=sid or None, speaker_label=label or "",
                    target_code=(next(iter(slots), None) if slots and not multi else None),
                    translations=(slots if multi else None),
                )
        except Exception as exc:  # noqa: BLE001
            if not self._lib_failed:
                self._lib_failed = True
                self.log(f"[library] 字幕库写入失败，本次运行停用: {type(exc).__name__}: {exc}", flush=True)

    def _translation_slots(self, translation: str) -> dict[str, str]:
        """Map a (possibly two-line) display translation to independent slots.

        Never put two languages into slot 1: slot 2 is a separate DB column and
        is searchable/editable/exported independently.  If a model reply cannot
        be split honestly, retain it as the primary translation only.
        """
        raw = self.cfg.get("target_langs") or []
        if isinstance(raw, str):
            raw = raw.replace(",", " ").replace(";", " ").split()
        targets: list[str] = []
        for item in raw:
            code = str(item).strip().lower()
            if code and code not in targets:
                targets.append(code)
        targets = targets[:2] or ["zh"]
        out = str(translation or "").strip()
        if not out:
            return {}
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        if len(targets) > 1 and len(lines) == len(targets):
            return dict(zip(targets, lines))
        return {targets[0]: out}

    def close(self) -> None:
        try:
            self.reset_stream()
            if self._lib is not None:
                self._lib.close()
        except Exception:  # noqa: BLE001
            pass

    def library_for_ui(self):
        """Return a library even when recording into it is disabled.

        Existing libraries remain readable/editable when persistence is
        turned off; disabling only stops new rows from being captured.
        """
        try:
            from subtitle_library import SubtitleLibrary, default_library_path
            if self._lib is not None:
                return self._lib
            path = self.cfg.get("subtitle_library_path") or default_library_path()
            return SubtitleLibrary(path, enable_fts=True, auto_open=True)
        except Exception as exc:  # noqa: BLE001
            self.log(f"[library] 无法打开字幕库: {type(exc).__name__}: {exc}", flush=True)
            return None
