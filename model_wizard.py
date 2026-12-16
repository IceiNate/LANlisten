"""One-click local model setup for LANlisten.

This module is pure Python worker code: no GUI imports, no console I/O, no
sys.exit.  A GUI should run ``run_wizard`` in a worker thread and marshal
``Progress`` callbacks back to its own thread.  ``CancelToken`` is thread-safe
(backed by threading.Event) and cancellation is cooperative.

Only real catalog models are considered.  Existing Ollama tags reported by
``/api/tags`` are skipped; absent ASR files and absent Ollama tags are installed
into the caller-provided roots.  Streaming Sherpa recognizers are opt-in and
never pulled by default.  A failure or cancellation never becomes a success:
the returned WizardResult has ok=False/status failed|cancelled and a final
``phase="finished"`` Progress carries the same status.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import tarfile
import threading
import time
from typing import Any, Callable, Iterable, Mapping
import urllib.error
import urllib.request
import uuid

import download_models as dm
import model_catalog as catalog
from profiles import ModelProfile, profile_for_tier, select_profile

DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
MIB = 1024 * 1024

ProgressCallback = Callable[["Progress"], None]


class CancelToken:
    """Thread-safe cooperative cancel flag. Call cancel() from the GUI thread."""

    def __init__(self) -> None:
        self._event = threading.Event()

    def cancel(self) -> None:
        self._event.set()

    def is_set(self) -> bool:
        return self._event.is_set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()


@dataclass(frozen=True)
class Progress:
    component: str
    item: str
    phase: str
    completed: int = 0
    total: int = 0
    message: str = ""
    percent: float | None = None
    digest: str | None = None

    def __post_init__(self) -> None:
        if self.percent is None and self.total and self.total > 0:
            value = max(0.0, min(100.0, self.completed * 100.0 / self.total))
            object.__setattr__(self, "percent", round(value, 1))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class OllamaProbe:
    reachable: bool
    models: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class StepResult:
    component: str
    item: str
    status: str
    bytes_downloaded: int = 0
    size_bytes: int | None = None
    sha256: str | None = None
    message: str = ""
    digest_verified: bool | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WizardResult:
    ok: bool
    status: str                 # completed | planned | cancelled | failed
    profile: str
    actions: tuple[StepResult, ...] = ()
    error: str | None = None
    downloaded_bytes: int = 0
    warnings: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "status": self.status, "profile": self.profile,
            "actions": [a.to_dict() for a in self.actions],
            "error": self.error, "downloaded_bytes": self.downloaded_bytes,
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PlannedStep:
    component: str              # ollama | asr-whisper | asr-sherpa
    item: str
    status: str                 # present | missing | unknown
    action: str                 # skip | download
    size_bytes: int | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WizardPlan:
    profile: ModelProfile
    tier: str
    ollama_base: str
    ollama_reachable: bool
    ollama_error: str | None
    installed_ollama: tuple[str, ...]
    models_root: str
    sherpa_root: str
    steps: tuple[PlannedStep, ...]
    warnings: tuple[str, ...] = ()

    @property
    def needs_download(self) -> bool:
        return any(step.action == "download" for step in self.steps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": asdict(self.profile), "tier": self.tier,
            "ollama_base": self.ollama_base,
            "ollama_reachable": self.ollama_reachable,
            "ollama_error": self.ollama_error,
            "installed_ollama": list(self.installed_ollama),
            "models_root": self.models_root, "sherpa_root": self.sherpa_root,
            "needs_download": self.needs_download,
            "steps": [s.to_dict() for s in self.steps],
            "warnings": list(self.warnings),
        }


def _emit(callback: ProgressCallback | None, event: Progress) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception:  # noqa: BLE001 - a torn-down GUI listener must not wedge a worker
        pass


def _cancelled(token: CancelToken | None) -> bool:
    return bool(token is not None and token.is_set())


def normalize_ollama_name(name: Any) -> str:
    value = str(name or "").strip().lower()
    # Ollama appends :latest when the tag is implicit; explicit tags are kept.
    if value and ":" not in value.rsplit("/", 1)[-1]:
        value += ":latest"
    return value


def configured_ollama_base(ollama_base: str | None = None,
                           cfg: Mapping[str, Any] | None = None) -> str:
    """Honor the app's existing config.base before the localhost default."""
    if ollama_base is None and cfg is not None:
        ollama_base = cfg.get("ollama_base") if isinstance(cfg, Mapping) else None
    if ollama_base is None and cfg is None:
        try:
            import config as app_config  # lazy: tests never touch user settings
            loaded = app_config.load()
            if isinstance(loaded, Mapping):
                ollama_base = loaded.get("ollama_base")
        except Exception:  # noqa: BLE001 - optional app config in standalone use
            ollama_base = None
    return str(ollama_base or DEFAULT_OLLAMA_BASE).strip().rstrip("/") or DEFAULT_OLLAMA_BASE


def _close(resp: Any) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:  # noqa: BLE001
            pass


def query_ollama(base: str, *, timeout: float = 3.0,
                 opener: Callable[..., Any] | None = None) -> OllamaProbe:
    """GET /api/tags. Never raises: unreachable is a first-class result."""
    url = str(base).rstrip("/") + "/api/tags"
    req = urllib.request.Request(url, headers={"User-Agent": "LANlisten-setup"})
    resp = None
    try:
        resp = (opener or urllib.request.urlopen)(req, timeout=timeout)
        status = int(getattr(resp, "status", 200) or 200)
        if status != 200:
            return OllamaProbe(False, (), f"GET /api/tags returned HTTP {status}")
        raw = resp.read()
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", "replace")
        data = json.loads(raw)
        if not isinstance(data, dict) or not isinstance(data.get("models"), list):
            return OllamaProbe(False, (), "GET /api/tags returned an unexpected JSON shape")
        names: list[str] = []
        for model in data["models"]:
            if isinstance(model, dict):
                name = model.get("name") or model.get("model")
                normalized = normalize_ollama_name(name)
                if normalized and normalized not in names:
                    names.append(normalized)
        return OllamaProbe(True, tuple(names), None)
    except Exception as exc:  # noqa: BLE001 - connection refused, timeout, bad JSON
        return OllamaProbe(False, (), f"{type(exc).__name__}: {exc}")
    finally:
        if resp is not None:
            _close(resp)


def _to_nonneg_int(value: Any) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def pull_ollama(tag: str, base: str, *, token: CancelToken | None = None,
                on_progress: ProgressCallback | None = None,
                opener: Callable[..., Any] | None = None,
                timeout: float = 120.0) -> int:
    """POST /api/pull and consume its streaming NDJSON.

    Returns the sum of the furthest reported ``completed`` byte count per layer
    (Ollama may reuse cached layers, so this is reported layer progress rather
    than a packet counter).  Only an explicit ``{"status":"success"}`` line is
    accepted as success.  HTTP errors, NDJSON error objects, a truncated stream
    and cancellation all raise DownloadError/DownloadCancelled.
    """
    if _cancelled(token):
        raise dm.DownloadCancelled("cancelled before Ollama pull")
    url = str(base).rstrip("/") + "/api/pull"
    payload = json.dumps({"model": tag, "stream": True}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "User-Agent": "LANlisten-setup"})
    resp = None
    saw_success = False
    layer_done: dict[str, int] = {}
    layer_total: dict[str, int] = {}
    try:
        try:
            resp = (opener or urllib.request.urlopen)(req, timeout=timeout)
        except urllib.error.HTTPError as exc:
            raise dm.DownloadError(f"Ollama pull failed: HTTP {exc.code}") from exc
        except dm.DownloadError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise dm.DownloadError(f"Ollama pull failed: {exc}") from exc
        status_code = int(getattr(resp, "status", 200) or 200)
        if status_code != 200:
            raise dm.DownloadError(f"Ollama pull failed: HTTP {status_code}")
        last_key: Any = None
        for raw in resp:
            if _cancelled(token):
                raise dm.DownloadCancelled("cancelled during Ollama pull")
            if isinstance(raw, bytes):
                line = raw.decode("utf-8", "replace").strip()
            else:
                line = str(raw).strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise dm.DownloadError(f"Ollama pull returned invalid NDJSON: {line[:160]}") from exc
            if not isinstance(obj, dict):
                raise dm.DownloadError("Ollama pull returned an unexpected NDJSON item")
            if obj.get("error"):
                raise dm.DownloadError(f"Ollama pull failed: {obj['error']}")
            status = str(obj.get("status") or "")
            digest = obj.get("digest")
            completed = _to_nonneg_int(obj.get("completed"))
            total = _to_nonneg_int(obj.get("total"))
            key_digest = str(digest) if digest else None
            if key_digest:
                layer_done[key_digest] = max(layer_done.get(key_digest, 0), completed)
                layer_total[key_digest] = max(layer_total.get(key_digest, 0), total)
            pct_bucket = int(completed * 100 / total) if total else -1
            dedupe_key = (status, key_digest, pct_bucket, completed if not total else None)
            if dedupe_key != last_key:
                last_key = dedupe_key
                _emit(on_progress, Progress(
                    component="ollama", item=tag, phase="pull",
                    completed=completed, total=total, message=status, digest=key_digest,
                ))
            if status.strip().lower() == "success":
                saw_success = True
        if _cancelled(token):
            raise dm.DownloadCancelled("cancelled during Ollama pull")
        if not saw_success:
            raise dm.DownloadError("Ollama pull stream ended without success")
    except dm.DownloadError:
        raise
    except Exception as exc:  # noqa: BLE001 - socket reset, timeout, decode...
        raise dm.DownloadError(f"Ollama pull failed: {exc}") from exc
    finally:
        if resp is not None:
            _close(resp)
    return sum(layer_done.values())


def _resolve_profile(profile: ModelProfile | str | None, hw: Any = None) -> ModelProfile:
    if isinstance(profile, ModelProfile):
        return profile
    choice = str(profile or "auto").strip().lower()
    if choice == "auto":
        from hardware import detect
        return select_profile(hw if hw is not None else detect())
    return profile_for_tier(choice)


def _streaming_specs(streaming: Iterable[str] | str | bool | None) -> list[catalog.SherpaPackageSpec]:
    if streaming is None or streaming is False:
        return []
    if streaming is True:
        return list(catalog.SHERPA_STREAMING_MODELS.values())
    if isinstance(streaming, str):
        requested = [part.strip() for part in streaming.split(",") if part.strip()]
    else:
        requested = [str(part).strip() for part in streaming if str(part).strip()]
    specs: list[catalog.SherpaPackageSpec] = []
    for name in requested:
        if name.lower() == "all":
            candidates = list(catalog.SHERPA_STREAMING_MODELS.values())
        else:
            try:
                candidates = [catalog.SHERPA_STREAMING_MODELS[name]]
            except KeyError:
                raise ValueError(
                    f"unknown streaming model {name!r}; available: "
                    + ", ".join(catalog.SHERPA_STREAMING_MODELS)
                ) from None
        for spec in candidates:
            if spec not in specs:
                specs.append(spec)
    return specs


def _sherpa_present(root: Path, name: str) -> bool:
    target = root / name
    try:
        return target.is_dir() and any(target.iterdir())
    except OSError:
        return False


def build_plan(profile: ModelProfile | str = "auto", *,
               hw: Any = None,
               models_root: str | os.PathLike[str] | None = None,
               sherpa_root: str | os.PathLike[str] | None = None,
               ollama_base: str | None = None,
               cfg: Mapping[str, Any] | None = None,
               probe: OllamaProbe | None = None,
               installed_ollama: Iterable[str] | None = None,
               include_ollama: bool = True,
               include_whisper: bool = True,
               include_offline: bool = True,
               streaming: Iterable[str] | str | bool | None = None,
               opener: Callable[..., Any] | None = None,
               probe_timeout: float = 3.0) -> WizardPlan:
    """Compute a missing-only plan. No downloads, no Ollama pulls.

    ``installed_ollama`` and ``probe`` are injection seams for tests/callers
    that already queried the service.  Otherwise GET /api/tags is attempted;
    an unreachable service yields status "unknown" + action "download" (never
    a fabricated "installed").  A forced tier is honored; "auto" uses hw/detect.
    """
    selected = _resolve_profile(profile, hw)
    base = configured_ollama_base(ollama_base, cfg)
    mroot = Path(models_root) if models_root is not None else dm.target_dir("models")
    sroot = Path(sherpa_root) if sherpa_root is not None else dm.target_dir("models-asr")
    stream_specs = _streaming_specs(streaming)
    warnings = list(selected.warnings)

    if not include_ollama:
        actual_probe = OllamaProbe(False, (), "Ollama step disabled")
    elif probe is not None:
        actual_probe = probe
    elif installed_ollama is not None:
        names = tuple(normalize_ollama_name(x) for x in installed_ollama if normalize_ollama_name(x))
        actual_probe = OllamaProbe(True, names, None)
    else:
        actual_probe = query_ollama(base, timeout=probe_timeout, opener=opener)

    steps: list[PlannedStep] = []
    if include_ollama:
        tag = selected.ollama_model
        # Catalog lookup is a guard against typo/invented model names.
        spec = catalog.get_ollama_spec(tag)
        installed = actual_probe.reachable and normalize_ollama_name(tag) in {
            normalize_ollama_name(m) for m in actual_probe.models
        }
        if installed:
            steps.append(PlannedStep("ollama", tag, "present", "skip",
                                     detail="tag reported by /api/tags"))
        elif actual_probe.reachable:
            steps.append(PlannedStep("ollama", tag, "missing", "download",
                                     spec.download_size_mb * MIB,
                                     f"not reported by /api/tags; pull via /api/pull (~{spec.download_size_mb} MiB)"))
        else:
            steps.append(PlannedStep("ollama", tag, "unknown", "download",
                                     spec.download_size_mb * MIB,
                                     f"service unreachable, cannot confirm installed ({actual_probe.error})"))

    if include_whisper:
        wspec = catalog.get_whisper_spec(selected.asr_model)
        model_dir = mroot / wspec.install_relpath
        missing = wspec.missing_files(model_dir)
        if missing:
            steps.append(PlannedStep("asr-whisper", wspec.name, "missing", "download",
                                     wspec.size_bytes,
                                     f"{len(missing)}/{len(wspec.files)} file(s) missing at {model_dir}"))
        else:
            steps.append(PlannedStep("asr-whisper", wspec.name, "present", "skip",
                                     wspec.size_bytes, str(model_dir)))

    if include_offline:
        for name in dm.SHERPA_PACKAGES:
            filename = name + ".tar.bz2"
            present = _sherpa_present(sroot, name)
            size = catalog.SHERPA_STREAMING_MODELS.get(name)
            if present:
                steps.append(PlannedStep("asr-sherpa", name, "present", "skip",
                                         size.archive_bytes if size else None, str(sroot / name)))
            else:
                steps.append(PlannedStep("asr-sherpa", name, "missing", "download",
                                         size.archive_bytes if size else None,
                                         "offline router asset; archive size unknown until response"))

    for spec in stream_specs:
        if _sherpa_present(sroot, spec.name):
            steps.append(PlannedStep("asr-sherpa", spec.name, "present", "skip",
                                     spec.archive_bytes, "opt-in streaming model"))
        else:
            detail = "opt-in streaming model"
            if spec.sha256 is None:
                detail += "; upstream publishes no SHA256 (actual digest will be recorded only)"
                warnings.append(f"{spec.name}: no published SHA256; integrity is record-only")
            steps.append(PlannedStep("asr-sherpa", spec.name, "missing", "download",
                                     spec.archive_bytes, detail))

    return WizardPlan(
        profile=selected, tier=selected.tier, ollama_base=base,
        ollama_reachable=actual_probe.reachable, ollama_error=actual_probe.error,
        installed_ollama=actual_probe.models,
        models_root=str(mroot), sherpa_root=str(sroot),
        steps=tuple(steps), warnings=tuple(warnings),
    )


def _installed_whisper(spec: catalog.WhisperSpec, models_root: Path,
                       token: CancelToken | None, on_progress: ProgressCallback | None,
                       opener: Callable[..., Any] | None, timeout: float,
                       counter: list[int]) -> StepResult:
    root = models_root / spec.install_relpath
    missing = spec.missing_files(root)
    if not missing:
        return StepResult("asr-whisper", spec.name, "present", 0, spec.size_bytes,
                          message=str(root), digest_verified=True)
    for item in spec.files:
        if item.name not in missing:
            continue
        if _cancelled(token):
            raise dm.DownloadCancelled("cancelled during whisper download")
        dest = root / item.name

        def byte_progress(done: int, total: int, *, filename: str = item.name) -> None:
            _emit(on_progress, Progress(
                component="asr-whisper", item=spec.name, phase="download",
                completed=done, total=total or item.size_bytes, message=filename,
            ))

        result = dm.download_file(
            spec.file_url(item.name), dest, expected_sha256=item.sha256,
            key=f"whisper:{spec.repo}/{item.name}", on_progress=byte_progress,
            cancel=token, opener=opener, timeout=timeout,
        )
        counter[0] += result.bytes_written
    return StepResult("asr-whisper", spec.name, "downloaded", counter[0],
                      spec.size_bytes, message=f"{len(missing)} file(s) verified; {root}",
                      digest_verified=True)


def _installed_sherpa(name: str, filename: str, expected_sha256: str | None,
                      archive_bytes: int | None, sherpa_root: Path,
                      token: CancelToken | None, on_progress: ProgressCallback | None,
                      opener: Callable[..., Any] | None, timeout: float,
                      counter: list[int]) -> StepResult:
    root = sherpa_root
    target = root / name
    if _sherpa_present(root, name):
        return StepResult("asr-sherpa", name, "present", 0, archive_bytes,
                          message=str(target))
    downloads = root / ".downloads"
    tar_path = downloads / filename
    key = f"sherpa:{filename}"
    expected = expected_sha256 or dm.expected_digest(key)

    def byte_progress(done: int, total: int) -> None:
        _emit(on_progress, Progress(
            component="asr-sherpa", item=name, phase="download",
            completed=done, total=total or archive_bytes or 0, message=filename,
        ))

    result = dm.download_file(catalog.SHERPA_RELEASE_BASE + filename, tar_path,
                              key=key, on_progress=byte_progress, cancel=token,
                              opener=opener, timeout=timeout)
    counter[0] += result.bytes_written
    actual = result.sha256
    verified = expected is not None
    if expected is not None and actual.lower() != expected.lower():
        raise dm.IntegrityError(f"sha256 mismatch for {filename}")
    root.mkdir(parents=True, exist_ok=True)
    staging = root / f".staging-{name}-{uuid.uuid4().hex[:10]}"
    staging.mkdir(parents=True)
    installed = False
    try:
        try:
            with tarfile.open(tar_path, "r:bz2") as tf:
                dm._check_members(tf, staging)
                members = tf.getmembers()
                total_members = len(members)
                stride = max(1, total_members // 100)
                for index, member in enumerate(members):
                    if _cancelled(token):
                        raise dm.DownloadCancelled("cancelled during ASR extraction")
                    tf.extract(member, staging, filter="data")
                    if index == total_members - 1 or index % stride == 0:
                        _emit(on_progress, Progress(
                            component="asr-sherpa", item=name, phase="extract",
                            completed=index + 1, total=total_members, message="members",
                        ))
        except dm.DownloadError:
            raise
        except (tarfile.TarError, OSError, EOFError) as exc:
            raise dm.DownloadError(f"ASR archive extraction failed: {exc}") from exc
        if _cancelled(token):
            raise dm.DownloadCancelled("cancelled after ASR extraction")
        entries = list(staging.iterdir())
        if (staging / name).is_dir():
            candidate = staging / name
        elif len(entries) == 1 and entries[0].is_dir():
            candidate = entries[0]
        else:
            candidate = staging
        marker = candidate / ".lanlisten-complete.json"
        marker.write_text(json.dumps({"name": name, "sha256": actual,
                                      "digest_verified": verified}, indent=2), encoding="utf-8")
        if target.exists():
            try:
                target.rmdir()  # only an empty directory; nonempty was detected above
            except OSError:
                pass
        os.replace(candidate, target)
        installed = True
    finally:
        if not installed:
            tar_path.unlink(missing_ok=True)
        shutil.rmtree(staging, ignore_errors=True)
    tar_path.unlink(missing_ok=True)
    message = "extracted; archive SHA256 verified" if verified else (
        "extracted; upstream SHA256 unavailable, actual digest recorded only")
    return StepResult("asr-sherpa", name, "downloaded", counter[0], archive_bytes,
                      actual, message, verified)


def run_wizard(profile: ModelProfile | str = "auto", *, dry_run: bool = False,
               hw: Any = None,
               models_root: str | os.PathLike[str] | None = None,
               sherpa_root: str | os.PathLike[str] | None = None,
               ollama_base: str | None = None,
               cfg: Mapping[str, Any] | None = None,
               probe: OllamaProbe | None = None,
               installed_ollama: Iterable[str] | None = None,
               include_ollama: bool = True,
               include_whisper: bool = True,
               include_offline: bool = True,
               streaming: Iterable[str] | str | bool | None = None,
               opener: Callable[..., Any] | None = None,
               probe_timeout: float = 3.0, timeout: float = 60.0,
               token: CancelToken | None = None,
               on_progress: ProgressCallback | None = None) -> WizardResult:
    """Plan or execute missing-only setup for a hardware tier.

    Synchronous and GUI-agnostic: call from a worker thread.  Progress callbacks
    are invoked on that worker thread.  Never starts/stops Ollama; if the
    service is stopped its pull fails with status failed while other download
    components may still be installed.  No weight is downloaded when dry_run.
    """
    token = token or CancelToken()
    selected = _resolve_profile(profile, hw)
    plan = build_plan(selected, models_root=models_root, sherpa_root=sherpa_root,
                      ollama_base=ollama_base, cfg=cfg, probe=probe,
                      installed_ollama=installed_ollama, include_ollama=include_ollama,
                      include_whisper=include_whisper, include_offline=include_offline,
                      streaming=streaming, opener=opener, probe_timeout=probe_timeout)
    warnings = list(plan.warnings)
    total_expected = sum(s.size_bytes or 0 for s in plan.steps if s.action == "download")

    if dry_run:
        actions: list[StepResult] = []
        for step in plan.steps:
            actions.append(StepResult(step.component, step.item, step.status, 0,
                                      step.size_bytes, message=step.detail))
            _emit(on_progress, Progress(step.component, step.item, "plan", 0,
                                        step.size_bytes or 0, f"{step.status}: {step.detail}".strip()))
        result = WizardResult(True, "planned", selected.tier, tuple(actions), None, 0, tuple(warnings))
        _emit(on_progress, Progress("wizard", selected.tier, "finished", 0, total_expected or 0,
                                    "planned", 0.0 if total_expected else None))
        return result

    mroot = Path(plan.models_root)
    sroot = Path(plan.sherpa_root)
    actions = []
    errors: list[str] = []
    downloaded = 0
    cancelled = False
    for step in plan.steps:
        if _cancelled(token):
            cancelled = True
            break
        if step.action == "skip":
            actions.append(StepResult(step.component, step.item, "present", 0,
                                      step.size_bytes, message=step.detail))
            _emit(on_progress, Progress(step.component, step.item, "skip", 0,
                                        step.size_bytes or 0, step.detail))
            continue
        counter = [0]
        try:
            if step.component == "ollama":
                layer_seen: dict[str, int] = {}

                def relay_pull(event: Progress) -> None:
                    if event.digest:
                        layer_seen[event.digest] = max(
                            layer_seen.get(event.digest, 0), _to_nonneg_int(event.completed))
                        counter[0] = sum(layer_seen.values())
                    _emit(on_progress, event)

                got = pull_ollama(step.item, plan.ollama_base, token=token,
                                  on_progress=relay_pull, opener=opener, timeout=timeout)
                counter[0] = got
                after = query_ollama(plan.ollama_base, timeout=max(1.0, float(probe_timeout)),
                                     opener=opener)
                if not after.reachable:
                    raise dm.DownloadError(
                        f"pull finished but /api/tags is unavailable: {after.error}")
                if normalize_ollama_name(step.item) not in {
                        normalize_ollama_name(m) for m in after.models}:
                    raise dm.DownloadError(
                        f"pull stream reported success but /api/tags does not list {step.item}")
                action = StepResult("ollama", step.item, "downloaded", got,
                                    step.size_bytes, message="/api/tags confirms installed tag",
                                    digest_verified=True)
            elif step.component == "asr-whisper":
                wspec = catalog.get_whisper_spec(step.item)
                action = _installed_whisper(wspec, mroot, token, on_progress,
                                            opener, timeout, counter)
            elif step.component == "asr-sherpa":
                if step.item in catalog.SHERPA_STREAMING_MODELS:
                    sspec = catalog.SHERPA_STREAMING_MODELS[step.item]
                    filename, expected = sspec.filename, sspec.sha256
                    archive_bytes = sspec.archive_bytes
                else:
                    filename = step.item + ".tar.bz2"
                    expected = dm.expected_digest(f"sherpa:{filename}")
                    archive_bytes = step.size_bytes
                action = _installed_sherpa(step.item, filename, expected, archive_bytes,
                                           sroot, token, on_progress, opener, timeout, counter)
            else:
                raise dm.DownloadError(f"unknown plan component {step.component!r}")
            actions.append(action)
            downloaded += counter[0]
            if action.digest_verified is False:
                warnings.append(f"{step.item}: downloaded SHA256={action.sha256}; upstream published no digest")
            _emit(on_progress, Progress(step.component, step.item, "done",
                                        action.bytes_downloaded, step.size_bytes or 0,
                                        action.message))
        except dm.DownloadCancelled as exc:
            cancelled = True
            downloaded += counter[0]
            actions.append(StepResult(step.component, step.item, "cancelled", counter[0],
                                      step.size_bytes, message=str(exc)))
            _emit(on_progress, Progress(step.component, step.item, "cancelled",
                                        counter[0], step.size_bytes or 0, str(exc)))
            break
        except Exception as exc:  # noqa: BLE001 - typed + unexpected become failed outcome
            downloaded += counter[0]
            text = str(exc) or type(exc).__name__
            actions.append(StepResult(step.component, step.item, "error", counter[0],
                                      step.size_bytes, message=text))
            errors.append(f"{step.item}: {text}")
            _emit(on_progress, Progress(step.component, step.item, "error",
                                        counter[0], step.size_bytes or 0, text))

    if cancelled:
        ok, status, error = False, "cancelled", "cancelled by user"
    elif errors:
        ok, status, error = False, "failed", "; ".join(errors)
    else:
        ok, status, error = True, "completed", None
    result = WizardResult(ok, status, selected.tier, tuple(actions), error,
                          downloaded, tuple(warnings))
    _emit(on_progress, Progress("wizard", selected.tier, "finished", downloaded,
                                total_expected or downloaded,
                                status + (f": {error}" if error else "")))
    return result
