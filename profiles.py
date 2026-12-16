"""Deterministic hardware tiers and their pure config mapping for LANlisten.

Design goals:
* Keep the existing RTX 4090 / 16 GB class default: qwen3.5:9b and the
  highest-quality faster-whisper large-v3 on CUDA.
* Offer one coherent, smaller route for each constrained class instead of a
  combinatorial matrix of options.
* Return immutable data and never download, start a process or mutate cfg.

Model sizes/tags are documented in model_catalog.py.  ``apply_profile`` is a
pure dict -> dict mapping.  Switching models is a separate operation: the
caller must first make sure the selected Ollama model is installed and that an
ASR model directory exists.  In particular, do not apply gpu-high to a machine
whose VRAM could not be measured.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, TYPE_CHECKING

if TYPE_CHECKING:  # avoid any import cycle at runtime; only an annotation is used
    from hardware import HardwareInfo

MIB_PER_GIB = 1024
GPU_HIGH_MIN_MIB = 12 * MIB_PER_GIB   # 12288 MiB
GPU_MID_MIN_MIB = 6 * MIB_PER_GIB     # 6144 MiB
LOW_RAM_MIB = 8 * MIB_PER_GIB         # below this, keep CPU ASR on the small model
CPU_MIN_THREADS = 2
CPU_MAX_THREADS = 6

TIER_NAMES = ("gpu-high", "gpu-mid", "low-vram", "cpu")


@dataclass(frozen=True)
class ModelProfile:
    tier: str
    label: str
    reason: str
    ollama_model: str
    ollama_num_ctx: int          # 0 = leave Ollama's model default untouched
    asr_strategy: str            # e.g. gpu-fp16 / gpu-int8 / cpu-int8
    asr_model: str               # catalog whisper short name: large-v3/medium/small
    asr_device: str               # "cuda" or "cpu"
    asr_compute_type: str         # CTranslate2 compute type
    asr_cpu_threads: int
    asr_max_engines: int
    asr_engine: str = "auto"      # keep the language-aware router
    estimated_model_ram_mb: int | None = None
    warnings: tuple[str, ...] = ()

    @property
    def ollama_tag(self) -> str:
        """Alias used by model_catalog / Ollama API."""
        return self.ollama_model

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _threads(hw: "HardwareInfo") -> int:
    cores = hw.physical_cores or hw.logical_cores or 4
    # Leave headroom for capture/UI.  On a hybrid i9-13900HK, isolated CPU
    # int8 benchmarks were faster with 6 threads (RTF 4.08-4.32) than 8
    # (4.75-5.02): eight pulls in E-cores and oversubscribes six P-cores.
    # CTranslate2 also gets diminishing returns past this point.
    return max(CPU_MIN_THREADS, min(CPU_MAX_THREADS, int(cores)))


def select_profile(hw: "HardwareInfo") -> ModelProfile:
    """Choose exactly one tier from a HardwareInfo snapshot.

    Boundaries use total VRAM, never transient free VRAM (an idle model being
    loaded must not change the user's tier).  An unknown VRAM reading is put on
    the CPU route, which is the only route that does not assume CUDA exists.
    """
    vram = hw.vram_mb
    total_ram = hw.ram_total_mb
    threads = _threads(hw)
    low_ram = total_ram is not None and total_ram < LOW_RAM_MIB
    warnings: list[str] = []

    if total_ram is None:
        warnings.append("Physical RAM unknown; close other heavy apps before loading models.")
    elif low_ram:
        warnings.append("Less than 8 GiB RAM: expect heavier CPU load and slower first responses.")

    if hw.has_nvidia_gpu and vram is not None and vram >= GPU_HIGH_MIN_MIB:
        return ModelProfile(
            tier="gpu-high", label="GPU 高配 · 质量优先",
            reason=f"NVIDIA {vram} MiB VRAM ≥ {GPU_HIGH_MIN_MIB} MiB",
            ollama_model="qwen3.5:9b",
            ollama_num_ctx=0,  # preserve the existing/default Ollama context behaviour
            asr_strategy="gpu-fp16",
            asr_model="large-v3", asr_device="cuda", asr_compute_type="float16",
            asr_cpu_threads=threads, asr_max_engines=2,
            estimated_model_ram_mb=6248 + 3630,
            warnings=tuple(warnings),
        )

    if hw.has_nvidia_gpu and vram is not None and vram >= GPU_MID_MIN_MIB:
        return ModelProfile(
            tier="gpu-mid", label="GPU 中配 · 量化均衡",
            reason=f"NVIDIA {vram} MiB VRAM is {GPU_MID_MIN_MIB}–{GPU_HIGH_MIN_MIB - 1} MiB",
            ollama_model="qwen3.5:4b-q4_K_M",
            ollama_num_ctx=8192,
            asr_strategy="gpu-int8",
            asr_model="medium", asr_device="cuda", asr_compute_type="int8_float16",
            asr_cpu_threads=threads, asr_max_engines=1,
            estimated_model_ram_mb=3170 + 1100,
            warnings=tuple(warnings),
        )

    if hw.has_nvidia_gpu and vram is not None and vram > 0:
        # There is a GPU, but too little VRAM for the mid tier plus a resident
        # ASR model.  Ollama's 2B Q4 still benefits from CUDA; ASR stays on CPU.
        warnings.append("Small VRAM GPU: keep ASR on CPU and never run a GPU Whisper alongside translation.")
        if low_ram:
            asr_model, asr_ram = "small", 500
        else:
            asr_model, asr_ram = "medium", 1600
        return ModelProfile(
            tier="low-vram", label="小显存 · 省显存路线",
            reason=f"NVIDIA {vram} MiB VRAM < {GPU_MID_MIN_MIB} MiB",
            ollama_model="qwen3.5:2b-q4_K_M",
            ollama_num_ctx=4096,
            asr_strategy="cpu-int8",
            asr_model=asr_model, asr_device="cpu", asr_compute_type="int8",
            asr_cpu_threads=threads, asr_max_engines=1,
            estimated_model_ram_mb=1856 + asr_ram,
            warnings=tuple(warnings),
        )

    if vram is None and hw.gpu_name:
        warnings.append("NVIDIA GPU reported but VRAM unknown: staying on the safe CPU route.")
    elif not hw.has_nvidia_gpu:
        warnings.append("No usable NVIDIA GPU detected: CPU translation and CPU int8 ASR selected.")
    return ModelProfile(
        tier="cpu", label="CPU · 轻量int8路线",
        reason="No NVIDIA GPU with measurable VRAM" if vram is None else f"{vram} MiB VRAM not usable",
        ollama_model="qwen3.5:0.8b",
        ollama_num_ctx=4096,
        asr_strategy="cpu-int8",
        asr_model="small", asr_device="cpu", asr_compute_type="int8",
        asr_cpu_threads=threads, asr_max_engines=1,
        estimated_model_ram_mb=1261 + 500,
        warnings=tuple(warnings),
    )


# Explicit profile mapping for callers that already know the tier (for example
# a user-forced CLI --profile cpu).  select_profile remains hardware-derived.
_PRESET_INPUTS: dict[str, dict[str, Any]] = {
    "gpu-high": {"gpu_name": "preset", "vram_mb": 16376, "ram_total_mb": 32768},
    "gpu-mid": {"gpu_name": "preset", "vram_mb": 8192, "ram_total_mb": 16384},
    "low-vram": {"gpu_name": "preset", "vram_mb": 4096, "ram_total_mb": 16384},
    "cpu": {"gpu_name": None, "vram_mb": None, "ram_total_mb": 16384},
}


def profile_for_tier(tier: str) -> ModelProfile:
    """Return the canonical profile for a tier name; ValueError if unknown."""
    from hardware import HardwareInfo

    try:
        raw = _PRESET_INPUTS[tier]
    except KeyError:
        raise ValueError(f"unknown profile tier {tier!r}; expected one of {', '.join(TIER_NAMES)}") from None
    # Fixed synthetic logical cores keep the preset deterministic across hosts.
    return select_profile(HardwareInfo(logical_cores=8, physical_cores=8, **raw))


def apply_profile(cfg: Mapping[str, Any], profile: ModelProfile, *,
                  whisper_dir: str | None = None) -> dict[str, Any]:
    """Pure mapping cfg + profile -> a new config dict.  No I/O, no mutation.

    Existing keys used by the app:
      ollama_model, ollama_num_ctx, device (the ASR CUDA/CPU switch),
      asr_engine ("auto"), asr_max_engines.

    The hardware route is persisted as these config keys:
      hardware_profile, asr_strategy, asr_model, asr_compute_type,
      asr_cpu_threads.  ``asr_model_dir`` is only written when the caller passes
    the resolved directory (for example after ModelWizard installed it).
    Without it, the caller must resolve/repoint its existing model directory so
    a stale large-v3 ``model_dir`` is not used with asr_model="small".

    config.DEFAULTS must list these keys: config.load only restores keys it
    knows about, so an unlisted value would silently disappear on next launch.
    """
    if not isinstance(profile, ModelProfile):
        raise TypeError("profile must be a ModelProfile")
    out = dict(cfg)
    out.update({
        "ollama_model": profile.ollama_model,
        "ollama_num_ctx": int(profile.ollama_num_ctx),
        "device": profile.asr_device,
        "asr_engine": profile.asr_engine,
        "asr_max_engines": int(profile.asr_max_engines),
        "hardware_profile": profile.tier,
        "asr_strategy": profile.asr_strategy,
        "asr_model": profile.asr_model,
        "asr_compute_type": profile.asr_compute_type,
        "asr_cpu_threads": int(profile.asr_cpu_threads),
    })
    if whisper_dir is not None:
        out["asr_model_dir"] = str(whisper_dir)
    return out
