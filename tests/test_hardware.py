"""Hardware detection and pure profile/config mapping (no real GPU required)."""
from __future__ import annotations

from dataclasses import asdict
import json
import subprocess

import pytest

import hardware
from hardware import HardwareInfo
import profiles
from profiles import apply_profile, profile_for_tier, select_profile


def _probe_set(gpu=None, *, ram=(32768, 20000), physical=8, logical=16, cpu="Test CPU"):
    return {
        "gpu": lambda: gpu,
        "cpu_name": lambda: cpu,
        "physical_cores": lambda: physical,
        "logical_cores": lambda: logical,
        "memory": lambda: ram,
        "disk_free_gb": lambda: 123.456,
    }


def test_detect_injected_is_json_serializable_and_chooses_injected_gpu():
    hw = hardware.detect(_probe_set({"name": "Test GPU", "vram_mb": 8192,
                                     "free_vram_mb": 1234, "driver": "1.2"}))
    assert hw.gpu_name == "Test GPU" and hw.vram_mb == 8192
    assert hw.free_vram_mb == 1234 and hw.gpu_driver == "1.2"
    assert hw.cpu_name == "Test CPU"
    assert (hw.physical_cores, hw.logical_cores) == (8, 16)
    assert (hw.ram_total_mb, hw.ram_available_mb) == (32768, 20000)
    assert hw.disk_free_gb == 123.46
    restored = json.loads(hw.to_json())
    assert restored["gpu_name"] == "Test GPU" and restored["warnings"] == []


def test_detect_without_gpu_is_cpu_route_not_an_exception():
    hw = hardware.detect(_probe_set(None, ram=(8192, 4096), physical=4, logical=4))
    assert hw.gpu_name is None and hw.vram_mb is None and not hw.has_nvidia_gpu
    assert select_profile(hw).tier == "cpu"


def test_broken_individual_probes_degrade_to_unknown_and_warn():
    def boom():
        raise RuntimeError("probe failed")

    hw = hardware.detect({"gpu": boom, "cpu_name": boom, "physical_cores": boom,
                          "logical_cores": boom, "memory": boom, "disk_free_gb": boom})
    assert hw.vram_mb is None and hw.ram_total_mb is None and hw.disk_free_gb is None
    assert hw.cpu_name is None and hw.logical_cores is None
    assert any("gpu probe failed" in w for w in hw.warnings)
    assert any("memory probe failed" in w for w in hw.warnings)
    assert select_profile(hw).tier == "cpu"


def _runner(stdout="", returncode=0, error=None):
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        if error is not None:
            raise error
        return subprocess.CompletedProcess(cmd, returncode, stdout=stdout, stderr="")
    return run, calls


def test_nvidia_smi_uses_timeout_and_picks_largest_gpu():
    run, calls = _runner("RTX 3060, 6144, 5000, 1.0\nRTX 4090 Laptop, 16376, 11182, 621.24\n")
    hw = hardware.detect(_probe_set(None), nvidia_smi_runner=run)
    assert hw.gpu_name == "RTX 4090 Laptop" and hw.vram_mb == 16376
    assert hw.free_vram_mb == 11182 and hw.gpu_driver == "621.24"
    cmd, kwargs = calls[0]
    assert cmd[0] == "nvidia-smi" and "--query-gpu=name,memory.total,memory.free,driver_version" in cmd
    assert kwargs["timeout"] == 4 and kwargs["capture_output"] is True
    assert kwargs["check"] is False


def test_nvidia_smi_timeout_falls_back_to_unknown_and_never_selects_gpu():
    run, _ = _runner(error=subprocess.TimeoutExpired(["nvidia-smi"], 4))
    hw = hardware.detect(_probe_set(None), nvidia_smi_runner=run)
    assert hw.vram_mb is None and hw.gpu_name is None
    assert any("timed out" in w for w in hw.warnings)
    assert select_profile(hw).tier == "cpu"


def test_nvidia_smi_missing_or_bad_exit_falls_back():
    def missing(cmd, **kwargs):
        raise FileNotFoundError("nvidia-smi")
    hw = hardware.detect(_probe_set(None), nvidia_smi_runner=missing)
    assert hw.vram_mb is None and not hw.has_nvidia_gpu
    run, _ = _runner("NVIDIA ...\n", returncode=9)
    hw2 = hardware.detect(_probe_set(None), nvidia_smi_runner=run)
    assert hw2.vram_mb is None and any("error" in w for w in hw2.warnings)


def test_nvidia_smi_malformed_and_numeric_na_rows_are_ignored():
    run, _ = _runner("weird output without enough fields\nGPU, N/A, N/A, 1\n")
    hw = hardware.detect(_probe_set(None), nvidia_smi_runner=run)
    assert hw.vram_mb is None and hw.gpu_name is None
    assert any("no usable GPU rows" in w for w in hw.warnings)


# ----------------------------------------------------------------- boundaries
@pytest.mark.parametrize("vram_mib,tier", [
    (16376, "gpu-high"), (12288, "gpu-high"),
    (12287, "gpu-mid"), (8192, "gpu-mid"), (6144, "gpu-mid"),
    (6143, "low-vram"), (4096, "low-vram"), (1024, "low-vram"),
])
def test_vram_boundaries_are_total_vram_based(vram_mib, tier):
    hw = HardwareInfo(gpu_name="NVIDIA Test", vram_mb=vram_mib, free_vram_mb=64,
                      ram_total_mb=16384, physical_cores=8, logical_cores=16)
    assert select_profile(hw).tier == tier


def test_free_vram_or_missing_vram_does_not_claim_high_tier():
    # Idle loaded models can lower free VRAM; total VRAM determines the tier.
    hw = HardwareInfo(gpu_name="NVIDIA Test", vram_mb=16384, free_vram_mb=10,
                      ram_total_mb=32768, physical_cores=12, logical_cores=16)
    assert select_profile(hw).tier == "gpu-high"
    unknown = HardwareInfo(gpu_name="NVIDIA Test", vram_mb=None, ram_total_mb=32768)
    profile = select_profile(unknown)
    assert profile.tier == "cpu" and profile.asr_device == "cpu"
    assert any("VRAM unknown" in w for w in profile.warnings)


def test_gpu_high_preserves_quality_defaults():
    hw = HardwareInfo(gpu_name="RTX 4090 Laptop GPU", vram_mb=16376, free_vram_mb=11182,
                      ram_total_mb=32768, physical_cores=14, logical_cores=20,
                      gpu_driver="621.24")
    p = select_profile(hw)
    assert p.tier == "gpu-high"
    assert p.ollama_model == "qwen3.5:9b" and p.ollama_num_ctx == 0
    assert (p.asr_model, p.asr_device, p.asr_compute_type) == ("large-v3", "cuda", "float16")
    assert p.asr_strategy == "gpu-fp16" and p.asr_max_engines == 2
    assert p.asr_cpu_threads == 6 and p.asr_engine == "auto"
    assert profiles.TIER_NAMES == ("gpu-high", "gpu-mid", "low-vram", "cpu")


def test_mid_and_low_vram_and_cpu_have_coherent_smaller_routes():
    mid = select_profile(HardwareInfo(gpu_name="GPU", vram_mb=8192, ram_total_mb=16384,
                                      physical_cores=8, logical_cores=16))
    assert (mid.tier, mid.ollama_model, mid.ollama_num_ctx) == ("gpu-mid", "qwen3.5:4b-q4_K_M", 8192)
    assert (mid.asr_model, mid.asr_device, mid.asr_compute_type, mid.asr_max_engines) == (
        "medium", "cuda", "int8_float16", 1)

    low = select_profile(HardwareInfo(gpu_name="GPU", vram_mb=4096, ram_total_mb=16384,
                                      physical_cores=8, logical_cores=16))
    assert (low.tier, low.ollama_model, low.ollama_num_ctx) == ("low-vram", "qwen3.5:2b-q4_K_M", 4096)
    assert (low.asr_model, low.asr_device, low.asr_compute_type, low.asr_max_engines) == (
        "medium", "cpu", "int8", 1)

    cpu = select_profile(HardwareInfo(gpu_name=None, vram_mb=None, ram_total_mb=16384,
                                      physical_cores=8, logical_cores=16))
    assert (cpu.tier, cpu.ollama_model, cpu.ollama_num_ctx) == ("cpu", "qwen3.5:0.8b", 4096)
    assert (cpu.asr_model, cpu.asr_device, cpu.asr_compute_type, cpu.asr_max_engines) == (
        "small", "cpu", "int8", 1)


def test_ram_and_cpu_influence_threads_and_low_vram_asr_choice():
    def low_with_ram(ram):
        return select_profile(HardwareInfo(gpu_name="GPU", vram_mb=4096, ram_total_mb=ram,
                                           physical_cores=64, logical_cores=64))
    assert low_with_ram(8 * 1024).asr_model == "medium"
    tight = low_with_ram(8 * 1024 - 1)
    assert tight.asr_model == "small" and any("8 GiB" in w for w in tight.warnings)
    assert tight.asr_cpu_threads == 6  # clamped off E-cores / leaves UI headroom
    tiny = select_profile(HardwareInfo(logical_cores=1, ram_total_mb=4096))
    assert tiny.asr_cpu_threads == 2 and tiny.asr_model == "small"
    assert any("RAM unknown" in w for w in select_profile(HardwareInfo()).warnings)


@pytest.mark.parametrize("tier,model,device,compute", [
    ("gpu-high", "qwen3.5:9b", "cuda", "float16"),
    ("gpu-mid", "qwen3.5:4b-q4_K_M", "cuda", "int8_float16"),
    ("low-vram", "qwen3.5:2b-q4_K_M", "cpu", "int8"),
    ("cpu", "qwen3.5:0.8b", "cpu", "int8"),
])
def test_forced_tier_presets_and_json(tier, model, device, compute):
    p = profile_for_tier(tier)
    assert (p.tier, p.ollama_model, p.asr_device, p.asr_compute_type) == (tier, model, device, compute)
    assert json.loads(json.dumps(p.to_dict()))["tier"] == tier
    assert asdict(p)["asr_strategy"]
    with pytest.raises(ValueError):
        profile_for_tier("extreme")


def test_apply_profile_is_pure_and_maps_all_runtime_keys():
    cfg = {"ollama_model": "old", "ollama_num_ctx": 123, "device": None,
           "model_dir": "/stale/large", "custom": "keep", "asr_max_engines": 4}
    before = dict(cfg)
    p = profile_for_tier("cpu")
    out = apply_profile(cfg, p)
    assert cfg == before and out is not cfg
    assert out["custom"] == "keep"
    assert out["ollama_model"] == "qwen3.5:0.8b" and out["ollama_num_ctx"] == 4096
    assert out["device"] == "cpu" and out["asr_engine"] == "auto"
    assert out["asr_max_engines"] == 1 and out["hardware_profile"] == "cpu"
    assert out["asr_strategy"] == "cpu-int8" and out["asr_model"] == "small"
    assert out["asr_compute_type"] == "int8" and out["asr_cpu_threads"] == 6
    assert "asr_model_dir" not in out and out["model_dir"] == "/stale/large"
    located = apply_profile(cfg, p, whisper_dir="/models/small/snapshot")
    assert located["asr_model_dir"] == "/models/small/snapshot"
    assert cfg == before
    with pytest.raises(TypeError):
        apply_profile(cfg, "cpu")  # type: ignore[arg-type]


def test_high_profile_mapping_keeps_quality_and_updates_switches():
    p = profile_for_tier("gpu-high")
    out = apply_profile({}, p)
    assert out["ollama_model"] == "qwen3.5:9b" and out["ollama_num_ctx"] == 0
    assert out["device"] == "cuda" and out["asr_compute_type"] == "float16"
    assert out["asr_model"] == "large-v3" and out["asr_max_engines"] == 2
