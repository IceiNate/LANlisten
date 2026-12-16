"""Verified model artifacts for LANlisten's hardware-aware setup.

Only real, published tags/assets belong here.  No code in this module performs
network I/O or downloads anything.

Ollama tags were checked 2026-12-16 against https://ollama.com/library/qwen3.5/tags
and the public registry manifests.  Hugging Face digests/sizes come from the
model API at the pinned commits below; LFS ``model.bin`` digests are the
published sha256 OIDs.  GitHub release asset sizes/digests come from the
``asr-models`` release API.  Where GitHub publishes no digest for an older
archive we deliberately keep ``sha256=None`` instead of inventing one.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

OLLAMA_REGISTRY_URL = "https://registry.ollama.ai"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434"
SHERPA_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
)


@dataclass(frozen=True)
class OllamaModelSpec:
    tag: str
    tier: str
    download_size_mb: int
    role: str
    source_url: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Sizes are the whole registry pull (layers + config), rounded to MiB, measured
# from registry manifests.  Installed size can differ from download size.
OLLAMA_MODELS: dict[str, OllamaModelSpec] = {
    "qwen3.5:9b": OllamaModelSpec(
        tag="qwen3.5:9b", tier="gpu-high", download_size_mb=6247,
        role="Highest-quality default translation for >=12 GiB total VRAM",
        source_url="https://ollama.com/library/qwen3.5:9b",
        notes="Preserves the existing GPU quality default / already-installed tag; no new quant choice.",
    ),
    "qwen3.5:4b-q4_K_M": OllamaModelSpec(
        tag="qwen3.5:4b-q4_K_M", tier="gpu-mid", download_size_mb=3170,
        role="Mid-VRAM translation, about half the footprint of 9b",
        source_url="https://ollama.com/library/qwen3.5:4b-q4_K_M",
        notes="Published Q4_K_M tag measured at ~3.17 GiB total pull.",
    ),
    "qwen3.5:2b-q4_K_M": OllamaModelSpec(
        tag="qwen3.5:2b-q4_K_M", tier="low-vram", download_size_mb=1856,
        role="Small-VRAM translation, leaving video/system memory headroom",
        source_url="https://ollama.com/library/qwen3.5:2b-q4_K_M",
        notes="Published Q4_K_M tag measured at ~1.86 GiB total pull.",
    ),
    "qwen3.5:0.8b": OllamaModelSpec(
        tag="qwen3.5:0.8b", tier="cpu", download_size_mb=1261,
        role="Smallest published Qwen3.5 for CPU-only or no measurable VRAM",
        source_url="https://ollama.com/library/qwen3.5:0.8b",
        notes="Published default 0.8b tag measured at ~1.26 GiB; do not assume a particular quant beyond the tag.",
    ),
}

OLLAMA_BY_TIER: dict[str, OllamaModelSpec] = {
    spec.tier: spec for spec in OLLAMA_MODELS.values()
}


@dataclass(frozen=True)
class WhisperFileSpec:
    name: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True)
class WhisperSpec:
    name: str
    repo: str
    revision: str
    files: tuple[WhisperFileSpec, ...]
    rank: str

    @property
    def cache_dir_name(self) -> str:
        return "models--" + self.repo.replace("/", "--")

    @property
    def install_relpath(self) -> str:
        """Path relative to the ``models`` root, matching config.py's snapshot scan."""
        return f"{self.cache_dir_name}/snapshots/{self.revision}"

    @property
    def size_bytes(self) -> int:
        return sum(f.size_bytes for f in self.files)

    @property
    def size_mb(self) -> int:
        return round(self.size_bytes / (1024 * 1024))

    def file_url(self, filename: str) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{filename}"

    def sha256_for(self, filename: str) -> str:
        for item in self.files:
            if item.name == filename:
                return item.sha256
        raise KeyError(filename)

    def missing_files(self, model_dir: str | Path) -> list[str]:
        """Files missing/empty/wrong-size.  Does not hash multi-GB existing files."""
        root = Path(model_dir)
        missing: list[str] = []
        for item in self.files:
            path = root / item.name
            try:
                if path.is_file() and path.stat().st_size == item.size_bytes:
                    continue
            except OSError:
                pass
            missing.append(item.name)
        return missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name, "repo": self.repo, "revision": self.revision,
            "rank": self.rank, "install_relpath": self.install_relpath,
            "size_bytes": self.size_bytes, "size_mb": self.size_mb,
            "files": [asdict(f) for f in self.files],
        }


_LARGE_REV = "edaa852ec7e145841d8ffdb056a99866b5f0a478"
_TURBO_REV = "4df90f75321148c3a29a9e2351b7ddf8f5b115a8"
_MEDIUM_REV = "08e178d48790749d25932bbc082711ddcfdfbc4f"
_SMALL_REV = "536b0662742c02347bc0e980a01041f333bce120"


def _wf(name: str, size: int, sha: str) -> WhisperFileSpec:
    assert len(sha) == 64 and sha == sha.lower()
    return WhisperFileSpec(name, size, sha)


# All sizes/digests pinned.  Non-LFS digests computed from the pinned downloads;
# no weight tensors were downloaded for this catalog (LFS OIDs came from API).
WHISPER_MODELS: dict[str, WhisperSpec] = {
    "large-v3": WhisperSpec(
        "large-v3", "Systran/faster-whisper-large-v3", _LARGE_REV, (
            _wf("config.json", 2394, "a9306624f5ec14270a014b647e5c316b6e03a662c369758d1b90697a7b0655b9"),
            _wf("preprocessor_config.json", 340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
            _wf("tokenizer.json", 2480617, "6d8cbd7cd0d8d5815e478dac67b85a26bbe77c1f5e0c6d76d1ce2abc0e5f21ca"),
            _wf("vocabulary.json", 1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
            _wf("model.bin", 3087284237, "69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1"),
        ), rank="Highest quality; GPU high-tier default.",
    ),
    "turbo": WhisperSpec(
        "turbo", "deepdml/faster-whisper-large-v3-turbo-ct2", _TURBO_REV, (
            _wf("config.json", 2263, "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            _wf("preprocessor_config.json", 340, "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711"),
            _wf("tokenizer.json", 2710337, "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
            _wf("vocabulary.json", 1068114, "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
            _wf("model.bin", 1617884929, "e76620f83d5f5b69efd3d87e3dc180c1bd21df9fbebacfd4335e5e1efcc018da"),
        ), rank="Optional legacy CLI choice; not selected automatically by profiles.",
    ),
    "medium": WhisperSpec(
        "medium", "Systran/faster-whisper-medium", _MEDIUM_REV, (
            _wf("config.json", 2257, "3622a2ddc41ec0e0fd4e68c13c6830f03b90c38d89aaad184de02c8c642cf807"),
            _wf("tokenizer.json", 2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            _wf("vocabulary.txt", 459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
            _wf("model.bin", 1527906378, "9b45e1009dcc4ab601eff815b61d80e60ce3fd8c74c1a14f4a282258286b51ae"),
        ), rank="Mid-VRAM GPU int8_float16; low-VRAM CPU int8 when RAM >= 8 GiB.",
    ),
    "small": WhisperSpec(
        "small", "Systran/faster-whisper-small", _SMALL_REV, (
            _wf("config.json", 2370, "b55496ac7940a7ae47d2c01eab40edfd8701feec1229d9cce3b40014383fb828"),
            _wf("tokenizer.json", 2203239, "fb7b63191e9bb045082c79fd742a3106a12c99513ab30df4a0d47fa6cb6fd0ab"),
            _wf("vocabulary.txt", 459861, "34ce3fe1c5041027b3f8d42912270993f986dbc4bb34cf27f951e34a1e453913"),
            _wf("model.bin", 483546902, "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671"),
        ), rank="CPU-only tier, or low-VRAM with less than 8 GiB system RAM.",
    ),
}


@dataclass(frozen=True)
class SherpaPackageSpec:
    name: str
    archive_bytes: int | None
    sha256: str | None
    languages: tuple[str, ...]
    group: str
    notes: str

    @property
    def filename(self) -> str:
        return f"{self.name}.tar.bz2"

    @property
    def url(self) -> str:
        return SHERPA_RELEASE_BASE + self.filename

    @property
    def size_mb(self) -> int | None:
        return round(self.archive_bytes / (1024 * 1024)) if self.archive_bytes else None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data.update(filename=self.filename, url=self.url)
        return data


# Opt-in only: these are additional *streaming* recognizers, distinct from the
# smaller offline models the router uses today.  No profile requires them yet;
# never pull these implicitly (total would be many GiB and adds a new runtime
# dependency).  sha256=None means GitHub published no digest for that asset.
SHERPA_STREAMING_MODELS: dict[str, SherpaPackageSpec] = {
    "sherpa-onnx-streaming-zipformer-zh-2025-06-30": SherpaPackageSpec(
        "sherpa-onnx-streaming-zipformer-zh-2025-06-30", 594086504,
        "8bfd89dc17c0342591f54ba26691fc18b864e62aa0761e1111ae219a96b0f9c4",
        ("zh",), "streaming", "Streaming Zipformer Chinese model; archive digest published by GitHub.",
    ),
    "sherpa-onnx-streaming-zipformer-korean-2024-06-16": SherpaPackageSpec(
        "sherpa-onnx-streaming-zipformer-korean-2024-06-16", 418218652,
        None, ("ko",), "streaming", "Streaming Zipformer Korean model; no published asset digest (record-only).",
    ),
    "sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en": SherpaPackageSpec(
        "sherpa-onnx-streaming-paraformer-trilingual-zh-cantonese-en", 1047671211,
        None, ("zh", "yue", "en"), "streaming",
        "Streaming Paraformer trilingual Chinese/Cantonese/English; no published asset digest (record-only).",
    ),
    "sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10": SherpaPackageSpec(
        "sherpa-onnx-streaming-zipformer-ar_en_id_ja_ru_th_vi_zh-2025-02-10", 259067783,
        "b2365f521a4e68cef277d37add05e05688e087ebfd93435d53740125a96b24b0",
        ("ar", "en", "id", "ja", "ru", "th", "vi", "zh"), "streaming",
        "Streaming multilingual Zipformer; published archive digest.",
    ),
}


def get_ollama_spec(tag: str) -> OllamaModelSpec:
    return OLLAMA_MODELS[tag]


def get_whisper_spec(name: str) -> WhisperSpec:
    return WHISPER_MODELS[name]


def sha256_for_key(key: str) -> str | None:
    """Published digest for a catalog key, or None when none is available.

    The legacy downloader's own computed table is checked first by
    download_models.verify_sha256; this covers new Hugging Face files and
    streaming archives.
    """
    if key.startswith("whisper:"):
        rest = key[len("whisper:"):]
        for spec in WHISPER_MODELS.values():
            prefix = spec.repo + "/"
            if rest.startswith(prefix):
                filename = rest[len(prefix):]
                try:
                    return spec.sha256_for(filename)
                except KeyError:
                    return None
        return None
    if key.startswith("sherpa:"):
        filename = key[len("sherpa:"):]
        for spec in SHERPA_STREAMING_MODELS.values():
            if spec.filename == filename:
                return spec.sha256
    return None


def models_for_tier(tier: str) -> dict[str, str]:
    """Catalog names required by a profile tier (not a downloader itself)."""
    from profiles import profile_for_tier
    profile = profile_for_tier(tier)
    return {"ollama": profile.ollama_model, "asr_whisper": profile.asr_model}
