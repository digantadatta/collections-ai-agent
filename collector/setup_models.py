"""One-time model setup: the Qwen language model file, Whisper speech recognition, Piper voices.

Used by the app's "Set up models" window, and runnable on its own:
    python -m collector.setup_models
Nothing is downloaded unless one of those is started by the user.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import httpx

from collector.config import AppConfig, load_config
from collector.paths import app_path

# progress(label, fraction 0..1 or None when unknown)
Progress = Callable[[str, Optional[float]], None]

PIPER_BASE = "https://huggingface.co/rhasspy/piper-voices/resolve/main"
QWEN_URL = ("https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/"
            "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")

GPU_MODEL = "models/whisper_gpu/ggml-large-v3-turbo.bin"
GPU_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo.bin"


@dataclass
class Item:
    key: str
    label: str
    size: str
    source: str
    present: bool


def piper_url(voice: str, ext: str) -> str:
    """en_US-amy-medium -> .../en/en_US/amy/medium/en_US-amy-medium.<ext>"""
    locale, name, quality = voice.split("-")
    return f"{PIPER_BASE}/{locale.split('_')[0]}/{locale}/{name}/{quality}/{voice}.{ext}"


def whisper_dir() -> Path:
    return app_path("models/whisper")


def _whisper_present(model: str) -> bool:
    try:
        from faster_whisper.utils import download_model

        download_model(model, cache_dir=str(whisper_dir()), local_files_only=True)
        return True
    except Exception:
        return False


def pending_items(config: AppConfig) -> list[Item]:
    qwen_path = app_path(config.models.llm.gguf_path)
    piper_dir = app_path(config.models.tts.models_dir)
    items = [
        Item("qwen", f"Qwen language model ({config.models.llm.model})", "about 2.5 GB", "huggingface.co/unsloth",
             qwen_path.exists()),
        Item("whisper", f"Whisper speech recognition ({config.models.stt.model})", "about 0.5 GB",
             "huggingface.co/Systran", _whisper_present(config.models.stt.model)),
    ]
    if config.models.stt.engine == "gpu":
        items.append(Item("whisper_gpu", "Whisper speech recognition for the graphics card (large-v3-turbo)", "about 1.6 GB",
                          "huggingface.co/ggerganov", app_path(GPU_MODEL).exists()))
    bn_model = config.models.stt.bengali_model
    if bn_model and bn_model != config.models.stt.model:
        items.append(Item("whisper_bn", f"Whisper for Bengali ({bn_model})", "about 1.5 GB", "huggingface.co/Systran",
                          _whisper_present(bn_model)))
    for voice in config.models.tts.all_voices():   # both Rohit's and Riya's voices, so switching is instant
        voice = voice.split("#")[0]
        if any(i.key == f"piper:{voice}" for i in items):
            continue                                 # two agents, two speakers, one file
        items.append(Item(f"piper:{voice}", f"Piper voice {voice}", "about 60 MB", "huggingface.co/rhasspy",
                          (piper_dir / f"{voice}.onnx").exists() and (piper_dir / f"{voice}.onnx.json").exists()))
    return items


def _download(url: str, dest: Path, label: str, progress: Progress) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=httpx.Timeout(60.0, connect=15.0)) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0)) or None
        done = 0
        with part.open("wb") as handle:
            for chunk in response.iter_bytes(1 << 16):
                handle.write(chunk)
                done += len(chunk)
                progress(label, done / total if total else None)
    part.replace(dest)


def run_setup(config: AppConfig, progress: Progress, only_missing: bool = True) -> None:
    for item in pending_items(config):
        if item.present and only_missing:
            progress(f"{item.label}: already installed", 1.0)
            continue
        if item.key == "qwen":
            _download(QWEN_URL, app_path(config.models.llm.gguf_path), f"Downloading {item.label}", progress)
        elif item.key == "whisper":
            from faster_whisper.utils import download_model

            progress(f"Downloading {item.label}", None)
            download_model(config.models.stt.model, cache_dir=str(whisper_dir()))
        elif item.key == "whisper_gpu":
            _download(GPU_URL, app_path(GPU_MODEL), f"Downloading {item.label}", progress)
        elif item.key == "whisper_bn":
            from faster_whisper.utils import download_model

            progress(f"Downloading {item.label}", None)
            download_model(config.models.stt.bengali_model, cache_dir=str(whisper_dir()))
        elif item.key.startswith("piper:"):
            voice = item.key.split(":", 1)[1]
            out = app_path(config.models.tts.models_dir)
            for ext in ("onnx.json", "onnx"):
                _download(piper_url(voice, ext), out / f"{voice}.{ext}", f"Downloading {item.label}", progress)
    progress("All models are ready", 1.0)


def main() -> None:
    config = load_config(app_path("config.yaml"))
    items = pending_items(config)
    print("Models needed:")
    for item in items:
        print(f"  [{'x' if item.present else ' '}] {item.label}  ({item.size}, from {item.source})")
    last = {"label": ""}

    def show(label: str, fraction: Optional[float]) -> None:
        text = f"{label} {int(fraction * 100)}%" if fraction is not None else label
        if text != last["label"]:
            print(text, flush=True)
            last["label"] = text

    run_setup(config, show)


if __name__ == "__main__":
    main()
