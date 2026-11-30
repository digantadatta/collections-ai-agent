"""Starts the desktop app. This file is also the entry point of the .exe."""

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path


def _fix_std_streams() -> None:
    """A windowed .exe has no console, so stdout/stderr are None. Some libraries print to them."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))


def _ensure_default_files() -> None:
    """First run of the .exe: put an editable config.yaml and sample customers next to it."""
    from collector.paths import APP_DIR, RESOURCE_DIR

    defaults = {
        RESOURCE_DIR / "defaults" / "config.yaml": APP_DIR / "config.yaml",
        RESOURCE_DIR / "defaults" / "data" / "borrowers.example.json": APP_DIR / "data" / "borrowers.json",
        # A fresh copy of the source (e.g. from GitHub) has only the sample customers: real ones are never committed.
        APP_DIR / "data" / "borrowers.example.json": APP_DIR / "data" / "borrowers.json",
    }
    for source, target in defaults.items():
        if source.exists() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
    (APP_DIR / "data").mkdir(parents=True, exist_ok=True)


def main() -> int:
    _fix_std_streams()
    from collector.paths import APP_DIR

    os.chdir(APP_DIR)
    _ensure_default_files()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(APP_DIR / "data" / "app.log", encoding="utf-8")],
    )
    logger = logging.getLogger("collector")

    selftest = "--selftest" in sys.argv
    try:
        from collector.config import ConfigError
        from collector.engine import Engine, build_runtime
        from collector.gui import App

        runtime = build_runtime()
    except Exception as exc:  # show a readable message instead of a silent crash
        logger.exception("Startup failed")
        try:
            import tkinter
            from tkinter import messagebox

            root = tkinter.Tk()
            root.withdraw()
            messagebox.showerror("Collections Voice Agent could not start", str(exc))
        except Exception:
            pass
        return 1

    engine = Engine(runtime)
    engine.start(warm_up=not selftest)

    app = App(engine)
    if selftest:
        for _ in range(20):
            app.update()
        report = APP_DIR / "data" / "selftest.txt"
        # Make sure every heavy library really got bundled (they are otherwise only loaded on the first call).
        import ctranslate2
        import faster_whisper
        from collector.llm import _add_cuda_dll_dirs

        _add_cuda_dll_dirs()
        import llama_cpp
        import onnxruntime
        import piper
        import sounddevice
        import webrtcvad
        from faster_whisper.utils import download_model  # noqa: F401
        from piper import PiperVoice  # noqa: F401

        from collector.audio import make_frame_vad
        from collector.tts import split_by_script

        vad_ok = make_frame_vad(2)(b"\x00\x00" * 480) is False
        runs = split_by_script("नमस्ते, मैं Rohit बोल रहा हूँ")
        report.write_text(
            f"OK agent={runtime.config.company.agent_name} company={runtime.config.company.name} "
            f"customers={len(runtime.store.list())} libs=ctranslate2,faster_whisper,llama_cpp,onnxruntime,piper,"
            f"sounddevice,webrtcvad vad={vad_ok} script_runs={[lang for lang, _ in runs]} "
            f"tz={runtime.config.calling.now().tzname()}\n", encoding="utf-8")
        print(report.read_text(encoding="utf-8"), end="")
        app.on_close()
        return 0

    app.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
