"""The app's side of the voice helper (voice\\engine\\voice_server.py, its own Python): Indian-accented speech in one voice
per agent. Built like the video helper (collector/video_call.py). If the helper is missing, slow or dies, `say` returns
None and the caller speaks the sentence with Piper instead, so a call never fails because of it.
"""

from __future__ import annotations

import atexit
import json
import logging
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

logger = logging.getLogger("collector.voice")

_GIVE_UP_AFTER = 3          # this many failed or late sentences in a row: Piper speaks until the helper is restarted


@dataclass
class _Pending:
    done: threading.Event = field(default_factory=threading.Event)
    audio: Optional[np.ndarray] = None
    rate: int = 0


def helper_python(root: Path, device: str) -> tuple[Path, str]:
    """(Python to run the helper with, device for it). The graphics card needs the video helper's PyTorch for AMD
    (video\\venv); voice\\venv has PyTorch for the CPU. Nothing is installed into video\\venv for this."""
    gpu, cpu = root / "video/venv/Scripts/python.exe", root / "voice/venv/Scripts/python.exe"
    if device == "cpu" or (device == "auto" and not gpu.exists()):
        return cpu, "cpu"
    return gpu, "cuda"


class VoiceHelper:
    def __init__(self, root: Path, models: Path, device: str = "auto", threads: int = 4,
                 python: Optional[Path] = None, script: Optional[Path] = None):
        self.root, self.models = root, models
        chosen, self.device = helper_python(root, device)
        self.python = python or chosen
        self.script = script or root / "voice/engine/voice_server.py"
        self.threads = threads
        self.state = "off"                   # off | loading | ready | error | slow
        self.error = ""
        self.info: dict[str, Any] = {}
        self._proc: Optional[subprocess.Popen] = None
        self._pending: dict[int, _Pending] = {}
        self._next_id = 1
        self._failures = 0
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._ready = threading.Event()

    def installed(self) -> bool:
        need = [self.python, self.script, self.models / "openvoice_v2/checkpoint.pth",
                self.models / "indic/enhi/fastpitch.pt", self.models / "indic/bn/fastpitch.pt"]
        return all(p.exists() for p in need)

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    # -- life cycle -----------------------------------------------------------------------------------------------

    def start(self) -> None:
        """Start the helper (returns at once; `wait_ready` or `state` say when it can speak)."""
        if self._proc is not None and self._proc.poll() is None and self.state in ("loading", "ready"):
            return
        if not self.installed():
            self.state, self.error = "error", "The voice helper or its models are not installed."
            return
        self.state, self.error, self._failures = "loading", "", 0
        self._ready.clear()
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        cmd = [str(self.python), "-X", "utf8", "-I", str(self.script), "--device", self.device,
               "--threads", str(self.threads)]
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                          creationflags=flags)
        except OSError as exc:
            self.state, self.error = "error", str(exc)
            self._ready.set()
            return
        threading.Thread(target=self._read, args=(self._proc,), daemon=True, name="voice-helper").start()

    def wait_ready(self, timeout: float) -> bool:
        self._ready.wait(timeout)
        return self.ready

    def stop(self) -> None:
        proc, self._proc, self.state = self._proc, None, "off"
        self._release_all()
        if proc is not None:
            try:
                proc.stdin.close()           # the helper exits when its input closes
                proc.wait(3)
            except (OSError, subprocess.TimeoutExpired, ValueError):
                proc.kill()

    # -- speech ---------------------------------------------------------------------------------------------------

    def say(self, text: str, voice: str, ref: str, speed: float = 1.0, timeout: float = 2.5) \
            -> Optional[tuple[np.ndarray, int]]:
        """(float32 samples, rate), or None when the helper cannot say it in time."""
        if not self.ready:
            return None
        with self._lock:
            rid, self._next_id = self._next_id, self._next_id + 1
            slot = self._pending[rid] = _Pending()
        started = time.monotonic()
        ok = self._post({"op": "say", "id": rid, "text": text, "voice": voice, "ref": ref, "speed": round(speed, 3)})
        if ok:
            slot.done.wait(timeout)
        with self._lock:
            self._pending.pop(rid, None)
        if slot.audio is None:
            self._failed("late" if ok and not slot.done.is_set() else "failed",
                         f"{time.monotonic() - started:.1f} s for {len(text)} characters")
            return None
        self._failures = 0
        return slot.audio, slot.rate

    def _failed(self, how: str, detail: str) -> None:
        self._failures += 1
        logger.warning("Voice helper %s (%s); Piper says this sentence.", how, detail)
        if self._failures >= _GIVE_UP_AFTER and self.state == "ready":
            self.state, self.error = "slow", f"{self._failures} sentences in a row were late or failed"
            logger.warning("Voice helper: %s. Piper speaks from now on.", self.error)

    # -- pipe -----------------------------------------------------------------------------------------------------

    def _post(self, msg: dict[str, Any]) -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        head = json.dumps(msg).encode()
        try:
            with self._write_lock:
                proc.stdin.write(struct.pack("<II", len(head), 0) + head)
                proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def _read(self, proc: subprocess.Popen) -> None:
        def exact(n: int) -> bytes:
            buf = b""
            while len(buf) < n:
                part = proc.stdout.read(n - len(buf))
                if not part:
                    raise EOFError
                buf += part
            return buf

        try:
            while True:
                a, b = struct.unpack("<II", exact(8))
                msg, data = json.loads(exact(a)), exact(b)
                self.on_message(msg, data)
        except (EOFError, OSError, ValueError):
            if self._proc is proc:
                self.state, self.error = "error", self.error or "The voice helper stopped."
                logger.warning("%s Piper speaks from now on.", self.error)
            self._release_all()
            self._ready.set()

    def on_message(self, msg: dict[str, Any], data: bytes) -> None:
        ev = msg.get("ev")
        if ev == "audio":
            with self._lock:
                slot = self._pending.get(msg.get("id"))
            if slot is not None:
                slot.audio, slot.rate = np.frombuffer(data, "<f4").astype(np.float32), int(msg["rate"])
                slot.done.set()
        elif ev == "ready":
            self.info = {k: v for k, v in msg.items() if k != "ev"}
            self.state = "ready"
            logger.info("Voice helper ready on %s (%s s to load, %s MB of graphics memory)", msg.get("device"),
                        msg.get("load_s"), msg.get("vram_mb"))
            self._ready.set()
        elif ev == "error":
            logger.warning("Voice helper: %s", msg.get("text"))
            if msg.get("fatal"):
                self.state, self.error = "error", str(msg.get("text"))
                self._ready.set()
            with self._lock:
                slot = self._pending.get(msg.get("id"))
            if slot is not None:
                slot.done.set()                  # no audio: the caller falls back at once

    def _release_all(self) -> None:
        with self._lock:
            slots = list(self._pending.values())
        for slot in slots:
            slot.done.set()


_shared: dict[tuple, VoiceHelper] = {}
_shared_lock = threading.Lock()


def shared_helper(root: Path, models: Path, device: str = "auto", threads: int = 4) -> VoiceHelper:
    """One helper for the whole app: it knows both agents' voices, so switching Rohit/Riya needs no restart."""
    key = (str(root), str(models), device, threads)
    with _shared_lock:
        helper = _shared.get(key)
        if helper is None:
            helper = _shared[key] = VoiceHelper(root, models, device, threads)
            atexit.register(helper.stop)
        return helper
