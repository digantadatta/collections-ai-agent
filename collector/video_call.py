"""The app's side of a video call: starts the video helper (video\\engine\\video_server.py, its own Python) and shows the
right picture for the sound being played. If the helper is missing, slow or dies, the call simply carries on as a voice
call with the agent's picture.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from collector.audio import SPEAKER_RATE

logger = logging.getLogger("collector.video")

FPS = 12.5                               # as drawn by the helper (video\engine\ditto_amd.py)
# The face is driven by the sound itself (Ditto reads the audio, not the words), so every language the agent speaks works.
VIDEO_LANGUAGES = {"en", "hi", "hinglish", "bn"}
# Ditto's emotions: angry 0, disgust 1, fear 2, happy 3, neutral 4, sad 5, surprise 6, contempt 7. Mixed with neutral,
# so the face is expressive but never theatrical; "stern" is firm, not furious.
EMOTION = {"empathy": [4, 5], "warm": [3, 4], "stern": [0], "firm": [0, 4], "sad": [5], "amused": [3], "relieved": [3, 4],
           "surprised": [4, 6], "worried": [2, 4, 5], "question": 4, "talk": 4}
_MAX_WAIT_S = 2.5                        # never hold the agent's voice back longer than this for the picture
_HEAD_START = 2                          # frames ready before the sound starts (they come in pairs)


@dataclass
class Clip:
    id: int
    n: int
    frames: list[bytes] = field(default_factory=list)
    start: Optional[int] = None          # sample at which its sound starts, on the speaker's clock


class VideoHelper:
    def __init__(self, root: Path, python: Optional[Path] = None, script: Optional[Path] = None,
                 on_event: Optional[Callable[[dict[str, Any]], None]] = None):
        self.root = root
        self.python = python or root / "video/venv/Scripts/python.exe"
        self.script = script or root / "video/engine/video_server.py"
        self.on_event = on_event or (lambda ev: None)
        self.state = "off"               # off | loading | ready | error
        self.error = ""
        self.fps = 0.0
        self.face: Optional[Path] = None
        self.idle: list[bytes] = []
        self.self_view: Optional[bytes] = None
        self.cues: dict[str, Any] = {}
        self._clips: list[Clip] = []
        self._next_id = 1
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._write_lock = threading.Lock()

    def installed(self, face: Optional[Path]) -> bool:
        return bool(face and face.exists() and self.python.exists() and self.script.exists()
                    and (self.root / "models/video/ditto_pytorch/models/decoder.pth").exists())

    # -- life cycle -----------------------------------------------------------------------------------------------

    def start(self, face: Path) -> None:
        """Start the helper, or give a running one a new face. Returns at once; `state` says when it is ready."""
        if self.face == face and self.state in ("loading", "ready"):
            return
        self.face, self.idle, self.state, self.error = face, [], "loading", ""
        if self._proc is None or self._proc.poll() is not None:
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                self._proc = subprocess.Popen([str(self.python), "-X", "utf8", "-I", str(self.script)], stdin=subprocess.PIPE,
                                              stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
            except OSError as exc:
                self.state, self.error = "error", str(exc)
                return
            threading.Thread(target=self._read, args=(self._proc,), daemon=True).start()
        self._post({"op": "face", "path": str(face)})

    def stop(self) -> None:
        proc, self._proc, self.state = self._proc, None, "off"
        if proc is not None:
            try:
                proc.stdin.close()       # the helper exits when its input closes
                proc.wait(2)
            except (OSError, subprocess.TimeoutExpired):
                proc.kill()

    @property
    def ready(self) -> bool:
        return self.state == "ready"

    def _post(self, msg: dict[str, Any], data: bytes = b"") -> bool:
        proc = self._proc
        if proc is None or proc.poll() is not None:
            return False
        head = json.dumps(msg).encode()
        try:
            with self._write_lock:
                proc.stdin.write(struct.pack("<II", len(head), len(data)) + head + data)
                proc.stdin.flush()
            return True
        except (OSError, ValueError):
            return False

    def _read(self, proc: subprocess.Popen) -> None:
        def exact(n: int) -> bytes:
            buf = proc.stdout.read(n)
            if len(buf) < n:
                raise EOFError
            return buf

        try:
            while True:
                a, b = struct.unpack("<II", exact(8))
                msg, data = json.loads(exact(a)), exact(b)
                self._on_message(msg, data)
        except (EOFError, OSError, ValueError):
            if self._proc is proc:
                self.state, self.error = "error", self.error or "The video helper stopped."
                self.self_view, self.cues = None, {}
                logger.warning("%s The call carries on with voice only.", self.error)

    def _on_message(self, msg: dict[str, Any], data: bytes) -> None:
        ev = msg.get("ev")
        if ev == "frame":
            with self._lock:
                for clip in self._clips:
                    if clip.id == msg["id"]:
                        clip.frames.append(data)
                        break
        elif ev == "idle":
            if msg["i"] == 0:
                self.idle = []
            self.idle.append(data)
        elif ev == "ready":
            self.state, self.fps = "ready", float(msg["fps"])
            logger.info("Video is ready: %.1f frames per second", self.fps)
        elif ev == "self":
            self.self_view = data
        elif ev == "cues":
            self.cues = {k: v for k, v in msg.items() if k != "ev"}
            self.on_event({"type": "video_cues", "cues": self.cues})
        elif ev == "error":
            logger.warning("Video helper: %s", msg.get("text"))
            if msg.get("fatal"):
                self.state, self.error = "error", str(msg.get("text"))
            if msg.get("camera"):
                self.on_event({"type": "camera_error", "message": str(msg.get("text"))})

    # -- the agent's picture ----------------------------------------------------------------------------------------

    def say(self, pcm: bytes, emotion: Any = 4, first: bool = False, mood: str = "talk") -> Optional[Clip]:
        if not self.ready:
            return None
        samples = len(pcm) // 2
        clip = Clip(self._next_id, max(1, math.ceil(samples * FPS / SPEAKER_RATE)))
        self._next_id += 1
        with self._lock:
            self._clips = [c for c in self._clips if c.start is None or c.id > clip.id - 6] + [clip]
        if not self._post({"op": "say", "id": clip.id, "emotion": emotion, "first": first, "mood": mood}, pcm):
            return None
        return clip

    def head_start(self, n: int) -> int:
        """Frames to have ready before the sound starts, so that the picture never falls behind it."""
        if self.fps <= 0:
            return min(n, _HEAD_START)
        behind = max(0.0, 1 - 0.92 * self.fps / FPS)        # 8% spare: the language model shares the graphics card
        return min(n, _HEAD_START + int(n * behind + 0.999))

    async def wait_for(self, clip: Clip) -> None:
        need, until = self.head_start(clip.n), time.monotonic() + _MAX_WAIT_S
        while len(clip.frames) < need and time.monotonic() < until and self.ready:
            await asyncio.sleep(0.01)

    def cancel(self) -> None:
        """The customer interrupted: forget what was still to be shown."""
        with self._lock:
            self._clips = []
        self._post({"op": "cancel"})

    def speaking_frame(self, played: int) -> Optional[bytes]:
        """The frame for this moment of sound, or None when the agent is not talking."""
        with self._lock:
            for clip in reversed(self._clips):
                if clip.start is None or not clip.frames:
                    continue
                i = math.floor((played - clip.start) * FPS / SPEAKER_RATE)
                if 0 <= i < clip.n:
                    return clip.frames[min(i, len(clip.frames) - 1)]
        return None

    def idle_frame(self, now: float) -> Optional[bytes]:
        """Listening: blinking and small movements, played forwards and backwards so there is no jump."""
        n = len(self.idle)
        if n < 2:
            return self.idle[0] if n else None
        k = int(now * FPS) % (2 * n - 2)
        return self.idle[k if k < n else 2 * n - 2 - k]

    # -- the customer's camera (only when they switch it on) ----------------------------------------------------------

    def camera(self, on: bool, index: int = 0, window: str = "", push: bool = False) -> None:
        """push: the pictures come from the app (the customer's phone, phone_link.py) through camera_frame()."""
        self.cues, self.self_view = {}, None
        self._post({"op": "camera", "on": bool(on), "index": index, "window": window, "push": bool(push)})

    def camera_frame(self, jpeg: bytes) -> None:
        """One picture from the customer's phone camera, looked at in memory by the helper and dropped."""
        self._post({"op": "cam_frame"}, jpeg)
