"""Connects a call to WhatsApp (or any other calling program) on this PC, for demo calls to people who have agreed to one.

  agent's voice   -> "CABLE Input" (VB-CABLE); WhatsApp uses "CABLE Output" as its microphone. Also to your speakers.
  other person    <- whatever plays on your speakers (WASAPI loopback), so you hear them as well
  agent's picture -> a virtual camera (Unity Capture or OBS); WhatsApp uses it as its camera

You place and end the WhatsApp call yourself. Only customers marked as a demo may be called this way: the agent then says
first, in code, that it is an AI, that this is a demo and that nothing is owed.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Callable, Optional

import numpy as np

from collector.audio import MIC_RATE, SPEAKER_RATE
from collector.audio_io import BLOCK_SAMPLES, AudioIO

logger = logging.getLogger("collector.whatsapp")

CABLE = "CABLE Input"
CALL_WINDOW = "whatsapp"
VCAM_SIZE = (640, 480)


def cable_device() -> Optional[int]:
    """The virtual microphone's input side, if VB-CABLE is installed."""
    try:
        import sounddevice as sd

        for index, dev in enumerate(sd.query_devices()):
            if CABLE.lower() in dev["name"].lower() and dev["max_output_channels"] > 0:
                return index
    except Exception:
        pass
    return None


def your_speakers() -> tuple[Optional[int], str]:
    """What you listen on: the default output, or your headphones if the cable has made itself the default (installing it
    does that, and then you would hear nothing and the other person would hear themselves)."""
    import sounddevice as sd

    devices = list(enumerate(sd.query_devices()))
    default = sd.default.device[1]
    first = [(k, d["name"]) for k, d in devices if k == default]
    outs = [(k, d["name"]) for k, d in devices if d["max_output_channels"] > 0 and d["hostapi"] == sd.default.hostapi]
    heads = [x for x in outs if "headphone" in x[1].lower()]
    for index, name in first + heads + outs:
        if "cable" not in name.lower() and "mapper" not in name.lower():
            return index, name
    return None, ""


_MIC_KEY = "/".join(("SOFTWARE", "Microsoft", "Windows", "CurrentVersion", "CapabilityAccessManager", "ConsentStore", "microphone")).replace("/", chr(92))
_CALLERS = ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "whatsapp")


def whatsapp_has_mic() -> bool:
    """Is a browser or WhatsApp using the microphone right now? Windows notes when each program stopped; 0 = still using it.
    It is released the moment the WhatsApp call ends, whoever ended it."""
    import winreg

    def in_use(path: str) -> bool:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, path) as key:
                for k in range(winreg.QueryInfoKey(key)[0]):
                    name = winreg.EnumKey(key, k)
                    if not any(c in name.lower() for c in _CALLERS):
                        continue
                    try:
                        with winreg.OpenKey(key, name) as sub:
                            if winreg.QueryValueEx(sub, "LastUsedTimeStop")[0] == 0:
                                return True
                    except OSError:
                        continue
        except OSError:
            pass
        return False

    return in_use(_MIC_KEY) or in_use(_MIC_KEY + chr(92) + "NonPackaged")


class CallWatch:
    """Says once when the WhatsApp call is over: the microphone was in use and has been free for a moment."""

    GONE_FOR = 3                     # checks in a row, so that a short hiccup does not end a call

    def __init__(self, has_mic: Callable[[], bool] = whatsapp_has_mic):
        self._has_mic, self._seen, self._gone = has_mic, False, 0

    def over(self) -> bool:
        if self._has_mic():
            self._seen, self._gone = True, 0
            return False
        self._gone += 1
        return self._seen and self._gone >= self.GONE_FOR


def to_16k_mono(block: bytes, rate: int, channels: int) -> np.ndarray:
    a = np.frombuffer(block, "<i2").astype(np.float32).reshape(-1, channels).mean(axis=1)
    if rate == MIC_RATE:
        return a
    if rate % MIC_RATE == 0:                        # 48000 -> 16000: average, which also keeps out what would alias
        k = rate // MIC_RATE
        return a[: a.size // k * k].reshape(-1, k).mean(axis=1)
    n = int(round(a.size * MIC_RATE / rate))
    return np.interp(np.linspace(0, a.size - 1, n), np.arange(a.size), a).astype(np.float32)


class Blocks:
    """Any amount of sound in, exact 20 ms blocks out, as the call engine expects them."""

    def __init__(self, on_block: Callable[[bytes], None]):
        self._on_block, self._rest = on_block, np.zeros(0, np.float32)

    def add(self, samples: np.ndarray) -> None:
        self._rest = np.concatenate([self._rest, samples])
        while self._rest.size >= BLOCK_SAMPLES:
            block, self._rest = self._rest[:BLOCK_SAMPLES], self._rest[BLOCK_SAMPLES:]
            self._on_block(np.clip(block, -32768, 32767).astype("<i2").tobytes())


class WhatsAppAudio(AudioIO):
    """The call engine's speakers and microphone, with WhatsApp on the other side."""

    def __init__(self) -> None:
        super().__init__()
        self._monitor: Any = None
        self._monitor_buf = bytearray()
        self._monitor_lock = threading.Lock()
        self._pa: Any = None
        self._loop: Any = None

    def open_output(self, device: Optional[int] = None) -> None:
        cable = cable_device()
        if cable is None:
            raise RuntimeError("VB-CABLE is not installed, so WhatsApp cannot hear the agent")
        super().open_output(cable)
        import sounddevice as sd

        def monitor(outdata, frames, _time, _status) -> None:
            with self._monitor_lock:
                chunk = bytes(self._monitor_buf[: frames * 2])
                del self._monitor_buf[: frames * 2]
            outdata[:, 0] = np.frombuffer(chunk.ljust(frames * 2, b"\0"), "<i2")

        try:                                        # you hear the agent too
            self._monitor = sd.OutputStream(samplerate=SPEAKER_RATE, channels=1, dtype="int16", device=your_speakers()[0], callback=monitor)
            self._monitor.start()
        except Exception:
            logger.exception("You will not hear the agent on your own speakers")

    def play(self, pcm: bytes) -> int:
        with self._monitor_lock:
            if self._monitor is not None:
                self._monitor_buf.extend(pcm[: len(pcm) // 2 * 2])
        return super().play(pcm)

    def clear(self) -> None:
        with self._monitor_lock:
            self._monitor_buf.clear()
        super().clear()

    def set_ringing(self, on: bool) -> None:
        pass                                        # WhatsApp does the ringing; nothing must ring in their ear

    def open_input(self, on_block: Callable[[bytes], None], device: Optional[int] = None) -> None:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        dev = self._pa.get_default_wasapi_loopback()
        _index, name = your_speakers()
        for other in self._pa.get_loopback_device_info_generator():      # the same speakers you hear them on
            if name and other["name"].lower().startswith(name.lower()[:20]):
                dev = other
                break
        rate, channels = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])

        def deliver(block: bytes) -> None:
            samples = np.frombuffer(block, "<i2").astype(np.float32) / 32768
            self.mic_level = float(np.sqrt(np.mean(samples * samples)))
            on_block(block)

        blocks = Blocks(deliver)

        def callback(data, _frames, _time, _status):
            blocks.add(to_16k_mono(data, rate, channels))
            return None, pyaudio.paContinue

        self._loop = self._pa.open(format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
                                   input_device_index=dev["index"], frames_per_buffer=rate // 50, stream_callback=callback)

    def close(self) -> None:
        for step in (lambda: self._loop and (self._loop.stop_stream(), self._loop.close()), lambda: self._pa and self._pa.terminate(),
                     lambda: self._monitor and (self._monitor.stop(), self._monitor.close())):
            try:
                step()
            except Exception:
                pass
        self._loop = self._pa = self._monitor = None
        super().close()


class VirtualCamera:
    """Shows the agent's picture, with its AI label, as a camera other programs can choose."""

    def __init__(self) -> None:
        self._cam: Any = None
        self.error = ""

    def open(self, fps: int = 15) -> bool:
        try:
            import pyvirtualcam

            self._cam = pyvirtualcam.Camera(width=VCAM_SIZE[0], height=VCAM_SIZE[1], fps=fps)
            return True
        except Exception as exc:
            self.error = str(exc)
            logger.warning("No virtual camera: %s", exc)
            return False

    def show(self, picture: Any) -> None:
        if self._cam is None:
            return
        try:
            self._cam.send(np.asarray(letterbox(picture)))
        except Exception:
            logger.exception("The virtual camera stopped")
            self.close()

    def close(self) -> None:
        cam, self._cam = self._cam, None
        if cam is not None:
            try:
                cam.close()
            except Exception:
                pass


def letterbox(picture: Any) -> Any:
    """The whole picture, so that the AI label is always in it, on a dark background."""
    from PIL import Image

    w, h = VCAM_SIZE
    scale = min(w / picture.width, h / picture.height)
    size = (round(picture.width * scale), round(picture.height * scale))
    out = Image.new("RGB", VCAM_SIZE, (14, 18, 26))
    out.paste(picture if size == picture.size else picture.resize(size, Image.Resampling.BILINEAR), ((w - size[0]) // 2, (h - size[1]) // 2))
    return out


def ready() -> tuple[bool, str]:
    """(can WhatsApp calls be made, what is missing)."""
    if cable_device() is None:
        return False, "Install VB-CABLE first (video\\drivers\\vbcable\\VBCABLE_Setup_x64.exe, run as administrator)"
    return True, ""
