"""Laptop microphone and speakers through PortAudio (sounddevice).

Input  : 16 kHz mono PCM16, delivered in 20 ms blocks to a callback.
Output : 24 kHz mono PCM16 from a byte queue, plus a built-in ringtone.
The output buffer can be emptied instantly, which is what makes barge-in work.
"""

from __future__ import annotations

import threading
from typing import Callable, Optional

import numpy as np

from collector.audio import MIC_RATE, SPEAKER_RATE

BLOCK_SAMPLES = MIC_RATE // 50  # 20 ms


def list_devices() -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """(inputs, outputs) on the default host API, as (index, name). Empty if audio is unavailable."""
    try:
        import sounddevice as sd

        host = sd.query_hostapis(sd.default.hostapi) if sd.default.hostapi is not None else None
        allowed = set(host["devices"]) if host else None
        inputs, outputs = [], []
        for index, dev in enumerate(sd.query_devices()):
            if allowed is not None and index not in allowed:
                continue
            if dev["max_input_channels"] > 0:
                inputs.append((index, dev["name"]))
            if dev["max_output_channels"] > 0:
                outputs.append((index, dev["name"]))
        return inputs, outputs
    except Exception:
        return [], []


def _ringtone(seconds: float = 3.0) -> np.ndarray:
    """A phone-style ring: 1 s of a 440+480 Hz tone, then 2 s of silence, looped."""
    t = np.arange(int(SPEAKER_RATE * seconds)) / SPEAKER_RATE
    tone = 0.18 * (np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 480 * t))
    envelope = ((t % seconds) < 1.0).astype(np.float32)
    fade = np.minimum(1.0, np.minimum((t % seconds) / 0.02, (1.0 - (t % seconds)) / 0.02).clip(0, 1))
    return (tone * envelope * fade * 32767).astype(np.int16)


class AudioIO:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._ring_on = False
        self._ring = _ringtone()
        self._ring_pos = 0
        self._played = 0
        self._queued = 0      # samples handed over so far, and how many of them have been played (for the video)
        self._out = None
        self._inp = None
        self.mic_level = 0.0
        self.out_level = 0.0

    # -- output ------------------------------------------------------------

    def open_output(self, device: Optional[int] = None) -> None:
        if self._out is not None:
            return
        import sounddevice as sd

        # PortAudio's default is its lowest latency, a few ms of headroom. While the language model, speech recognition
        # and the video face all run, Python can miss the audio callback by more than that, and every miss is a crack or
        # a gap in the agent's voice ("आपका वॉइस कट गया" on a real call). 150 ms of buffer removes that; barge-in still
        # clears the queue at once.
        self._out = sd.OutputStream(
            samplerate=SPEAKER_RATE, channels=1, dtype="int16", device=device, callback=self._out_callback,
            latency=0.15, blocksize=int(SPEAKER_RATE * 0.02),
        )
        self._out.start()

    def _out_callback(self, outdata, frames, _time, _status) -> None:
        need = frames * 2
        with self._lock:
            chunk = bytes(self._buf[:need])
            del self._buf[:need]
            self._played += frames
            ring_on = self._ring_on
        block = np.zeros(frames, dtype=np.int32)
        if chunk:
            samples = np.frombuffer(chunk, dtype="<i2")
            block[: len(samples)] = samples
        if ring_on:
            idx = (self._ring_pos + np.arange(frames)) % len(self._ring)
            block += self._ring[idx]
            self._ring_pos = int((self._ring_pos + frames) % len(self._ring))
        block = np.clip(block, -32768, 32767).astype(np.int16)
        outdata[:, 0] = block
        self.out_level = float(np.sqrt(np.mean((block / 32768.0) ** 2)))

    def play(self, pcm: bytes) -> int:
        """Queue some sound. Returns the position, on the speaker's sample clock, at which it will start."""
        if len(pcm) % 2:
            pcm = pcm[:-1]
        with self._lock:
            if not self._buf:          # nothing waiting: it starts with the very next block
                self._queued = self._played
            start = self._queued
            self._buf.extend(pcm)
            self._queued += len(pcm) // 2
            return start

    def played_samples(self) -> int:
        """How far into the agent's sound the speakers are, allowing for the sound card's own delay."""
        with self._lock:
            played = self._played
        latency = getattr(self._out, "latency", 0.0) or 0.0
        return played - int(min(0.3, latency) * SPEAKER_RATE)

    def clear(self) -> None:
        """Stop talking right now."""
        with self._lock:
            self._buf.clear()

    def buffered_seconds(self) -> float:
        with self._lock:
            return len(self._buf) / 2 / SPEAKER_RATE

    def set_ringing(self, on: bool) -> None:
        with self._lock:
            self._ring_on = on
            if on:
                self._ring_pos = 0

    # -- input -------------------------------------------------------------

    def open_input(self, on_block: Callable[[bytes], None], device: Optional[int] = None) -> None:
        if self._inp is not None:
            return
        import sounddevice as sd

        def callback(indata, _frames, _time, _status) -> None:
            data = bytes(indata)
            samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
            self.mic_level = float(np.sqrt(np.mean(samples * samples))) if len(samples) else 0.0
            on_block(data)

        self._inp = sd.RawInputStream(
            samplerate=MIC_RATE, channels=1, dtype="int16", blocksize=BLOCK_SAMPLES,
            device=device, callback=callback,
        )
        self._inp.start()

    # -- shutdown ------------------------------------------------------------

    def close(self) -> None:
        for stream in (self._inp, self._out):
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
        self._inp = self._out = None
        self.set_ringing(False)
        self.clear()
        self.mic_level = self.out_level = 0.0
