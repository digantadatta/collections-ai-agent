"""Records every call as ONE compressed file, so that it can be watched or heard like a call and errors can be found.

One folder per call under ``data/recordings/``:

  call.m4a / call.mp4   the whole call: both voices (the customer mainly on the left, the agent mainly on the right), and
                        on a video call the agent's picture exactly as it was shown
  timeline.jsonl        what happened and when: what was heard and how long recognition took, how long the model took, its
                        raw output, blocked sentences, tools, idle prompts, errors (``t`` = seconds from call start).
                        ``utterance`` entries say where in the call each piece of the customer's speech is
  call.txt              the same conversation as readable text with the timings

The customer's own camera is never recorded: the agent tells them so. The agent also says at the start that the call is
recorded. Turn recording off with ``calling.record_calls: false`` in config.yaml.

While a call runs, the sound is kept in plain ``*.part`` files, so a crash loses nothing. Afterwards they are compressed
into the one file, the result is checked, and only then are the parts deleted.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Any, Optional

import numpy as np

from collector.audio import MIC_RATE, SPEAKER_RATE, resample

logger = logging.getLogger("collector.recorder")

BLEED = 0.35                # how much of each voice is also heard in the other ear: pleasant to listen to, still separable
_AUDIO_BITRATE = 64_000
_VIDEO_CRF = "28"


class CallRecorder:
    def __init__(self, base_dir: str | Path, call_id: str, customer: str = ""):
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        safe = "".join(c for c in customer if c.isalnum())[:20]
        self.dir = Path(base_dir) / f"{stamp}_{safe + '_' if safe else ''}{call_id}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self._utterances = 0
        self._closed = False
        self._timeline = (self.dir / "timeline.jsonl").open("a", encoding="utf-8")
        self._text = (self.dir / "call.txt").open("a", encoding="utf-8")
        self._customer = (self.dir / "customer.part").open("wb")
        self._agent = (self.dir / "agent.part").open("wb")
        self._customer_samples = 0
        self._segments: list[list[int]] = []      # where each piece of the agent's sound belongs: [start, file offset, samples]
        self._agent_next = 0                      # the first free sample after everything the agent has said
        self._agent_written = 0
        self._frames: "queue.Queue[Any]" = queue.Queue(maxsize=60)
        self._video: Optional[threading.Thread] = None
        self._finisher: Optional[threading.Thread] = None
        self.event("call_start", call_id=call_id, customer=customer)

    # -- helpers ----------------------------------------------------------------------

    def now(self) -> float:
        return round(time.monotonic() - self._t0, 2)

    def _now_sample(self) -> int:
        return int((time.monotonic() - self._t0) * SPEAKER_RATE)

    # -- audio ---------------------------------------------------------------------------

    def mic(self, pcm16: bytes) -> None:
        """A block from the microphone (16 kHz mono)."""
        if self._closed or not pcm16:
            return
        with self._lock:
            self._customer.write(pcm16)
            self._customer_samples += len(pcm16) // 2

    def agent_audio(self, pcm16: bytes) -> None:
        """Audio the agent plays (24 kHz mono), placed at the moment it is played."""
        if self._closed or not pcm16:
            return
        with self._lock:
            start, n = max(self._now_sample(), self._agent_next), len(pcm16) // 2
            self._agent.write(pcm16[: 2 * n])
            self._segments.append([start, self._agent_written, n])
            self._agent_written += n
            self._agent_next = start + n

    def agent_cut(self) -> None:
        """The customer interrupted: what had not been played yet was never heard, so it is not in the recording."""
        with self._lock:
            now = self._now_sample()
            for seg in self._segments:
                seg[2] = max(0, min(seg[2], now - seg[0]))
            self._agent_next = min(self._agent_next, now)

    def utterance(self, pcm16: bytes) -> str:
        """Note where in the call this piece of speech is. Returns its name."""
        self._utterances += 1
        name = f"utt_{self._utterances:02d}"
        end = self._customer_samples / MIC_RATE
        self.event("utterance", name=name, start=round(max(0.0, end - len(pcm16) / 2 / MIC_RATE), 2), end=round(end, 2))
        return name

    # -- the agent's picture (video calls) -----------------------------------------------------

    def frame(self, image: Any) -> None:
        """One picture as it was shown (a PIL image). Never blocks: if the disk is slow a frame is dropped."""
        if self._closed:
            return
        if self._video is None:
            self._video = threading.Thread(target=self._encode, args=(image.size,), daemon=True)
            self._video.start()
        try:
            self._frames.put_nowait((time.monotonic() - self._t0, image))
        except queue.Full:
            pass

    def _encode(self, size: tuple[int, int]) -> None:
        import av

        try:
            with av.open(str(self.dir / "video.part"), "w", format="matroska") as out:
                stream = out.add_stream("libx264", rate=25, options={"crf": _VIDEO_CRF, "preset": "veryfast", "g": "100", "bf": "0"})
                stream.width, stream.height, stream.pix_fmt = size[0], size[1], "yuv420p"
                stream.time_base = stream.codec_context.time_base = Fraction(1, 1000)
                last = -1
                while (item := self._frames.get()) is not None:
                    pts = max(last + 1, int(item[0] * 1000))
                    last = pts
                    frame = av.VideoFrame.from_image(item[1])
                    frame.pts, frame.time_base = pts, Fraction(1, 1000)
                    out.mux(stream.encode(frame))
                out.mux(stream.encode(None))
        except Exception:
            logger.exception("The video part of the recording failed; the sound is kept")

    # -- what happened ---------------------------------------------------------------------

    def event(self, kind: str, **data: Any) -> None:
        if self._closed:
            return
        record = {"t": self.now(), "kind": kind, **data}
        with self._lock:
            self._timeline.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
            self._timeline.flush()

    def line(self, who: str, text: str, note: str = "") -> None:
        """A line of the readable transcript."""
        if self._closed:
            return
        with self._lock:
            self._text.write(f"[{self.now():7.1f}s] {who}: {text}{('   <' + note + '>') if note else ''}\n")
            self._text.flush()

    def close(self, summary: Optional[dict[str, Any]] = None) -> None:
        """End the recording. Compressing it happens in the background; wait() waits for it."""
        if self._closed:
            return
        if summary:
            self.event("call_end", **summary)
        with self._lock:
            self._closed = True
            for handle in (self._customer, self._agent, self._timeline, self._text):
                try:
                    handle.close()
                except Exception:
                    pass
        self._finisher = threading.Thread(target=self._finish)          # not a daemon: closing the app must not cut it off
        self._finisher.start()

    def wait(self, timeout: Optional[float] = None) -> None:
        if self._finisher is not None:
            self._finisher.join(timeout)

    # -- one compressed file -----------------------------------------------------------------

    def _finish(self) -> None:
        if self._video is not None:
            self._frames.put(None)
            self._video.join(60)
        try:
            path = compress(self.dir, self._segments)
            logger.info("Recording saved: %s (%.0f KB)", path, path.stat().st_size / 1024)
        except Exception:
            logger.exception("Could not compress the recording; its parts are kept in %s", self.dir)


def _stereo(folder: Path, segments: list[list[int]]) -> np.ndarray:
    customer = np.frombuffer((folder / "customer.part").read_bytes(), "<i2").astype(np.float32) / 32768
    customer = resample(customer, MIC_RATE, SPEAKER_RATE) if customer.size else customer
    said = np.frombuffer((folder / "agent.part").read_bytes(), "<i2").astype(np.float32) / 32768
    total = max([customer.size, *(s + n for s, _o, n in segments)] or [0])
    agent = np.zeros(total, np.float32)
    for start, offset, n in segments:
        agent[start: start + n] = said[offset: offset + n]
    customer = np.pad(customer, (0, total - customer.size))
    return np.clip(np.stack([customer + BLEED * agent, agent + BLEED * customer]) / (1 + BLEED), -1, 1)


def compress(folder: Path, segments: list[list[int]]) -> Path:
    """Turn the parts into call.mp4 / call.m4a. The parts are deleted only once the result has been read back."""
    import av

    sound = _stereo(folder, segments)
    video_part = folder / "video.part"
    has_video = video_part.exists() and video_part.stat().st_size > 1000
    final = folder / ("call.mp4" if has_video else "call.m4a")
    temp = folder / "finished.part"
    with av.open(str(temp), "w", format="mp4", options={"movflags": "faststart"}) as out:
        source = av.open(str(video_part)) if has_video else None
        video = out.add_stream_from_template(source.streams.video[0]) if source else None
        audio = out.add_stream("aac", rate=SPEAKER_RATE, layout="stereo")
        audio.bit_rate = _AUDIO_BITRATE
        if source is not None and video is not None:
            for packet in source.demux(video=0):
                if packet.pts is not None:                          # (the last, empty packet has none)
                    packet.stream = video
                    out.mux(packet)
        step = 1024
        if sound.shape[1] % step or not sound.shape[1]:
            sound = np.pad(sound, ((0, 0), (0, step - sound.shape[1] % step)))
        for k in range(0, sound.shape[1], step):
            frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(sound[:, k: k + step]), format="fltp", layout="stereo")
            frame.sample_rate, frame.pts, frame.time_base = SPEAKER_RATE, k, Fraction(1, SPEAKER_RATE)
            out.mux(audio.encode(frame))
        out.mux(audio.encode(None))
        if source is not None:
            source.close()
    check(temp, sound.shape[1] / SPEAKER_RATE, has_video)
    temp.replace(final)
    for name in ("customer.part", "agent.part", "video.part"):
        (folder / name).unlink(missing_ok=True)
    return final


def check(path: Path, seconds: float, has_video: bool) -> None:
    """Read the finished file back before anything is deleted."""
    import av

    with av.open(str(path)) as f:
        got = sum(frame.samples for frame in f.decode(audio=0)) / SPEAKER_RATE
    if abs(got - seconds) > 0.5:
        raise ValueError(f"the compressed sound is {got:.1f}s, expected {seconds:.1f}s")
    if has_video:
        with av.open(str(path)) as f:
            if sum(1 for _ in f.decode(video=0)) == 0:
                raise ValueError("the compressed video has no pictures")


def read_voices(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(customer, agent) at 24 kHz from a finished recording, taking out what each ear hears of the other voice."""
    import av

    with av.open(str(path)) as f:
        parts = [frame.to_ndarray() for frame in f.decode(audio=0)]
    left, right = np.concatenate(parts, axis=1) * (1 + BLEED) if parts else np.zeros((2, 0), np.float32)
    det = 1 - BLEED * BLEED
    return (left - BLEED * right) / det, (right - BLEED * left) / det
