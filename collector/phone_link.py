"""Join a demo call from your own mobile phone, as the customer, over the home Wi-Fi.

  phone microphone  -> speech recognition, exactly like the PC microphone (16 kHz, 20 ms blocks)
  phone camera      -> the same camera cues as the PC camera (only when the person on the phone switches it on)
  agent's voice     -> the phone's speaker, paced like a sound card, so barge-in can drop what is not yet played
  agent's picture   -> the phone's screen, with its AI label, as JPEG frames

The app serves one page over HTTPS on this PC's Wi-Fi address (phone browsers only allow the camera and microphone on HTTPS
pages), with a certificate made here (lan_cert.py). The link carries a random code, so only someone who has it can join, and
only one phone at a time. Nothing seen by the camera is recorded or saved: frames are looked at in memory by the video
helper and dropped, as with the PC camera.

Wire format, both ways: one message = 1 kind byte + payload.
  kind 1  audio    phone -> app: PCM16 mono at the rate in "hello"     app -> phone: PCM16 mono 24 kHz
  kind 2  jpeg     phone -> app: a camera frame                         app -> phone: the agent's picture
  kind 3  json     phone -> app: hello {rate} | accept | decline | hangup | mute {on} | camera {on} | ping
                   app -> phone: state {...} | status {state} | clear | camera {on} | ended {text} | replaced
Over a WebSocket (wss://<ip>:<port>/ws/<code>) each message is one binary frame. If the browser will not open a WebSocket
to a self-signed address (some iPhones), the page falls back to HTTPS requests (POST /io/<code>) whose bodies are messages,
each preceded by its uint32 little-endian length.
"""

from __future__ import annotations

import asyncio
import base64
import collections
import hashlib
import json
import logging
import os
import re
import secrets
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from collector.audio import SPEAKER_RATE
from collector.whatsapp_link import Blocks, to_16k_mono

logger = logging.getLogger("collector.phone")

AUDIO, JPEG, JSON = 1, 2, 3
DEFAULT_PORT = 8443
RULE_NAME = "Collections Agent phone link"
PHONE_BUFFER_S = 0.15            # the page plays this far behind what it receives (keep equal to JITTER in the page)
TICK_S = 0.02
POLL_WAIT_S = 0.25
POLL_GONE_S = 5.0
MAX_MESSAGE = 4 << 20
_WS_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


# -- this PC on the Wi-Fi ---------------------------------------------------------------------------------------------------

def _private(ip: str) -> bool:
    a, b = (int(x) for x in ip.split(".")[:2])
    return a == 10 or (a == 172 and 16 <= b <= 31) or (a == 192 and b == 168)


def lan_ip() -> str:
    """The address the phone can reach this PC on. Asking the system which way out it would use sends nothing."""
    found: list[str] = []
    for probe in ("192.168.0.1", "10.0.0.1", "172.16.0.1", "8.8.8.8"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 9))
                found.append(s.getsockname()[0])
        except OSError:
            continue
    try:
        found += socket.gethostbyname_ex(socket.gethostname())[2]
    except OSError:
        pass
    usable = [ip for ip in found if not ip.startswith(("127.", "169.254.", "0."))]
    for ip in usable:
        if _private(ip) and not ip.startswith("100."):
            return ip
    return usable[0] if usable else "127.0.0.1"


# -- messages -----------------------------------------------------------------------------------------------------------------

def message(kind: int, payload: bytes) -> bytes:
    return bytes([kind]) + payload


def json_message(obj: dict[str, Any]) -> bytes:
    return message(JSON, json.dumps(obj).encode())


def pack_batch(messages: list[bytes]) -> bytes:
    return b"".join(struct.pack("<I", len(m)) + m for m in messages)


def unpack_batch(data: bytes) -> list[bytes]:
    out, k = [], 0
    while k + 4 <= len(data):
        (n,) = struct.unpack_from("<I", data, k)
        if n > MAX_MESSAGE or k + 4 + n > len(data):
            break
        out.append(data[k + 4:k + 4 + n])
        k += 4 + n
    return out


# -- WebSocket (RFC 6455), the server side only -------------------------------------------------------------------------------

def ws_accept(key: str) -> str:
    return base64.b64encode(hashlib.sha1((key.strip() + _WS_GUID).encode()).digest()).decode()


def ws_frame(opcode: int, payload: bytes = b"", mask: Optional[bytes] = None) -> bytes:
    """One unfragmented frame. Servers do not mask; `mask` is there for test clients."""
    n = len(payload)
    head = bytes([0x80 | opcode])
    bit = 0x80 if mask else 0
    if n < 126:
        head += bytes([bit | n])
    elif n < 1 << 16:
        head += bytes([bit | 126]) + struct.pack(">H", n)
    else:
        head += bytes([bit | 127]) + struct.pack(">Q", n)
    if mask:
        return head + mask + _unmask(payload, mask)
    return head + payload


def _unmask(data: bytes, mask: bytes) -> bytes:
    if not data:
        return data
    n = len(data)
    key = (mask * (n // 4 + 1))[:n]
    return (int.from_bytes(data, "little") ^ int.from_bytes(key, "little")).to_bytes(n, "little")


async def ws_read(reader: asyncio.StreamReader) -> tuple[int, bytes]:
    """One frame: (opcode, payload), unmasked."""
    b0, b1 = await reader.readexactly(2)
    n = b1 & 0x7F
    if n == 126:
        (n,) = struct.unpack(">H", await reader.readexactly(2))
    elif n == 127:
        (n,) = struct.unpack(">Q", await reader.readexactly(8))
    if n > MAX_MESSAGE:
        raise ValueError("message too large")
    mask = await reader.readexactly(4) if b1 & 0x80 else b""
    data = await reader.readexactly(n)
    return (b0 & 0x80) | (b0 & 0x0F), _unmask(data, mask) if mask else data


async def ws_message(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> tuple[int, bytes]:
    """The next whole message (1 text, 2 binary, 8 close). Pings are answered and fragments joined here."""
    parts: list[bytes] = []
    first = 0
    while True:
        head, data = await ws_read(reader)
        fin, op = head & 0x80, head & 0x0F
        if op == 9:
            writer.write(ws_frame(10, data))
            continue
        if op == 10:
            continue
        if op == 8:
            return 8, data
        if op in (1, 2):
            first, parts = op, [data]
        elif op == 0:
            parts.append(data)
        if fin:
            return first, b"".join(parts)


# -- the server -----------------------------------------------------------------------------------------------------------------

class _Peer:
    """One phone, on the server's own event loop."""

    def __init__(self, kind: str, sid: str = ""):
        self.kind, self.sid = kind, sid
        self.out: collections.deque[bytes] = collections.deque()
        self.frame: Optional[bytes] = None
        self.wake = asyncio.Event()
        self.closed = False
        self.rate = 48000
        self.info = ""
        self.seen = time.monotonic()

    def take(self) -> list[bytes]:
        msgs = list(self.out)
        self.out.clear()
        if self.frame is not None:
            msgs.append(self.frame)
            self.frame = None
        return msgs


def describe_device(user_agent: str) -> str:
    ua = user_agent.lower()
    device = "iPhone" if "iphone" in ua else "iPad" if "ipad" in ua else "Android phone" if "android" in ua else "browser"
    browser = ("Firefox" if "firefox" in ua or "fxios" in ua else "Edge" if "edg" in ua else "Samsung Internet" if "samsungbrowser" in ua
               else "Chrome" if "chrome" in ua or "crios" in ua else "Safari" if "safari" in ua else "")
    return f"{device}, {browser}" if browser else device


class PhoneLink:
    """The HTTPS + WebSocket server for the phone. Runs on its own thread; every public method is thread-safe.

    `listener(kind, value)` is told: connected {info} | disconnected | accept | decline | hangup | mute {on} | camera {on}.
    `audio_in(pcm16, rate)` and `frame_in(jpeg)` get what the phone sends (set them to None to drop it)."""

    def __init__(self, folder: Path, port: int = DEFAULT_PORT, host: str = "0.0.0.0", ip: Optional[str] = None,
                 code: Optional[str] = None):
        self.folder, self.port, self.host = folder, port, host
        self.ip = ip or lan_ip()
        self.code = code or self._saved_code()
        self.public_url = ""                     # set while Tailscale Funnel serves this link on the internet
        self.admin: Any = None                   # the control panel (admin_panel.AdminPanel), served under /admin/<its code>
        self.camera_recorded = False             # calling.record_customer_camera: the page must then say so
        self.listener: Callable[[str, Any], None] = lambda kind, value: None
        self.audio_in: Optional[Callable[[bytes, int], None]] = None
        self.frame_in: Optional[Callable[[bytes], None]] = None
        self.state: dict[str, Any] = {"phase": "idle"}
        self._peer: Optional[_Peer] = None
        self._polls: dict[str, _Peer] = {}
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._server: Optional[asyncio.base_events.Server] = None
        self._thread: Optional[threading.Thread] = None

    # -- life cycle ---------------------------------------------------------------------------------------------------------

    def _saved_code(self) -> str:
        """Kept between runs, so a bookmark on the phone keeps working."""
        path = self.folder / "code.txt"
        try:
            code = path.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[A-Za-z0-9_-]{8,64}", code):
                return code
        except OSError:
            pass
        code = secrets.token_urlsafe(6)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            path.write_text(code, encoding="utf-8")
        except OSError:
            pass
        return code

    @property
    def url(self) -> str:
        return f"https://{self.ip}:{self.port}/join/{self.code}"

    @property
    def admin_url(self) -> str:
        """The control panel's short link (it asks for the password), on the same address as the phone link."""
        if self.admin is None:
            return ""
        return self.share_url.rsplit("/join/", 1)[0] + "/admin"

    @property
    def share_url(self) -> str:
        """The link to give the phone: the public (Tailscale Funnel) one when it is on, else the home-network one."""
        return self.public_url or self.url

    def ensure_strong_code(self) -> None:
        """On the public internet the code in the link is the only lock (and whoever has it can make the agent call),
        so it must be long enough that nobody can guess it: 128 bits instead of the 48 that are fine at home."""
        if len(self.code) >= 22:
            return
        self.code = secrets.token_urlsafe(16)
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "code.txt").write_text(self.code, encoding="utf-8")
        except OSError:
            pass

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def connected(self) -> bool:
        return self._peer is not None

    @property
    def device(self) -> str:
        peer = self._peer
        return peer.info if peer is not None else ""

    def ssl_context(self) -> ssl.SSLContext:
        from collector.lan_cert import ensure_certificate

        cert, key = ensure_certificate(self.folder, self.ip)
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cert, key)
        return ctx

    def start(self, tries: int = 10) -> str:
        """Start serving; returns the link. Tries the next ports if this one is taken."""
        if self.running:
            return self.url
        ctx = self.ssl_context()
        self._loop = asyncio.new_event_loop()
        self._loop.set_exception_handler(self._quiet)
        self._thread = threading.Thread(target=self._loop.run_forever, name="phone-link", daemon=True)
        self._thread.start()
        error: Optional[Exception] = None
        for port in range(self.port, self.port + tries):
            try:
                self._server = asyncio.run_coroutine_threadsafe(
                    asyncio.start_server(self._handle, self.host, port, ssl=ctx, ssl_handshake_timeout=15), self._loop).result(10)
                self.port = self._server.sockets[0].getsockname()[1] if port == 0 else port
                asyncio.run_coroutine_threadsafe(self._expire_polls(), self._loop)
                logger.info("Phone link: %s", self.url)
                return self.url
            except OSError as exc:
                error = exc
        self.stop()
        raise OSError(f"Could not open a port for the phone link: {error}")

    def stop(self) -> None:
        loop, server, self._server = self._loop, self._server, None
        if loop is None:
            return

        async def close() -> None:
            if server is not None:
                server.close()
            for peer in [self._peer, *self._polls.values()]:
                if peer is not None:
                    peer.closed = True
                    peer.wake.set()
            self._peer, self._polls = None, {}
            await asyncio.sleep(0.05)

        try:
            asyncio.run_coroutine_threadsafe(close(), loop).result(3)
        except Exception:
            pass
        loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(3)
        self._loop = self._thread = None

    @staticmethod
    def _quiet(loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        """A phone that has not accepted the certificate yet drops the connection: not worth an error in the log."""
        logger.debug("Phone link: %s", context.get("message"), exc_info=context.get("exception"))

    # -- sending (any thread) --------------------------------------------------------------------------------------------------

    def _call(self, fn: Callable[..., None], *args: Any) -> None:
        loop = self._loop
        if loop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(fn, *args)
            except RuntimeError:
                pass

    def send_json(self, obj: dict[str, Any]) -> None:
        self._call(self._push, json_message(obj))

    def send_audio(self, pcm: bytes) -> None:
        self._call(self._push, message(AUDIO, pcm))

    def send_frame(self, jpeg: bytes) -> None:
        """Only the newest picture is kept: a slow phone skips pictures, never falls behind."""
        self._call(self._push_frame, message(JPEG, jpeg))

    def clear_audio(self) -> None:
        """Barge-in: forget the agent's sound not yet sent, and tell the phone to drop what it holds."""
        self._call(self._clear)

    def set_state(self, **changes: Any) -> None:
        self._call(self._set_state, changes)

    # -- on the server's loop ----------------------------------------------------------------------------------------------------

    def _push(self, msg: bytes) -> None:
        peer = self._peer
        if peer is not None:
            peer.out.append(msg)
            peer.wake.set()

    def _push_frame(self, msg: bytes) -> None:
        peer = self._peer
        if peer is not None:
            peer.frame = msg
            peer.wake.set()

    def _clear(self) -> None:
        peer = self._peer
        if peer is not None:
            peer.out = collections.deque(m for m in peer.out if m[0] != AUDIO)
            peer.out.append(json_message({"type": "clear"}))
            peer.wake.set()

    def _set_state(self, changes: dict[str, Any]) -> None:
        self.state.update(changes)
        self._push(json_message({"type": "state", **self.state}))

    def _adopt(self, peer: _Peer) -> None:
        old, self._peer = self._peer, peer
        if old is not None:
            old.out.append(json_message({"type": "replaced"}))
            old.closed = True
            old.wake.set()
        peer.out.append(json_message({"type": "state", **self.state}))
        peer.wake.set()

    def _drop(self, peer: _Peer) -> None:
        peer.closed = True
        peer.wake.set()
        if peer.sid:
            self._polls.pop(peer.sid, None)
        if self._peer is peer:
            self._peer = None
            self._tell("disconnected", None)

    def _tell(self, kind: str, value: Any) -> None:
        try:
            self.listener(kind, value)
        except Exception:
            logger.exception("Phone link: handling %s failed", kind)

    def _incoming(self, peer: _Peer, msg: bytes) -> None:
        peer.seen = time.monotonic()
        if peer is not self._peer or not msg:
            return
        kind, payload = msg[0], msg[1:]
        try:
            if kind == AUDIO:
                sink = self.audio_in
                if sink is not None and len(payload) >= 2:
                    sink(payload[: len(payload) // 2 * 2], peer.rate)
            elif kind == JPEG:
                sink2 = self.frame_in
                if sink2 is not None and payload[:2] == b"\xff\xd8":
                    sink2(payload)
            elif kind == JSON:
                obj = json.loads(payload.decode("utf-8"))
                kind_name = str(obj.get("type", ""))
                if kind_name == "hello":
                    peer.rate = max(8000, min(192000, int(obj.get("rate") or 48000)))
                    first = not peer.info
                    peer.info = describe_device(str(obj.get("ua", "")))
                    if first:
                        logger.info("Phone joined: %s, microphone at %d Hz", peer.info, peer.rate)
                        self._tell("connected", {"info": peer.info})
                elif kind_name in ("accept", "decline", "hangup", "mute", "camera", "call_me"):
                    self._tell(kind_name, obj)
        except Exception:
            logger.exception("Phone link: a message from the phone could not be handled")

    async def _expire_polls(self) -> None:
        while True:
            await asyncio.sleep(1.0)
            now = time.monotonic()
            for peer in list(self._polls.values()):
                if now - peer.seen > POLL_GONE_S:
                    self._drop(peer)

    # -- HTTP -----------------------------------------------------------------------------------------------------------------------

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                try:
                    head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 60)
                except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, asyncio.TimeoutError):
                    return
                lines = head.decode("latin-1").split("\r\n")
                parts = lines[0].split(" ")
                if len(parts) < 3:
                    return
                method, path = parts[0], parts[1].split("?", 1)[0]
                headers = {}
                for line in lines[1:]:
                    if ":" in line:
                        k, v = line.split(":", 1)
                        headers[k.strip().lower()] = v.strip()
                length = int(headers.get("content-length") or 0)
                if length > MAX_MESSAGE * 4:
                    await self._respond(writer, 413, b"too large")
                    return
                body = await reader.readexactly(length) if length else b""
                keep = await self._route(method, path, headers, body, reader, writer)
                if not keep or headers.get("connection", "").lower() == "close":
                    return
        except (ConnectionError, OSError, asyncio.IncompleteReadError, ssl.SSLError):
            return
        except Exception:
            logger.exception("Phone link: a request failed")
        finally:
            try:
                writer.close()
            except Exception:
                pass

    def _code_ok(self, given: str) -> bool:
        return secrets.compare_digest(given.encode(), self.code.encode())

    async def _route(self, method: str, path: str, headers: dict[str, str], body: bytes,
                     reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> bool:
        m = re.fullmatch(r"/(join|ws|io)/([A-Za-z0-9_-]+)(/capture\.js)?", path)
        if m and self._code_ok(m.group(2)):
            what, extra = m.group(1), m.group(3)
            if what == "join" and method == "GET":
                if extra:
                    await self._respond(writer, 200, CAPTURE_JS.encode(), "text/javascript; charset=utf-8")
                else:
                    page = (JOIN_HTML.replace("__CAMERA_NOTE__", "Your camera is recorded with the call (for checking)."
                                              if self.camera_recorded else "Nothing your camera sees is recorded or saved.")
                            .replace("__CAMERA_RECORDED__", "true" if self.camera_recorded else "false"))
                    await self._respond(writer, 200, page.encode(), "text/html; charset=utf-8")
                return True
            if what == "ws" and method == "GET" and "websocket" in headers.get("upgrade", "").lower():
                await self._websocket(headers, reader, writer)
                return False
            if what == "io" and method == "POST":
                await self._poll(headers, body, writer)
                return True
        if (path == "/admin" or path.startswith("/admin/")) and self.admin is not None:   # the control panel (own lock)
            return await self.admin.route(method, path, body, self._respond, writer, headers)
        if path == "/favicon.ico":
            await self._respond(writer, 204, b"")
            return True
        if path in ("/", "/join"):
            await self._respond(writer, 200, LOST_HTML.encode(), "text/html; charset=utf-8")
            return True
        await self._respond(writer, 404, b"Not found. Use the whole link shown in the app.", "text/plain; charset=utf-8")
        return True

    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, body: bytes, kind: str = "application/octet-stream",
                       extra: str = "") -> None:
        reason = {200: "OK", 204: "No Content", 303: "See Other", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
                  409: "Conflict", 413: "Payload Too Large", 429: "Too Many Requests", 500: "Internal Server Error"}.get(status, "OK")
        head = (f"HTTP/1.1 {status} {reason}\r\nContent-Type: {kind}\r\nContent-Length: {len(body)}\r\n{extra}"
                "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n"
                "Permissions-Policy: camera=(self), microphone=(self)\r\n\r\n")
        writer.write(head.encode() + body)
        await writer.drain()

    async def _websocket(self, headers: dict[str, str], reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        key = headers.get("sec-websocket-key", "")
        writer.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                      f"Sec-WebSocket-Accept: {ws_accept(key)}\r\n\r\n").encode())
        await writer.drain()
        peer = _Peer("ws")
        self._adopt(peer)
        sender = asyncio.create_task(self._ws_sender(peer, writer))
        try:
            while not peer.closed:
                op, data = await ws_message(reader, writer)
                if op == 8:
                    break
                self._incoming(peer, data if op == 2 else message(JSON, data))
        except (asyncio.IncompleteReadError, ConnectionError, OSError, ValueError, ssl.SSLError):
            pass
        finally:
            self._drop(peer)
            await asyncio.sleep(0.05)
            sender.cancel()

    @staticmethod
    async def _ws_sender(peer: _Peer, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                await peer.wake.wait()
                peer.wake.clear()
                for msg in peer.take():
                    writer.write(ws_frame(2, msg))
                if peer.closed:
                    writer.write(ws_frame(8, struct.pack(">H", 1000)))
                    await writer.drain()
                    writer.close()
                    return
                await writer.drain()
        except (ConnectionError, OSError, asyncio.CancelledError):
            return

    async def _poll(self, headers: dict[str, str], body: bytes, writer: asyncio.StreamWriter) -> None:
        sid = headers.get("x-sid", "")[:64]
        if not sid:
            await self._respond(writer, 404, b"")
            return
        peer = self._polls.get(sid)
        if peer is None:
            peer = self._polls[sid] = _Peer("poll", sid)
            self._adopt(peer)
        if peer is not self._peer:
            await self._respond(writer, 409, pack_batch(peer.take()))
            return
        msgs = unpack_batch(body)
        for msg in msgs:
            self._incoming(peer, msg)
        peer.seen = time.monotonic()
        if not peer.out and peer.frame is None:
            peer.wake.clear()
            try:
                await asyncio.wait_for(peer.wake.wait(), 0.05 if msgs else POLL_WAIT_S)
            except asyncio.TimeoutError:
                pass
        await self._respond(writer, 200, pack_batch(peer.take()))


# -- the call engine's speakers and microphone, on the phone ------------------------------------------------------------------

class PhoneAudio:
    """Stands in for AudioIO. The agent's sound is sent at the pace a sound card would play it, so that the speaking
    picture can follow it and an interruption drops whatever has not been sent yet."""

    def __init__(self, link: PhoneLink, clock: Callable[[], float] = time.monotonic):
        self.link = link
        self._clock = clock
        self._lock = threading.Lock()
        self._buf = bytearray()
        self._played = 0
        self._queued = 0
        self._t0: Optional[float] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._blocks: Optional[Blocks] = None
        self._on_block: Optional[Callable[[bytes], None]] = None
        self.mic_level = 0.0
        self.out_level = 0.0

    # -- the agent's voice ---------------------------------------------------------------------------------------------------------

    def open_output(self, device: Optional[int] = None) -> None:
        if not self.link.connected:
            raise RuntimeError("no phone has joined: open the phone link on your phone first")
        if self._thread is None:
            self._t0 = self._clock()
            self._thread = threading.Thread(target=self._pace, name="phone-audio", daemon=True)
            self._thread.start()

    def _pace(self) -> None:
        while not self._stop.wait(TICK_S):
            self.tick()

    def tick(self) -> None:
        """Send what the 'sound card' would have played since the last tick."""
        if self._t0 is None:
            return
        target = int((self._clock() - self._t0) * SPEAKER_RATE)
        with self._lock:
            need = max(0, target - self._played)
            chunk = bytes(self._buf[: need * 2])
            del self._buf[: need * 2]
            self._played = max(self._played, target)
            if chunk:
                self.link.send_audio(chunk)
        if chunk:
            samples = np.frombuffer(chunk, "<i2").astype(np.float32) / 32768
            self.out_level = float(np.sqrt(np.mean(samples * samples)))
        else:
            self.out_level = 0.0

    def play(self, pcm: bytes) -> int:
        if len(pcm) % 2:
            pcm = pcm[:-1]
        with self._lock:
            if not self._buf:
                self._queued = self._played
            start = self._queued
            self._buf.extend(pcm)
            self._queued += len(pcm) // 2
            return start

    def played_samples(self) -> int:
        """Where the phone's speaker is: sent minus the page's own buffer and a little for the Wi-Fi."""
        with self._lock:
            return self._played - int((PHONE_BUFFER_S + 0.03) * SPEAKER_RATE)

    def clear(self) -> None:
        with self._lock:
            self._buf.clear()
            self.link.clear_audio()

    def buffered_seconds(self) -> float:
        with self._lock:
            return len(self._buf) / 2 / SPEAKER_RATE

    def set_ringing(self, on: bool) -> None:
        self.link.set_state(ringing=bool(on))      # the phone rings itself and shows Accept / Decline

    # -- the customer's voice ---------------------------------------------------------------------------------------------------

    def open_input(self, on_block: Callable[[bytes], None], device: Optional[int] = None) -> None:
        self._on_block = on_block
        self._blocks = Blocks(self._deliver)
        self.link.audio_in = self.feed

    def feed(self, pcm: bytes, rate: int) -> None:
        blocks = self._blocks
        if blocks is not None:
            blocks.add(to_16k_mono(pcm, rate, 1))

    def _deliver(self, block: bytes) -> None:
        samples = np.frombuffer(block, "<i2").astype(np.float32) / 32768
        self.mic_level = float(np.sqrt(np.mean(samples * samples)))
        if self._on_block is not None:
            self._on_block(block)

    def close(self) -> None:
        self._stop.set()
        if self.link.audio_in == self.feed:
            self.link.audio_in = None
        self._blocks = self._on_block = None
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(1)
        self._thread = None
        with self._lock:
            self._buf.clear()
        self.mic_level = self.out_level = 0.0


# -- Windows Firewall: look, never change ---------------------------------------------------------------------------------------

def allow_command(port: int) -> str:
    return (f'netsh advfirewall firewall add rule name="{RULE_NAME}" dir=in action=allow protocol=TCP '
            f"localport={port} profile=private")


def _run(args: list[str]) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    out = subprocess.run(args, capture_output=True, timeout=20, creationflags=flags)
    for enc in ("utf-8", "mbcs", "latin-1"):
        try:
            return out.stdout.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return ""


def _ports_match(spec: str, port: int) -> bool:
    spec = spec.strip().lower()
    if spec in ("any", ""):
        return True
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, _, hi = part.partition("-")
            if lo.isdigit() and hi.isdigit() and int(lo) <= port <= int(hi):
                return True
        elif part.isdigit() and int(part) == port:
            return True
    return False


def parse_rules(text: str) -> list[dict[str, str]]:
    rules, cur = [], {}
    for line in text.splitlines():
        if line.startswith("Rule Name:"):
            if cur:
                rules.append(cur)
            cur = {}
        m = re.match(r"^([A-Za-z][A-Za-z ]*?):\s+(.*)$", line)
        if m:
            cur[m.group(1).strip().lower()] = m.group(2).strip()
    if cur:
        rules.append(cur)
    return rules


def firewall_verdict(state_text: str, rules_text: str, port: int, programs: list[str]) -> tuple[str, list[str]]:
    """('off' | 'allowed' | 'blocked' | 'ask', names of rules that block). From netsh's English output; anything it cannot
    read comes out as 'ask', which only leads to advice."""
    profiles = re.findall(r"^(\w+) Profile Settings", state_text, re.M)
    states = re.findall(r"^State\s+(ON|OFF)", state_text, re.M)
    if states and all(s == "OFF" for s in states):
        return "off", []
    progs = {os.path.normcase(os.path.abspath(p)) for p in programs if p}
    allowed, blocking = False, []
    for rule in parse_rules(rules_text):
        if rule.get("enabled", "").lower() != "yes" or rule.get("direction", "").lower() != "in":
            continue
        rule_profiles = rule.get("profiles", "any").lower()
        if rule_profiles != "any" and profiles and not any(p.lower() in rule_profiles for p in profiles):
            continue
        if rule.get("protocol", "any").lower() not in ("any", "tcp"):
            continue
        program = rule.get("program", "any")
        prog_ok = program.lower() == "any" or os.path.normcase(os.path.abspath(os.path.expandvars(program))) in progs
        if not prog_ok or not _ports_match(rule.get("localport", "any"), port):
            continue
        if program.lower() == "any" and rule.get("localport", "any").lower() == "any":
            continue                     # rules for other things (services, apps, VPNs) that only look open-ended here
        if rule.get("action", "").lower() == "block":
            blocking.append(rule.get("rule name", ""))
        elif rule.get("action", "").lower() == "allow":
            allowed = True
    if blocking:
        return "blocked", blocking
    return ("allowed" if allowed else "ask"), []


def firewall_advice(port: int) -> str:
    """What to tell the owner about Windows Firewall, or "" when the phone should get through. Never changes anything."""
    if sys.platform != "win32":
        return ""
    programs = [sys.executable, getattr(sys, "_base_executable", "")]
    programs += [p.replace("pythonw.exe", "python.exe") for p in programs] + [p.replace("python.exe", "pythonw.exe") for p in programs]
    try:
        verdict, blocking = firewall_verdict(_run(["netsh", "advfirewall", "show", "currentprofile"]),
                                             _run(["netsh", "advfirewall", "firewall", "show", "rule", "name=all", "dir=in", "verbose"]),
                                             port, programs)
    except Exception as exc:
        logger.info("Could not read the firewall rules: %s", exc)
        verdict, blocking = "ask", []
    command = allow_command(port)
    if verdict in ("off", "allowed"):
        return ""
    if verdict == "blocked":
        names = ", ".join(sorted(set(blocking)))[:200]
        return (f"Windows Firewall blocks this program (rule: {names}), so the phone cannot connect. In Windows Security > "
                f"Firewall > Allow an app, tick Python for Private networks, or in an administrator terminal run:\n"
                + "\n".join(f'netsh advfirewall firewall set rule name="{n}" dir=in new action=allow' for n in sorted(set(blocking))))
    return ("Windows may ask whether Python may use the network: choose Allow (Private networks). If it does not ask and the "
            f"phone cannot open the page, run this once in an administrator terminal:\n{command}")


def qr_picture(text: str, box: int = 6) -> Any:
    """A QR code of the link as a PIL image, or None if the small `qrcode` package is not installed."""
    try:
        import qrcode
    except ImportError:
        return None
    qr = qrcode.QRCode(border=2, box_size=box, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(text)
    qr.make(fit=True)
    return qr.make_image(fill_color="black", back_color="white").get_image().convert("RGB")


# -- the page on the phone ------------------------------------------------------------------------------------------------------

LOST_HTML = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Demo call</title><body style="font:16px system-ui;background:#0b1016;color:#e8eef5;padding:24px">
<h2>Use the whole link</h2><p>Open the full link shown in the app on the PC (it ends in a short code), or scan its QR code.</p>"""

CAPTURE_JS = """
class Capture extends AudioWorkletProcessor {
  process(inputs) { const ch = inputs[0] && inputs[0][0]; if (ch) this.port.postMessage(ch.slice(0)); return true; }
}
registerProcessor('capture', Capture);
"""

JOIN_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover,user-scalable=no">
<meta name="theme-color" content="#0b1016"><title>Demo video call</title>
<style>
:root{--bg:#0b1016;--card:#151d27;--text:#e8eef5;--muted:#8b98a8;--good:#3ddc97;--bad:#e5484d;--accent:#4cc2ff}
*{box-sizing:border-box}html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font:16px system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
.screen{position:fixed;inset:0;display:none;flex-direction:column}.screen.on{display:flex}
#join{align-items:center;justify-content:center;padding:28px;text-align:center;gap:14px}
#join h1{font-size:24px;margin:0}#join p{color:var(--muted);margin:0;max-width:420px;line-height:1.4}
button{font:inherit;border:0;border-radius:999px;padding:14px 22px;color:#04121a;background:var(--accent);font-weight:600}
button.ghost{background:#ffffff1f;color:var(--text)}button.red{background:var(--bad);color:#fff}button.green{background:var(--good)}
#stage{flex:1;position:relative;overflow:hidden;background:#000}
#agent{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;display:none}
#placeholder{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:12px}
#initial{width:120px;height:120px;border-radius:50%;background:#1d3b52;color:var(--accent);display:flex;align-items:center;justify-content:center;font-size:52px;font-weight:700}
#self{position:absolute;top:calc(12px + env(safe-area-inset-top));right:12px;width:28vw;max-width:150px;border-radius:12px;transform:scaleX(-1);display:none;background:#222;border:1px solid #ffffff33}
#status{position:absolute;left:0;right:0;top:calc(10px + env(safe-area-inset-top));text-align:center;font-size:14px;color:var(--text);text-shadow:0 1px 3px #000}
#status span{background:#000a;padding:5px 12px;border-radius:999px}
#bar{display:flex;gap:10px;justify-content:center;padding:14px 12px calc(14px + env(safe-area-inset-bottom));background:var(--card);flex-wrap:wrap}
#bar button{min-width:96px}
#ring{position:fixed;inset:0;background:#0b1016f2;display:none;flex-direction:column;align-items:center;justify-content:center;gap:16px;text-align:center;padding:24px}
#ring.on{display:flex}#ring .who{font-size:28px;font-weight:700}#ring .row{display:flex;gap:22px;margin-top:20px}
#ring .row button{min-width:120px;padding:16px}.pulse{animation:p 1s infinite alternate}@keyframes p{from{transform:scale(1)}to{transform:scale(1.08)}}
#note{color:var(--muted);font-size:13px}
</style></head><body>
<div id="join" class="screen on">
  <h1>Demo video call</h1>
  <p>You join as the customer. The agent is an AI. Your microphone is used for the call; your camera only if you switch it on.
     __CAMERA_NOTE__</p>
  <button id="joinBtn">Join with microphone</button>
  <p id="joinErr" style="color:#ff8a8a"></p>
</div>
<div id="call" class="screen">
  <div id="stage">
    <img id="agent" alt="The AI agent">
    <div id="placeholder"><div id="initial">AI</div><div id="agentName" style="font-size:20px;font-weight:600"></div><div id="note">Voice call</div></div>
    <video id="self" autoplay playsinline muted></video>
    <div id="status"><span id="statusText">Connecting…</span></div>
  </div>
  <div id="bar">
    <button id="callMeBtn" class="green" style="display:none">Call me now</button>
    <button id="muteBtn" class="ghost">Mute</button>
    <button id="camBtn" class="ghost">Camera on</button>
    <button id="hangBtn" class="red">Hang up</button>
  </div>
</div>
<div id="ring"><div style="color:var(--muted)">Incoming call</div><div id="ringInitial" class="pulse" style="width:110px;height:110px;border-radius:50%;background:#1d3b52;color:var(--accent);display:flex;align-items:center;justify-content:center;font-size:48px;font-weight:700">AI</div>
  <div class="who" id="ringWho">Agent</div><div id="ringCo" style="color:var(--muted)"></div>
  <div class="row"><button id="declineBtn" class="red">Decline</button><button id="acceptBtn" class="green">Accept</button></div></div>
<script>
"use strict";
const JITTER = 0.15, AGENT_RATE = 24000;
const code = location.pathname.split('/')[2] || '';
const CAMERA_RECORDED = __CAMERA_RECORDED__;
const $ = id => document.getElementById(id);
let ctx = null, micStream = null, camStream = null, ws = null, transport = '', sid = '', alive = true, replaced = false;
let muted = false, camOn = false, nextTime = 0, sources = [], outbox = [], ringNodes = null, lastFrame = 0, frameUrl = null;
let state = {phase: 'idle'}, callStatus = '', wakeLock = null;

function setStatus(t){ $('statusText').textContent = t; }
function msg(kind, payload){ const b = new Uint8Array(1 + payload.length); b[0] = kind; b.set(payload, 1); return b; }
function sendJson(o){ send(msg(3, new TextEncoder().encode(JSON.stringify(o)))); }
function send(m){
  if (transport === 'ws' && ws && ws.readyState === 1) { if (ws.bufferedAmount < 1500000) ws.send(m); }
  else if (transport === 'poll') { outbox.push(m); if (outbox.length > 400) outbox.splice(0, outbox.length - 400); }
}

async function join(){
  $('joinBtn').disabled = true; $('joinErr').textContent = '';
  try {
    if (!window.isSecureContext || !navigator.mediaDevices) throw new Error('This page must be opened over https (the link from the app).');
    ctx = new (window.AudioContext || window.webkitAudioContext)();
    await ctx.resume();
    micStream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
    await startCapture();
    try { wakeLock = await navigator.wakeLock.request('screen'); } catch (e) {}
    $('join').classList.remove('on'); $('call').classList.add('on');
    connect();
  } catch (e) {
    $('joinErr').textContent = 'Could not start: ' + (e && e.message || e) + '. Allow the microphone and try again.';
    $('joinBtn').disabled = false;
  }
}

async function startCapture(){
  const src = ctx.createMediaStreamSource(micStream);
  const sink = ctx.createGain(); sink.gain.value = 0; sink.connect(ctx.destination);
  let pending = [], count = 0;
  const chunk = Math.round(ctx.sampleRate * 0.04);
  const onSamples = f32 => {
    if (muted || state.phase !== 'in_call') { pending = []; count = 0; return; }
    pending.push(f32); count += f32.length;
    if (count < chunk) return;
    const out = new Int16Array(count); let k = 0;
    for (const p of pending) for (let i = 0; i < p.length; i++) { const v = Math.max(-1, Math.min(1, p[i])); out[k++] = v < 0 ? v * 32768 : v * 32767; }
    pending = []; count = 0;
    send(msg(1, new Uint8Array(out.buffer)));
  };
  if (ctx.audioWorklet && window.AudioWorkletNode) {
    try {
      await ctx.audioWorklet.addModule('/join/' + code + '/capture.js');
      const node = new AudioWorkletNode(ctx, 'capture');
      node.port.onmessage = e => onSamples(e.data);
      src.connect(node); node.connect(sink); return;
    } catch (e) { console.log('worklet failed, using script processor', e); }
  }
  const sp = ctx.createScriptProcessor(2048, 1, 1);
  sp.onaudioprocess = e => onSamples(new Float32Array(e.inputBuffer.getChannelData(0)));
  src.connect(sp); sp.connect(sink);
}

function connect(){
  if (!alive || replaced) return;
  setStatus('Connecting…');
  let opened = false;
  try { ws = new WebSocket('wss://' + location.host + '/ws/' + code); } catch (e) { ws = null; }
  if (!ws) { startPoll(); return; }
  ws.binaryType = 'arraybuffer';
  const giveUp = setTimeout(() => { if (!opened) { try { ws.close(); } catch (e) {} ws = null; startPoll(); } }, 4000);
  ws.onopen = () => { opened = true; clearTimeout(giveUp); transport = 'ws'; hello(); };
  ws.onmessage = e => handle(new Uint8Array(e.data));
  ws.onerror = () => {};
  ws.onclose = () => {
    clearTimeout(giveUp);
    if (!opened) { if (transport !== 'poll') startPoll(); return; }
    transport = ''; stopAudio();
    if (alive && !replaced) { setStatus('Reconnecting…'); setTimeout(connect, 1000); }
  };
}

function hello(){ sendJson({type: 'hello', rate: ctx.sampleRate, ua: navigator.userAgent.slice(0, 200)}); if (camOn) sendJson({type: 'camera', on: true}); }

async function startPoll(){
  if (transport === 'poll') return;
  transport = 'poll'; sid = Math.random().toString(36).slice(2) + Date.now().toString(36);
  hello();
  while (alive && !replaced && transport === 'poll') {
    const parts = outbox.splice(0); let size = 0; for (const p of parts) size += 4 + p.length;
    const body = new Uint8Array(size); const dv = new DataView(body.buffer); let k = 0;
    for (const p of parts) { dv.setUint32(k, p.length, true); body.set(p, k + 4); k += 4 + p.length; }
    try {
      const r = await fetch('/io/' + code, {method: 'POST', headers: {'X-Sid': sid}, body: body, cache: 'no-store'});
      const buf = new Uint8Array(await r.arrayBuffer());
      const view = new DataView(buf.buffer); let j = 0;
      while (j + 4 <= buf.length) { const n = view.getUint32(j, true); handle(buf.subarray(j + 4, j + 4 + n)); j += 4 + n; }
      if (r.status === 409) { replaced = true; break; }
    } catch (e) { setStatus('Reconnecting…'); await new Promise(res => setTimeout(res, 1000)); }
  }
}

function handle(m){
  const kind = m[0], body = m.subarray(1);
  if (kind === 1) playAudio(body);
  else if (kind === 2) showFrame(body);
  else if (kind === 3) control(JSON.parse(new TextDecoder().decode(body)));
}

function control(o){
  if (o.type === 'state') { state = o; render(); }
  else if (o.type === 'status') { callStatus = o.state; render(); }
  else if (o.type === 'clear') stopAudio();
  else if (o.type === 'camera') { $('note').textContent = o.on ? (CAMERA_RECORDED ? 'The agent can see your camera (it is recorded with the call)' : 'The agent can see your camera (nothing is recorded)') : (camOn ? (o.note || 'Your camera is on; the agent does not use it right now') : 'Voice call'); }
  else if (o.type === 'ended') { callStatus = ''; setStatus(o.text ? 'Call ended: ' + o.text : 'Call ended'); }
  else if (o.type === 'replaced') { replaced = true; alive = false; setStatus('Joined on another device. Reload to join here again.'); stopRing(); }
  else if (o.type === 'notice') { setStatus(o.text || ''); $('callMeBtn').disabled = false; }
}

function render(){
  const agent = state.agent || 'Agent';
  $('agentName').textContent = agent; $('ringWho').textContent = agent; $('ringCo').textContent = (state.company || '') + ' · demo call';
  $('initial').textContent = $('ringInitial').textContent = agent.slice(0, 1).toUpperCase();
  if (state.ringing) { $('ring').classList.add('on'); startRing(); } else { $('ring').classList.remove('on'); stopRing(); }
  const idle = !replaced && state.phase !== 'in_call' && !state.ringing;
  $('callMeBtn').style.display = idle ? '' : 'none';
  $('muteBtn').style.display = $('camBtn').style.display = $('hangBtn').style.display = idle ? 'none' : '';
  if (replaced) return;
  if (state.phase === 'in_call') {
    setStatus({listening: 'Listening', thinking: 'Thinking…', speaking: 'Agent speaking', connected: 'Connected'}[callStatus] || 'In call');
  } else if (!state.ringing) setStatus(state.phase === 'ended' ? 'Call ended. Tap Call me now for another call.' : 'Joined. Tap Call me now (or press Trigger call on the PC)');
}

function playAudio(bytes){
  if (!ctx) return;
  const n = bytes.byteLength >> 1; if (!n) return;
  const dv = new DataView(bytes.buffer, bytes.byteOffset, n * 2);
  const buf = ctx.createBuffer(1, n, AGENT_RATE); const ch = buf.getChannelData(0);
  for (let i = 0; i < n; i++) ch[i] = dv.getInt16(i * 2, true) / 32768;
  const s = ctx.createBufferSource(); s.buffer = buf; s.connect(ctx.destination);
  const now = ctx.currentTime;
  if (nextTime < now + 0.02) nextTime = now + JITTER;
  s.start(nextTime); nextTime += buf.duration;
  sources.push(s); s.onended = () => { const i = sources.indexOf(s); if (i >= 0) sources.splice(i, 1); };
}
function stopAudio(){ for (const s of sources) { try { s.stop(); } catch (e) {} } sources = []; nextTime = 0; }

function showFrame(bytes){
  const url = URL.createObjectURL(new Blob([bytes], {type: 'image/jpeg'}));
  const img = $('agent');
  img.onload = () => { if (frameUrl && frameUrl !== url) URL.revokeObjectURL(frameUrl); frameUrl = url; };
  img.src = url; img.style.display = 'block'; $('placeholder').style.display = 'none'; lastFrame = Date.now();
}
setInterval(() => { if (Date.now() - lastFrame > 1500) { $('agent').style.display = 'none'; $('placeholder').style.display = 'flex'; } }, 500);

function startRing(){
  if (ringNodes || !ctx) return;
  const g = ctx.createGain(); g.gain.value = 0; g.connect(ctx.destination);
  const a = ctx.createOscillator(), b = ctx.createOscillator(); a.frequency.value = 440; b.frequency.value = 480;
  a.connect(g); b.connect(g); a.start(); b.start();
  const t0 = ctx.currentTime; for (let k = 0; k < 40; k++) { g.gain.setValueAtTime(0.12, t0 + k * 3); g.gain.setValueAtTime(0, t0 + k * 3 + 1); }
  ringNodes = [a, b, g];
  if (navigator.vibrate) navigator.vibrate([600, 400, 600, 400, 600]);
}
function stopRing(){ if (!ringNodes) return; for (const n of ringNodes.slice(0, 2)) { try { n.stop(); } catch (e) {} } ringNodes[2].disconnect(); ringNodes = null; if (navigator.vibrate) navigator.vibrate(0); }

async function toggleCamera(){
  if (!camOn) {
    try {
      camStream = await navigator.mediaDevices.getUserMedia({video: {facingMode: 'user', width: {ideal: 640}, height: {ideal: 480}}});
    } catch (e) { $('note').textContent = 'The camera could not be opened: ' + (e && e.message || e); return; }
    const v = $('self'); v.srcObject = camStream; v.style.display = 'block'; camOn = true; $('camBtn').textContent = 'Camera off';
    sendJson({type: 'camera', on: true});
  } else {
    camOn = false; $('camBtn').textContent = 'Camera on'; $('self').style.display = 'none';
    if (camStream) camStream.getTracks().forEach(t => t.stop()); camStream = null; $('self').srcObject = null;
    sendJson({type: 'camera', on: false}); $('note').textContent = 'Voice call';
  }
}
const canvas = document.createElement('canvas');
setInterval(() => {
  const v = $('self');
  if (!camOn || state.phase !== 'in_call' || !v.videoWidth || !transport) return;
  const scale = Math.min(1, 320 / Math.max(v.videoWidth, v.videoHeight));
  canvas.width = Math.round(v.videoWidth * scale); canvas.height = Math.round(v.videoHeight * scale);
  canvas.getContext('2d').drawImage(v, 0, 0, canvas.width, canvas.height);
  canvas.toBlob(b => { if (b) b.arrayBuffer().then(a => send(msg(2, new Uint8Array(a)))); }, 'image/jpeg', 0.6);
}, 200);
setInterval(() => { if (transport === 'ws') sendJson({type: 'ping'}); }, 5000);

$('joinBtn').onclick = join;
$('callMeBtn').onclick = () => { $('callMeBtn').disabled = true; setStatus('Asking the agent to call you…'); sendJson({type: 'call_me'});
  setTimeout(() => { $('callMeBtn').disabled = false; }, 8000); };
$('acceptBtn').onclick = () => { sendJson({type: 'accept'}); stopRing(); $('ring').classList.remove('on'); setStatus('Connecting…'); };
$('declineBtn').onclick = () => { sendJson({type: 'decline'}); stopRing(); $('ring').classList.remove('on'); };
$('hangBtn').onclick = () => { sendJson({type: 'hangup'}); stopAudio(); };
$('muteBtn').onclick = () => { muted = !muted; $('muteBtn').textContent = muted ? 'Unmute' : 'Mute'; sendJson({type: 'mute', on: muted}); };
$('camBtn').onclick = toggleCamera;
document.addEventListener('visibilitychange', async () => {
  if (document.visibilityState === 'visible') { if (ctx) ctx.resume(); try { wakeLock = await navigator.wakeLock.request('screen'); } catch (e) {} }
});
</script></body></html>
"""
