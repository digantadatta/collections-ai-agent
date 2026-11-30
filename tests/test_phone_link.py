"""Joining a demo call from a phone: the HTTPS page, the WebSocket and its fallback, the paced agent voice with barge-in,
the certificate, the firewall advice, and the engine's side of it. Everything over 127.0.0.1 with test clients."""

import asyncio
import base64
import json
import os
import socket
import ssl
import struct
import threading
import time

import numpy as np
import pytest

from collector import phone_link as pl
from collector.engine import Engine, Runtime
from collector.lan_cert import make_certificate

from conftest import FakeAudio, FakeLLM, FakeSTT, FakeTTS
from test_engine import wait_for

JPEG = b"\xff\xd8\xff\xe0" + b"\x00" * 40 + b"\xff\xd9"


# -- a phone stand-in -------------------------------------------------------------------------------------------------------

def _tls(port):
    ctx = ssl.create_default_context()
    ctx.check_hostname, ctx.verify_mode = False, ssl.CERT_NONE        # the phone's "proceed anyway"
    raw = socket.create_connection(("127.0.0.1", port), timeout=5)
    return ctx.wrap_socket(raw, server_hostname="127.0.0.1")


def _http(port, method, path, body=b"", headers=None):
    s = _tls(port)
    extra = "".join(f"{k}: {v}\r\n" for k, v in (headers or {}).items())
    s.sendall(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\nConnection: close\r\n{extra}\r\n".encode() + body)
    data = b""
    while True:
        part = s.recv(65536)
        if not part:
            break
        data += part
    s.close()
    head, _, rest = data.partition(b"\r\n\r\n")
    return int(head.split(b" ")[1]), rest


class WsPhone:
    def __init__(self, port, code):
        self.s = _tls(port)
        key = base64.b64encode(os.urandom(16)).decode()
        self.s.sendall(f"GET /ws/{code} HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
                       f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.s.recv(1)
        assert b" 101 " in head and pl.ws_accept(key).encode() in head
        self.buf = b""

    def send(self, msg, op=2):
        self.s.sendall(pl.ws_frame(op, msg, mask=os.urandom(4)))

    def send_json(self, obj):
        self.send(pl.json_message(obj))

    def _exact(self, n):
        while len(self.buf) < n:
            part = self.s.recv(65536)
            if not part:
                raise EOFError
            self.buf += part
        out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def recv(self):
        b0, b1 = self._exact(2)
        n = b1 & 0x7F
        if n == 126:
            (n,) = struct.unpack(">H", self._exact(2))
        elif n == 127:
            (n,) = struct.unpack(">Q", self._exact(8))
        assert not b1 & 0x80                    # servers never mask
        return b0 & 0x0F, self._exact(n)

    def until(self, test, timeout=5.0):
        """Messages until one passes `test`; returns (that one, all seen)."""
        self.s.settimeout(timeout)
        seen = []
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            op, data = self.recv()
            if op == 8:
                raise EOFError("closed")
            seen.append(data)
            if test(data):
                return data, seen
        raise TimeoutError

    def close(self):
        self.s.close()


def is_json(kind=None, **fields):
    def test(m):
        if m[:1] != b"\x03":
            return False
        obj = json.loads(m[1:])
        return (kind is None or obj.get("type") == kind) and all(obj.get(k) == v for k, v in fields.items())
    return test


@pytest.fixture
def link(tmp_path):
    link = pl.PhoneLink(tmp_path / "phone_link", port=0, host="127.0.0.1", ip="127.0.0.1")
    told = []
    link.listener = lambda kind, value: told.append((kind, value))
    link.told = told
    link.start()
    yield link
    link.stop()


def _until(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# -- the page ---------------------------------------------------------------------------------------------------------------

def test_the_page_is_served_only_with_the_code(link):
    assert link.url == f"https://127.0.0.1:{link.port}/join/{link.code}"
    status, body = _http(link.port, "GET", f"/join/{link.code}")
    assert status == 200 and b"getUserMedia" in body and b"wss://" in body
    status, body = _http(link.port, "GET", f"/join/{link.code}/capture.js")
    assert status == 200 and b"registerProcessor" in body
    assert _http(link.port, "GET", "/join/wrongcode123")[0] == 404
    assert _http(link.port, "GET", "/ws/wrongcode123")[0] == 404


def test_the_code_is_kept_for_next_time(tmp_path):
    a = pl.PhoneLink(tmp_path, ip="127.0.0.1")
    b = pl.PhoneLink(tmp_path, ip="127.0.0.1")
    assert a.code == b.code and len(a.code) >= 8


def test_the_certificate_works_for_the_pcs_address(tmp_path):
    cert, key = make_certificate("127.0.0.1")
    (tmp_path / "c.pem").write_text(cert)
    (tmp_path / "k.pem").write_text(key)
    server_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server_ctx.load_cert_chain(tmp_path / "c.pem", tmp_path / "k.pem")
    client_ctx = ssl.create_default_context(cadata=cert)               # a phone that trusts it, checking the address
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]

    def serve():
        conn, _ = listener.accept()
        with server_ctx.wrap_socket(conn, server_side=True) as tls:
            tls.sendall(b"ok")

    threading.Thread(target=serve, daemon=True).start()
    with client_ctx.wrap_socket(socket.create_connection(("127.0.0.1", port)), server_hostname="127.0.0.1") as tls:
        assert tls.recv(2) == b"ok"
        assert tls.version() in ("TLSv1.2", "TLSv1.3")
    listener.close()


# -- WebSocket ----------------------------------------------------------------------------------------------------------------

def test_websocket_accept_key_is_the_rfc_example():
    assert pl.ws_accept("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo="


def test_fragmented_masked_messages_are_joined_and_pings_answered():
    async def go():
        reader = asyncio.StreamReader()
        mask = b"\x01\x02\x03\x04"
        first = bytearray(pl.ws_frame(2, b"hello ", mask=mask))
        first[0] &= 0x7F                                                 # not the last fragment
        reader.feed_data(bytes(first) + pl.ws_frame(9, b"p", mask=mask) + pl.ws_frame(0, b"world" * 100, mask=mask))
        written = []
        writer = type("W", (), {"write": lambda self, d: written.append(d)})()
        op, data = await pl.ws_message(reader, writer)
        return op, data, written

    op, data, written = asyncio.run(go())
    assert op == 2 and data == b"hello " + b"world" * 100 and written == [pl.ws_frame(10, b"p")]


def test_batches_round_trip():
    msgs = [pl.message(1, b"\x01\x02"), pl.json_message({"type": "x"}), pl.message(2, JPEG)]
    assert pl.unpack_batch(pl.pack_batch(msgs)) == msgs
    assert pl.unpack_batch(pl.pack_batch(msgs)[:-3]) == msgs[:2]       # a cut-off body never yields half a message


def test_a_phone_over_websocket_sends_voice_and_camera_and_gets_voice_and_picture(link):
    heard, seen = [], []
    link.audio_in = lambda pcm, rate: heard.append((pcm, rate))
    link.frame_in = seen.append
    link.set_state(agent="Riya", company="Acme")
    phone = WsPhone(link.port, link.code)
    try:
        state, _ = phone.until(is_json("state"))
        assert json.loads(state[1:])["agent"] == "Riya"
        phone.send_json({"type": "hello", "rate": 48000, "ua": "Mozilla/5.0 (Linux; Android 14) Chrome/130 Mobile"})
        assert _until(lambda: ("connected", {"info": "Android phone, Chrome"}) in link.told)
        assert link.connected and link.device == "Android phone, Chrome"
        tone = (np.sin(np.arange(4800) * 2 * np.pi * 440 / 48000) * 8000).astype("<i2").tobytes()
        phone.send(pl.message(pl.AUDIO, tone))
        phone.send(pl.message(pl.JPEG, JPEG))
        phone.send(pl.message(pl.JPEG, b"not a picture"))
        phone.send_json({"type": "accept"})
        assert _until(lambda: heard and seen and any(k == "accept" for k, _ in link.told))
        assert heard == [(tone, 48000)] and seen == [JPEG]

        link.send_audio(b"\x10\x00" * 480)
        link.send_frame(JPEG)
        got, _ = phone.until(lambda m: m[:1] == b"\x02")
        assert got[1:] == JPEG
    finally:
        phone.close()
    assert _until(lambda: not link.connected and ("disconnected", None) in link.told)


def test_barge_in_drops_queued_agent_voice_and_tells_the_phone(link):
    phone = WsPhone(link.port, link.code)
    try:
        phone.until(is_json("state"))

        def queue_then_clear():
            for _ in range(30):
                link._push(pl.message(pl.AUDIO, b"\x01\x00" * 480))
            link._clear()

        link._call(queue_then_clear)                    # in one go on the server's loop, before anything is sent
        clear, seen = phone.until(is_json("clear"))
        assert not any(m[:1] == b"\x01" for m in seen)
    finally:
        phone.close()


def test_a_second_phone_takes_over_and_the_first_is_told(link):
    first = WsPhone(link.port, link.code)
    first.until(is_json("state"))
    second = WsPhone(link.port, link.code)
    try:
        second.until(is_json("state"))
        first.until(is_json("replaced"))
    finally:
        first.close()
        second.close()


def test_the_fallback_without_websocket_works_the_same(link):
    heard = []
    link.audio_in = lambda pcm, rate: heard.append(rate)
    headers = {"X-Sid": "abc123"}
    hello = pl.pack_batch([pl.json_message({"type": "hello", "rate": 44100, "ua": "iPhone Safari"}),
                           pl.message(pl.AUDIO, b"\x00\x01" * 441)])
    status, body = _http(link.port, "POST", f"/io/{link.code}", hello, headers)
    assert status == 200 and any(is_json("state")(m) for m in pl.unpack_batch(body))
    assert heard == [44100] and link.connected
    link.send_json({"type": "ring"})
    status, body = _http(link.port, "POST", f"/io/{link.code}", b"", headers)
    assert any(is_json("ring")(m) for m in pl.unpack_batch(body))
    status, body = _http(link.port, "POST", f"/io/{link.code}", b"", {"X-Sid": "other"})      # another phone
    status, body = _http(link.port, "POST", f"/io/{link.code}", b"", headers)
    assert status == 409 and any(is_json("replaced")(m) for m in pl.unpack_batch(body))


# -- the agent's voice, paced like a sound card -----------------------------------------------------------------------------------

class FakeLink:
    def __init__(self):
        self.connected, self.sent, self.cleared, self.state, self.audio_in = True, [], 0, {}, None
        self.json = []

    def send_audio(self, pcm):
        self.sent.append(pcm)

    def clear_audio(self):
        self.cleared += 1

    def set_state(self, **kw):
        self.state.update(kw)

    def send_json(self, obj):
        self.json.append(obj)

    def send_frame(self, jpeg):
        self.sent.append(jpeg)


def test_the_voice_goes_out_at_playing_speed_and_barge_in_stops_it():
    now = [100.0]
    link = FakeLink()
    audio = pl.PhoneAudio(link, clock=lambda: now[0])
    audio._t0 = now[0]                                   # as open_output does, without its thread
    assert audio.play(b"\x01\x00" * 24000) == 0          # one second
    assert audio.play(b"\x02\x00" * 2400) == 24000       # straight after it
    now[0] += 0.25
    audio.tick()
    assert sum(len(c) for c in link.sent) == 6000 * 2 and audio.out_level > 0
    assert 0 < audio.played_samples() < 6000             # the phone is a little behind what was sent
    audio.clear()
    assert link.cleared == 1 and audio.buffered_seconds() == 0
    now[0] += 0.5
    audio.tick()
    assert sum(len(c) for c in link.sent) == 6000 * 2 and audio.out_level == 0
    assert audio.play(b"\x03\x00" * 10) == 18000         # new sound starts at once, on the same clock


def test_the_phone_microphone_arrives_as_20_ms_blocks_at_16k():
    link = FakeLink()
    audio = pl.PhoneAudio(link)
    blocks = []
    audio.open_input(blocks.append)
    tone = (np.sin(np.arange(48000) * 2 * np.pi * 300 / 48000) * 9000).astype("<i2").tobytes()
    for k in range(0, len(tone), 1920):
        link.audio_in(tone[k:k + 1920], 48000)
    assert len(blocks) == 50 and all(len(b) == 640 for b in blocks) and audio.mic_level > 0.1
    spectrum = np.abs(np.fft.rfft(np.frombuffer(b"".join(blocks), "<i2")))
    assert abs(int(spectrum.argmax()) - 300) <= 1
    audio.close()
    assert link.audio_in is None


def test_no_call_without_a_phone():
    link = FakeLink()
    link.connected = False
    with pytest.raises(RuntimeError):
        pl.PhoneAudio(link).open_output()


# -- Windows Firewall (read only) ---------------------------------------------------------------------------------------------------

STATE_ON = "Private Profile Settings: \n------\nState                                 ON\n"
STATE_OFF = "Private Profile Settings: \n------\nState                                 OFF\n"
PY = r"C:\Python312\python.exe"


def _rule(name, action="Allow", program=None, port=None, profiles="Private", enabled="Yes", protocol="TCP"):
    lines = [f"Rule Name:                            {name}", "-" * 70, f"Enabled:                              {enabled}",
             "Direction:                            In", f"Profiles:                             {profiles}",
             f"Protocol:                             {protocol}"]
    if port:
        lines.append(f"LocalPort:                            {port}")
    if program:
        lines.append(f"Program:                              {program}")
    lines.append(f"Action:                               {action}")
    return "\n".join(lines) + "\n\n"


@pytest.mark.parametrize("state,rules,verdict", [
    (STATE_OFF, "", "off"),
    (STATE_ON, "", "ask"),
    (STATE_ON, _rule("python.exe", program=PY, port="Any"), "allowed"),
    (STATE_ON, _rule(pl.RULE_NAME, port="8443"), "allowed"),
    (STATE_ON, _rule("range", port="8000-9000"), "allowed"),
    (STATE_ON, _rule("python.exe", program=PY, port="Any") + _rule("python.exe", "Block", PY, "Any"), "blocked"),
    (STATE_ON, _rule("python.exe", program=PY, port="Any", profiles="Public"), "ask"),
    (STATE_ON, _rule("python.exe", program=PY, port="Any", enabled="No"), "ask"),
    (STATE_ON, _rule("other", program=r"C:\other.exe", port="Any"), "ask"),
    (STATE_ON, _rule("udp", port="8443", protocol="UDP"), "ask"),
])
def test_the_firewall_is_read_correctly(state, rules, verdict):
    assert pl.firewall_verdict(state, rules, 8443, [PY])[0] == verdict


def test_the_advice_names_the_exact_command():
    cmd = pl.allow_command(8443)
    assert cmd.startswith("netsh advfirewall firewall add rule") and "localport=8443" in cmd and "dir=in" in cmd


def test_a_qr_code_of_the_link():
    picture = pl.qr_picture("https://192.168.1.4:8443/join/abcdefgh")
    if picture is None:
        pytest.skip("qrcode is not installed")
    assert picture.size[0] == picture.size[1] > 100


# -- the engine's side ---------------------------------------------------------------------------------------------------------------

def _engine(config, store, tmp_path, link):
    engine = Engine(Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path),
                    audio_factory=lambda: FakeAudio(), ring_timeout=3.0)
    engine.phone_link = link
    engine.phone = True
    engine.start(warm_up=False)
    return engine


def test_without_a_phone_on_the_link_the_call_does_not_start(config, store, tmp_path):
    link = FakeLink()
    link.connected = False
    link.url = link.share_url = "https://x/join/y"
    engine = _engine(config, store, tmp_path, link)
    try:
        engine.trigger_call("B001")
        ev, _ = wait_for(engine, "error")
        assert "phone" in ev["message"] and "https://x/join/y" in ev["message"]
    finally:
        engine.phone_link = None
        engine.shutdown()


def test_the_phone_rings_answers_hears_the_agent_and_hangs_up(config, store, tmp_path):
    link = FakeLink()
    engine = _engine(config, store, tmp_path, link)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        assert link.state.get("ringing") is True
        engine._on_phone("accept", {"type": "accept"})
        wait_for(engine, "transcript")
        # barge-in from the phone follows phone_barge_in only (off by default: a real phone's mic heard the agent)
        assert link.state == {"ringing": False, "phase": "in_call"}
        assert engine.headphones is config.models.video.phone_barge_in
        assert _until(lambda: link.sent)                                 # the agent's voice went to the phone
        assert any(j.get("type") == "status" for j in link.json)
        assert link.audio_in is not None                                 # and the phone's microphone feeds the call
        engine._on_phone("hangup", {"type": "hangup"})
        wait_for(engine, "call_finished")
        assert link.state["phase"] == "ended" and link.audio_in is None
        assert any(j.get("type") == "ended" for j in link.json)
    finally:
        engine.phone_link = None
        engine.shutdown()


def test_hanging_up_while_it_rings_is_declining(config, store, tmp_path):
    link = FakeLink()
    engine = _engine(config, store, tmp_path, link)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine._on_phone("hangup", {"type": "hangup"})
        ev, _ = wait_for(engine, "call_ended")
        assert ev["outcome"] == "declined"
    finally:
        engine.phone_link = None
        engine.shutdown()


def test_the_phone_camera_reaches_the_agent_only_on_video_and_only_while_on(config, store, tmp_path):
    link = FakeLink()
    engine = _engine(config, store, tmp_path, link)
    opened, frames = [], []
    engine.video.camera = lambda on, **k: opened.append((on, k))
    engine.video.camera_frame = frames.append
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine._on_phone("accept", {})
        wait_for(engine, "transcript")
        engine._on_phone("camera", {"on": True})                     # no video on this call: the agent does not look
        assert not engine.camera_on and opened == []
        assert link.json[-1]["type"] == "camera" and link.json[-1]["on"] is False and link.json[-1]["note"]
        engine._on_phone_frame(JPEG)
        assert frames == []

        engine.video_live = lambda: True                             # now it is a video call
        engine.sync_phone_camera()
        assert engine.camera_on and opened == [(True, {"push": True})]
        assert link.json[-1] == {"type": "camera", "on": True, "note": ""}
        engine._on_phone_frame(JPEG)
        assert frames == [JPEG]
        engine._on_phone("camera", {"on": False})
        assert not engine.camera_on and opened[-1] == (False, {"push": True})
        engine._on_phone_frame(JPEG)
        assert frames == [JPEG]
        engine.hangup()
        wait_for(engine, "call_finished")
    finally:
        engine.phone_link = None
        engine.shutdown()


def test_a_phone_that_drops_off_ends_the_call(config, store, tmp_path):
    link = FakeLink()
    config.models.video.phone_grace_s = 0.6
    engine = _engine(config, store, tmp_path, link)
    try:
        engine.trigger_call("B001")
        wait_for(engine, "incoming")
        engine._on_phone("accept", {})
        wait_for(engine, "transcript")
        link.connected = False
        ev, _ = wait_for(engine, "call_ended")
        assert ev["outcome"] == "borrower_hung_up"
    finally:
        engine.phone_link = None
        engine.shutdown()


def test_the_video_helper_is_told_to_take_pictures_from_the_app(tmp_path):
    from collector.video_call import VideoHelper

    helper = VideoHelper(tmp_path)
    posted = []
    helper._post = lambda msg, data=b"": posted.append((msg, data))
    helper.camera(True, push=True)
    helper.camera_frame(JPEG)
    assert posted == [({"op": "camera", "on": True, "index": 0, "window": "", "push": True}, b""), ({"op": "cam_frame"}, JPEG)]


def test_a_real_engine_call_over_the_real_link(config, store, tmp_path):
    """The whole path with a WebSocket phone: join, ring, accept, agent's voice to the phone, phone's voice to the call."""
    link = pl.PhoneLink(tmp_path / "phone_link", port=0, host="127.0.0.1", ip="127.0.0.1")
    engine = Engine(Runtime(config=config, store=store, stt=FakeSTT(), llm=FakeLLM(), tts=FakeTTS(), data_dir=tmp_path),
                    audio_factory=lambda: FakeAudio(), ring_timeout=5.0)
    engine.start(warm_up=False)
    engine.rt.config.models.video.phone_port = 0
    blocks = []
    phone = None
    try:
        engine.phone_link = link
        link.listener, link.frame_in = engine._on_phone, engine._on_phone_frame
        link.start()
        engine._on_mic_block = blocks.append                         # count what reaches the call
        phone = WsPhone(link.port, link.code)
        phone.until(is_json("state"))
        phone.send_json({"type": "hello", "rate": 48000, "ua": "iPhone"})
        ev, _ = wait_for(engine, "phone")
        assert ev["connected"] and ev["device"] == "iPhone"
        engine.phone = True
        engine.trigger_call("B001")
        phone.until(is_json("state", ringing=True))
        phone.send_json({"type": "accept"})
        phone.until(is_json("state", phase="in_call"))
        phone.until(lambda m: m[:1] == b"\x01")                     # the agent's voice
        phone.send(pl.message(pl.AUDIO, b"\x00\x10" * 4800))         # 100 ms from the phone at 48 kHz
        assert _until(lambda: len(blocks) >= 5)
        phone.send_json({"type": "hangup"})
        phone.until(is_json("state", phase="ended"))
        wait_for(engine, "call_finished")
    finally:
        if phone is not None:
            phone.close()
        engine.shutdown()
