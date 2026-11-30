"""The phone link on the internet (Tailscale Funnel) and "Call me now" from the phone."""

import time
from pathlib import Path

from collector import funnel
from collector.phone_link import PhoneLink


def test_public_link_gets_a_long_code_and_is_the_one_shared(tmp_path):
    link = PhoneLink(Path(tmp_path), ip="192.168.1.4", code="short123")
    assert link.share_url == "https://192.168.1.4:8443/join/short123"
    link.ensure_strong_code()
    assert len(link.code) >= 22 and (Path(tmp_path) / "code.txt").read_text().strip() == link.code
    link.public_url = f"https://pc.tailnet.ts.net/join/{link.code}"
    assert link.share_url == link.public_url


def test_funnel_says_clearly_when_tailscale_is_missing(monkeypatch):
    monkeypatch.setattr(funnel, "tailscale_exe", lambda: None)
    try:
        funnel.open_funnel(8443)
    except funnel.FunnelError as exc:
        assert "not installed" in str(exc)
    else:
        raise AssertionError("expected a FunnelError")


def test_call_me_now_has_a_cooldown_and_never_interrupts_a_call():
    from collector.engine import Engine

    told, posted = [], []
    engine = Engine.__new__(Engine)
    engine.rt = type("RT", (), {"config": type("C", (), {"models": type("M", (), {
        "video": type("V", (), {"phone_call_cooldown_s": 30.0})()})()})()})()
    engine.active, engine._last_phone_call, engine.phone = False, float("-inf"), True
    engine.phone_notice = told.append
    engine.post = lambda kind, **kw: posted.append(kind)
    engine._on_phone("call_me", {})
    engine._on_phone("call_me", {})                        # straight away again: too soon
    assert posted == ["phone_call_request"] and "wait" in told[-1]
    engine.active, engine._last_phone_call = True, time.monotonic() - 999
    engine._on_phone("call_me", {})
    assert posted == ["phone_call_request"] and "already in progress" in told[-1]
