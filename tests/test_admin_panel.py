"""The control panel: its own code, the form's checks, and calls only when they can start."""

import asyncio
import json
from pathlib import Path

from collector.admin_panel import AdminPanel
from collector.phone_link import PhoneLink


def _panel(tmp_path, store, call_result=""):
    calls, changed = [], []
    panel = AdminPanel(Path(tmp_path), store, lambda: {"ready": True, "phone": "Android phone", "in_call": False},
                       lambda bid: calls.append(bid) or call_result, lambda: changed.append(1), False,
                       Path(tmp_path) / "calls.jsonl")
    return panel, calls, changed


def _route(panel, method, path, body=b"", headers=None):
    got = {}

    async def respond(_writer, status, data, kind="application/octet-stream", extra=""):
        got.update(status=status, data=data, kind=kind, extra=extra)

    asyncio.run(panel.route(method, path, body, respond, None, headers or {}))
    return got


def test_the_panel_has_its_own_long_code(tmp_path, store):
    panel, _c, _ch = _panel(tmp_path, store)
    link = PhoneLink(Path(tmp_path), ip="192.168.1.4", code="phonecode1")
    link.admin = panel
    assert len(panel.code) >= 22 and panel.code != link.code
    assert link.admin_url == "https://192.168.1.4:8443/admin"                  # the short link
    assert _route(panel, "GET", "/admin/phonecode1")["status"] == 404          # the phone link's code does not open it
    assert _route(panel, "GET", f"/admin/{panel.code}")["status"] == 200       # the long link still works


def test_the_short_link_needs_the_password(tmp_path, store):
    panel, _c, _ch = _panel(tmp_path, store)
    page = _route(panel, "GET", "/admin")
    assert page["status"] == 200 and b'name="password"' in page["data"] and b"Customers" not in page["data"]
    assert _route(panel, "GET", "/admin/api/state")["status"] == 401           # no customer data without signing in
    assert _route(panel, "POST", "/admin/login", b"password=wrong")["status"] == 401
    ok = _route(panel, "POST", "/admin/login", f"password={panel.password}".encode())
    assert ok["status"] == 303 and "HttpOnly" in ok["extra"] and "Secure" in ok["extra"]
    cookie = ok["extra"].split("Set-Cookie: ", 1)[1].split(";", 1)[0]
    assert _route(panel, "GET", "/admin", headers={"cookie": cookie})["status"] == 200
    assert _route(panel, "GET", "/admin/api/state", headers={"cookie": cookie})["status"] == 200
    assert _route(panel, "GET", "/admin/api/state", headers={"cookie": "agent_admin=forged"})["status"] == 401


def test_a_password_saved_by_notepad_still_works(tmp_path, store):
    (Path(tmp_path) / "admin_password.txt").write_bytes("﻿root\r\n".encode("utf-8"))   # byte-order mark + CRLF
    panel, _c, _ch = _panel(tmp_path, store)
    assert panel.password == "root"
    assert _route(panel, "POST", "/admin/login", b"password=root")["status"] == 303


def test_guessing_the_password_gets_locked_out(tmp_path, store):
    panel, _c, _ch = _panel(tmp_path, store)
    for _ in range(5):
        _route(panel, "POST", "/admin/login", b"password=guess")
    locked = _route(panel, "POST", "/admin/login", f"password={panel.password}".encode())
    assert locked["status"] == 429                                             # even the right one waits out the lock


def test_saving_uses_the_forms_checks(tmp_path, store):
    panel, _c, changed = _panel(tmp_path, store)
    bad = _route(panel, "POST", f"/admin/{panel.code}/api/save", json.dumps({"name": "", "phone": "12"}).encode())
    assert bad["status"] == 400 and "name" in json.loads(bad["data"])["errors"]
    good = {"name": "Test Person", "phone": "+919800000009", "loan_id": "LN-1", "emi_amount": "5000", "late_fee": "200",
            "total_outstanding": "60000", "due_date": "2026-11-15", "language": "bn", "do_not_call": True}
    ok = _route(panel, "POST", f"/admin/{panel.code}/api/save", json.dumps(good).encode())
    saved = json.loads(ok["data"])["customer"]
    assert ok["status"] == 200 and changed and saved["language"] == "bn" and saved["do_not_call"] is True
    assert store.get(saved["id"])["emi_amount"] == 5000


def test_call_now_reports_why_it_cannot_start(tmp_path, store):
    panel, calls, _ch = _panel(tmp_path, store, call_result="No phone has joined yet.")
    some_id = store.list()[0]["id"]
    r = _route(panel, "POST", f"/admin/{panel.code}/api/call/{some_id}")
    assert r["status"] == 409 and "No phone" in json.loads(r["data"])["error"] and calls == [some_id]
    assert _route(panel, "POST", f"/admin/{panel.code}/api/call/NOPE")["status"] == 404
