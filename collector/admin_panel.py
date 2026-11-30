"""The control panel: see and edit customers and start a call, from a browser anywhere (served by the phone link's server,
so also through Tailscale Funnel when that is on).

It shows customer data (names, phone numbers, loan amounts), so it has its OWN secret code, separate from the phone
link's: someone who only has the phone link can join a call but cannot open this. The code is kept in
data/phone_link/admin_code.txt (128 bits). Every change goes through the same checks as the form in the app.
"""

from __future__ import annotations

import html
import json
import logging
import re
import secrets
import time
import urllib.parse
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from collector.borrowers import LANGUAGES, validate_customer

logger = logging.getLogger("collector.admin")

Respond = Callable[..., Awaitable[None]]
_EDITABLE = ("name", "phone", "language", "loan_id", "loan_type", "emi_amount", "late_fee", "interest_rate",
             "total_outstanding", "due_date", "birth_year", "pincode", "tester_persona", "demo")


def admin_code(folder: Path) -> str:
    path = folder / "admin_code.txt"
    try:
        code = path.read_text(encoding="utf-8").strip()
        if re.fullmatch(r"[A-Za-z0-9_-]{22,64}", code):
            return code
    except OSError:
        pass
    code = secrets.token_urlsafe(16)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    return code


_SESSION_S = 12 * 3600          # a sign-in lasts this long
_MAX_FAILURES, _LOCK_WINDOW_S = 5, 300   # this many wrong passwords within the window locks signing in until it passes


def admin_password(folder: Path) -> str:
    """The password for the short link (/admin). Made once, kept in data/phone_link/admin_password.txt; edit that file to
    choose your own (at least 4 characters; a short one is easy to guess on the public link, so it is logged)."""
    path = folder / "admin_password.txt"
    try:
        # utf-8-sig: Notepad and PowerShell put an invisible mark at the start of the file, which made "root" not match
        password = path.read_text(encoding="utf-8-sig").strip()
        if len(password) >= 4:
            if len(password) < 10:
                logger.warning("The control panel password is short and easy to guess on the public link. "
                               "Choose a longer one in %s", path)
            return password
    except OSError:
        pass
    password = secrets.token_urlsafe(9)
    folder.mkdir(parents=True, exist_ok=True)
    path.write_text(password, encoding="utf-8")
    return password


def login_page(error: str = "") -> str:
    return LOGIN_HTML.replace("__ERROR__", html.escape(error))


def _public(b: dict[str, Any]) -> dict[str, Any]:
    """What the panel shows and edits of one customer."""
    v = b.get("verification") or {}
    return {"id": b["id"], "name": b.get("name", ""), "phone": b.get("phone", ""), "language": b.get("language", "auto"),
            "loan_id": b.get("loan_id", ""), "loan_type": b.get("loan_type", ""), "emi_amount": b.get("emi_amount", ""),
            "late_fee": b.get("late_fee", ""), "interest_rate": b.get("interest_rate", ""),
            "total_outstanding": b.get("total_outstanding", ""), "due_date": b.get("due_date", ""),
            "days_past_due": b.get("days_past_due", ""), "birth_year": v.get("birth_year", ""),
            "pincode": v.get("pincode", ""), "tester_persona": b.get("tester_persona", ""), "demo": bool(b.get("demo")),
            "do_not_call": bool(b.get("do_not_call")), "status": b.get("status_text") or b.get("status") or "",
            "next_follow_up": b.get("next_follow_up") or ""}


class AdminPanel:
    """`store` is the BorrowerStore; `state()` returns the live status; `call(id)` asks the window to start a call and
    returns "" or why it cannot; `changed()` tells the window the customer list changed."""

    def __init__(self, folder: Path, store: Any, state: Callable[[], dict[str, Any]], call: Callable[[str], str],
                 changed: Callable[[], None], require_security: bool, calls_path: Path):
        self.code = admin_code(folder)
        self.password = admin_password(folder)
        self.store, self._state, self._call, self._changed = store, state, call, changed
        self.require_security, self.calls_path = require_security, calls_path
        self._sessions: dict[str, float] = {}             # sign-in cookie -> when it expires
        self._failures: list[float] = []                  # times of recent wrong passwords

    def path_ok(self, given: str) -> bool:
        return secrets.compare_digest(given.encode(), self.code.encode())

    # -- signing in at the short link (/admin) ------------------------------------------------------

    def _signed_in(self, headers: dict[str, str]) -> bool:
        m = re.search(r"(?:^|;\s*)agent_admin=([A-Za-z0-9_-]+)", headers.get("cookie", ""))
        now = time.monotonic()
        self._sessions = {k: t for k, t in self._sessions.items() if t > now}
        return bool(m) and any(secrets.compare_digest(m.group(1).encode(), k.encode()) for k in self._sessions)

    def _locked_for(self) -> int:
        now = time.monotonic()
        self._failures = [t for t in self._failures if now - t < _LOCK_WINDOW_S]
        return int(_LOCK_WINDOW_S - (now - self._failures[0])) + 1 if len(self._failures) >= _MAX_FAILURES else 0

    async def _login(self, body: bytes, respond: Respond, writer: Any) -> None:
        wait = self._locked_for()
        if wait:
            await respond(writer, 429, login_page(f"Too many wrong passwords. Try again in {wait} s.").encode(),
                          "text/html; charset=utf-8")
            return
        given = urllib.parse.parse_qs(body.decode("utf-8", "replace")).get("password", [""])[0]
        if not secrets.compare_digest(given.strip().encode(), self.password.encode()):
            self._failures.append(time.monotonic())
            logger.warning("Control panel: wrong password")
            await respond(writer, 401, login_page("Wrong password.").encode(), "text/html; charset=utf-8")
            return
        token = secrets.token_urlsafe(24)
        self._sessions[token] = time.monotonic() + _SESSION_S
        logger.info("Control panel: signed in")
        await respond(writer, 303, b"", "text/plain", extra=(
            f"Set-Cookie: agent_admin={token}; Path=/admin; HttpOnly; Secure; SameSite=Strict; Max-Age={_SESSION_S}\r\n"
            "Location: /admin\r\n"))

    async def route(self, method: str, path: str, body: bytes, respond: Respond, writer: Any,
                    headers: Optional[dict[str, str]] = None) -> bool:
        headers = headers or {}
        if path == "/admin/login" and method == "POST":
            await self._login(body, respond, writer)
            return True
        m = re.fullmatch(r"/admin(?:/([A-Za-z0-9_-]{22,64}))?/?(/api/[a-z]+(?:/[A-Za-z0-9]+)?)?", path)
        if not m:
            await respond(writer, 404, b"Not found.", "text/plain; charset=utf-8")
            return True
        code, api = m.group(1), m.group(2)
        allowed = self.path_ok(code) if code else self._signed_in(headers)
        if not allowed:
            if code or api:
                await respond(writer, 404 if code else 401, b"Sign in at /admin first.", "text/plain; charset=utf-8")
            else:
                await respond(writer, 200, login_page().encode(), "text/html; charset=utf-8")
            return True
        if api is None and method == "GET":
            await respond(writer, 200, ADMIN_HTML.encode(), "text/html; charset=utf-8")
            return True
        try:
            status, reply = self.api(method, api or "", json.loads(body or b"{}") if body else {})
        except Exception as exc:                                   # never let a bad request take the server down
            logger.exception("Control panel request failed")
            status, reply = 500, {"error": str(exc)}
        await respond(writer, status, json.dumps(reply, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        return True

    def api(self, method: str, api: str, data: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        if api == "/api/state" and method == "GET":
            return 200, {**self._state(), "customers": [_public(b) for b in self.store.list()],
                         "calls": self._recent_calls(), "languages": list(LANGUAGES)}
        if api.startswith("/api/save") and method == "POST":
            bid = api.split("/")[-1] if api.count("/") == 3 else None
            if bid and self.store.get(bid) is None:
                return 404, {"error": "No such customer."}
            raw = {k: data.get(k, "") for k in _EDITABLE}
            clean, errors = validate_customer(raw, self.require_security)
            if errors:
                return 400, {"errors": errors}
            record = self.store.upsert(clean, bid)
            self.store.update(record["id"], do_not_call=bool(data.get("do_not_call")))
            self._changed()
            return 200, {"customer": _public(self.store.get(record["id"]))}
        if api.startswith("/api/call/") and method == "POST":
            bid = api.split("/")[-1]
            if self.store.get(bid) is None:
                return 404, {"error": "No such customer."}
            problem = self._call(bid)
            return (409, {"error": problem}) if problem else (200, {"ok": True})
        return 404, {"error": "Unknown request."}

    def _recent_calls(self) -> list[dict[str, Any]]:
        try:
            lines = self.calls_path.read_text(encoding="utf-8").splitlines()[-8:]
        except OSError:
            return []
        out = []
        for line in reversed(lines):
            try:
                c = json.loads(line)
            except ValueError:
                continue
            promise = c.get("promise") or {}
            out.append({"when": str(c.get("started_at", ""))[:16].replace("T", " "), "name": c.get("borrower_name", ""),
                        "status": c.get("status_text") or c.get("outcome", ""), "seconds": c.get("duration_s"),
                        "promise": f"₹{promise.get('amount')} on {promise.get('date')}" if promise else ""})
        return out


LOGIN_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>Agent control panel</title>
<style>body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;background:#0b1220;color:#e6edf7;
font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}form{background:#121b2e;border:1px solid #22304a;border-radius:12px;
padding:24px;width:min(340px,90vw);display:grid;gap:12px}h1{font-size:18px;margin:0}input{background:#0e1626;color:#e6edf7;
border:1px solid #22304a;border-radius:8px;padding:10px;font:inherit}button{background:#4cc3ff;color:#04121c;border:0;border-radius:8px;
padding:10px;font-weight:600;cursor:pointer}.err{color:#ff7b7b;min-height:18px}.muted{color:#8fa3bf;font-size:13px}</style></head>
<body><form method="post" action="/admin/login"><h1>Agent control panel</h1>
<input type="password" name="password" placeholder="Password" autocomplete="current-password" autofocus required>
<button type="submit">Sign in</button><div class="err">__ERROR__</div>
<div class="muted">The password is shown in the app's "Join from phone" window.</div></form></body></html>"""


ADMIN_HTML = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta name="robots" content="noindex">
<title>Agent control panel</title>
<style>
:root{--bg:#0b1220;--card:#121b2e;--line:#22304a;--text:#e6edf7;--muted:#8fa3bf;--accent:#4cc3ff;--good:#3ddc97;--bad:#ff7b7b;--warn:#ffcc66}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.45 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{padding:14px 16px;border-bottom:1px solid var(--line);display:flex;gap:12px;align-items:center;flex-wrap:wrap}
h1{font-size:18px;margin:0;flex:1}main{padding:16px;max-width:1100px;margin:0 auto;display:grid;gap:16px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.pill{padding:3px 10px;border-radius:99px;border:1px solid var(--line);font-size:13px;color:var(--muted)}
.pill.good{color:var(--good);border-color:var(--good)}.pill.bad{color:var(--bad);border-color:var(--bad)}.pill.warn{color:var(--warn);border-color:var(--warn)}
table{width:100%;border-collapse:collapse}td,th{padding:8px 6px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
th{color:var(--muted);font-weight:500;font-size:13px}.wrap{overflow-x:auto}
button{background:var(--accent);color:#04121c;border:0;border-radius:8px;padding:8px 12px;font-weight:600;cursor:pointer}
button.ghost{background:transparent;color:var(--text);border:1px solid var(--line)}button:disabled{opacity:.45;cursor:default}
form{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}
label{display:grid;gap:4px;font-size:13px;color:var(--muted)}input,select,textarea{background:#0e1626;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:8px;font:inherit}
.err{color:var(--bad);font-size:12px;min-height:14px}.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
#msg{min-height:20px}.muted{color:var(--muted)}
</style></head><body>
<header><h1>Agent control panel</h1><span id="app" class="pill">…</span><span id="phone" class="pill">…</span><span id="call" class="pill">…</span></header>
<main>
<div class="card"><div class="row" style="justify-content:space-between"><b>Customers</b><button class="ghost" onclick="edit(null)">+ New customer</button></div>
<p class="muted" style="margin:6px 0 0">"Call now" rings the phone that has joined with the phone link. The app's switches (video, phone) are used as they are set on the PC.</p>
<div class="wrap"><table><thead><tr><th>Name</th><th>Phone</th><th>EMI / late fee</th><th>Due</th><th>Language</th><th>Status</th><th></th></tr></thead><tbody id="rows"></tbody></table></div>
<div id="msg"></div></div>
<div class="card" id="editor" hidden><b id="edTitle">Edit customer</b>
<form id="f" onsubmit="save(event)">
<label>Name<input name="name"><span class="err" data-e="name"></span></label>
<label>Phone<input name="phone"><span class="err" data-e="phone"></span></label>
<label>Language<select name="language" id="langSel"></select></label>
<label>Loan ID<input name="loan_id"><span class="err" data-e="loan_id"></span></label>
<label>Loan type<input name="loan_type"></label>
<label>EMI amount (₹)<input name="emi_amount" inputmode="numeric"><span class="err" data-e="emi_amount"></span></label>
<label>Late fee (₹)<input name="late_fee" inputmode="numeric"><span class="err" data-e="late_fee"></span></label>
<label>Interest rate (% a year)<input name="interest_rate" inputmode="decimal"><span class="err" data-e="interest_rate"></span></label>
<label>Total outstanding (₹)<input name="total_outstanding" inputmode="numeric"><span class="err" data-e="total_outstanding"></span></label>
<label>EMI due date<input name="due_date" type="date"><span class="err" data-e="due_date"></span></label>
<label>Birth year<input name="birth_year" inputmode="numeric"><span class="err" data-e="birth_year"></span></label>
<label>Pincode<input name="pincode" inputmode="numeric"><span class="err" data-e="pincode"></span></label>
<label style="grid-column:1/-1">Notes<textarea name="tester_persona" rows="2"></textarea></label>
<label class="row"><input type="checkbox" name="demo"> Demo call (the agent says it is an AI demo, nothing owed)</label>
<label class="row"><input type="checkbox" name="do_not_call"> Do not call</label>
<div class="row" style="grid-column:1/-1"><button type="submit">Save</button><button type="button" class="ghost" onclick="closeEd()">Cancel</button><span id="edMsg"></span></div>
</form></div>
<div class="card"><b>Recent calls</b><div class="wrap"><table><thead><tr><th>When</th><th>Customer</th><th>Result</th><th>Promise</th><th>Length</th></tr></thead><tbody id="calls"></tbody></table></div></div>
</main>
<script>
const base = location.pathname.replace(/\/$/, '');
let S = {customers: []}, editing = null;
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path, body){
  const r = await fetch(base + '/api/' + path, body === undefined ? {cache:'no-store'} : {method:'POST', body: JSON.stringify(body), headers:{'Content-Type':'application/json'}});
  let j = {}; try { j = await r.json(); } catch(e) {}
  return {ok: r.ok, status: r.status, j};
}
function pill(id, text, kind){ const e = $(id); e.textContent = text; e.className = 'pill ' + (kind || ''); }
async function refresh(){
  const r = await api('state'); if (!r.ok) { pill('app', 'Offline', 'bad'); return; }
  S = r.j;
  pill('app', S.ready ? 'App ready' : 'App starting…', S.ready ? 'good' : 'warn');
  pill('phone', S.phone ? 'Phone joined: ' + S.phone : 'No phone joined', S.phone ? 'good' : 'warn');
  pill('call', S.in_call ? 'In call: ' + (S.calling || '') : 'No call', S.in_call ? 'good' : '');
  $('rows').innerHTML = S.customers.map(c => `<tr><td><b>${esc(c.name)}</b><div class="muted">${esc(c.id)} · ${esc(c.loan_id)}</div></td>
    <td>${esc(c.phone)}</td><td>₹${esc(c.emi_amount)} / ₹${esc(c.late_fee)}</td><td>${esc(c.due_date)}<div class="muted">${c.days_past_due !== '' ? esc(c.days_past_due) + ' days late' : ''}</div></td>
    <td>${esc(c.language)}</td><td>${c.do_not_call ? '<span class="pill bad">Do not call</span> ' : ''}${esc(c.status)}</td>
    <td class="row"><button onclick="callNow('${esc(c.id)}')" ${S.in_call || !S.phone || c.do_not_call ? 'disabled' : ''}>Call now</button><button class="ghost" onclick="edit('${esc(c.id)}')">Edit</button></td></tr>`).join('');
  $('calls').innerHTML = (S.calls || []).map(c => `<tr><td>${esc(c.when)}</td><td>${esc(c.name)}</td><td>${esc(c.status)}</td><td>${esc(c.promise)}</td><td>${c.seconds ? Math.round(c.seconds) + ' s' : ''}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">No calls yet</td></tr>';
  if (!$('langSel').options.length) $('langSel').innerHTML = (S.languages || []).map(l => `<option>${esc(l)}</option>`).join('');
}
function edit(id){
  editing = id; const c = S.customers.find(x => x.id === id) || {language: 'auto', loan_type: 'Personal Loan', phone: '+91'};
  $('edTitle').textContent = id ? 'Edit ' + c.name : 'New customer';
  for (const el of $('f').elements) { if (!el.name) continue; if (el.type === 'checkbox') el.checked = !!c[el.name]; else el.value = c[el.name] ?? ''; }
  document.querySelectorAll('.err').forEach(e => e.textContent = ''); $('edMsg').textContent = '';
  $('editor').hidden = false; $('editor').scrollIntoView({behavior: 'smooth'});
}
function closeEd(){ $('editor').hidden = true; editing = null; }
async function save(ev){
  ev.preventDefault(); const data = {};
  for (const el of $('f').elements) if (el.name) data[el.name] = el.type === 'checkbox' ? el.checked : el.value;
  const r = await api('save' + (editing ? '/' + editing : ''), data);
  document.querySelectorAll('.err').forEach(e => e.textContent = '');
  if (r.ok) { $('edMsg').textContent = 'Saved.'; closeEd(); refresh(); }
  else if (r.j.errors) { for (const [k, v] of Object.entries(r.j.errors)) { const e = document.querySelector(`[data-e="${k}"]`); if (e) e.textContent = v; } $('edMsg').textContent = 'Please fix the fields in red.'; }
  else $('edMsg').textContent = r.j.error || 'Could not save.';
}
async function callNow(id){
  $('msg').textContent = 'Starting the call…';
  const r = await api('call/' + id, {});
  $('msg').textContent = r.ok ? 'Calling: answer on the phone.' : (r.j.error || 'The call could not start.');
  setTimeout(refresh, 800);
}
refresh(); setInterval(refresh, 3000);
</script></body></html>"""
