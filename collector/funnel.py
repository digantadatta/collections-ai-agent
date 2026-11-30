"""The phone link on the public internet, through Tailscale Funnel.

Funnel gives this PC a public HTTPS address (https://<machine>.<tailnet>.ts.net) with a real certificate, so a phone
anywhere opens the join page with no "not secure" warning and no router port forwarding. It is switched on only while
"Join from phone" is on, and off again when that switch goes off or the app closes. The secret code in the link stays
the only way in (see PhoneLink.ensure_strong_code).
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Optional

logger = logging.getLogger("collector.funnel")

_DEFAULT_EXE = Path(r"C:\Program Files\Tailscale\tailscale.exe")
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class FunnelError(RuntimeError):
    pass


def tailscale_exe() -> Optional[str]:
    found = shutil.which("tailscale")
    if found:
        return found
    return str(_DEFAULT_EXE) if _DEFAULT_EXE.exists() else None


def _run(args: list[str], timeout: float = 30) -> str:
    exe = tailscale_exe()
    if exe is None:
        raise FunnelError("Tailscale is not installed on this PC.")
    try:
        done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=timeout, creationflags=_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise FunnelError(f"tailscale {' '.join(args)} failed: {exc}") from exc
    if done.returncode != 0:
        raise FunnelError((done.stderr or done.stdout or f"tailscale exited with {done.returncode}").strip())
    return done.stdout


def public_host() -> str:
    """This PC's Tailscale name, e.g. "my-pc.tail1234.ts.net"."""
    status = json.loads(_run(["status", "--json"], timeout=15))
    me = status.get("Self") or {}
    if not me.get("Online"):
        raise FunnelError("Tailscale is not connected. Open Tailscale and sign in.")
    host = str(me.get("DNSName") or "").rstrip(".")
    if not host:
        raise FunnelError("Tailscale has no name for this PC (MagicDNS is off).")
    return host


def open_funnel(local_port: int) -> str:
    """Serve https://localhost:<local_port> (the phone link, with its own self-signed certificate) on the internet.
    Returns the public base URL."""
    host = public_host()
    _run(["funnel", "--bg", f"https+insecure://localhost:{local_port}"], timeout=45)
    logger.info("Tailscale Funnel on: https://%s -> https://localhost:%d", host, local_port)
    return f"https://{host}"


def close_funnel() -> None:
    try:
        _run(["funnel", "--https=443", "off"], timeout=20)
        logger.info("Tailscale Funnel off")
    except FunnelError as exc:
        if "handler does not exist" not in str(exc).lower():
            logger.warning("Could not switch Tailscale Funnel off: %s", exc)
