"""A self-signed certificate for the phone link, made here with nothing but the standard library.

Phone browsers only give a web page the camera and microphone over HTTPS. A certificate for this PC's address on the home
Wi-Fi is made once (RSA 2048, SHA-256, valid 800 days, the address in subjectAltName) and kept in data\\phone_link. The phone
shows a one-time "not secure" warning, because nobody vouches for it; that is expected for a link inside your own network.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import ipaddress
import secrets
from pathlib import Path

_SMALL_PRIMES = [p for p in range(3, 2000) if all(p % d for d in range(2, int(p ** 0.5) + 1))]


def _probably_prime(n: int, rounds: int = 40) -> bool:
    if n < 2:
        return False
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    d, s = n - 1, 0
    while d % 2 == 0:
        d, s = d // 2, s + 1
    for _ in range(rounds):
        x = pow(secrets.randbelow(n - 3) + 2, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = pow(x, 2, n)
            if x == n - 1:
                break
        else:
            return False
    return True


def _prime(bits: int, e: int) -> int:
    while True:
        n = secrets.randbits(bits) | (3 << (bits - 2)) | 1      # top two bits set, so p*q has the full length
        if (n - 1) % e and _probably_prime(n):
            return n


# -- DER, just the parts a certificate needs -------------------------------------------------------------------------------

def _len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def _tlv(tag: int, body: bytes) -> bytes:
    return bytes([tag]) + _len(len(body)) + body


def _int(v: int) -> bytes:
    return _tlv(0x02, v.to_bytes(v.bit_length() // 8 + 1, "big"))


def _seq(*parts: bytes) -> bytes:
    return _tlv(0x30, b"".join(parts))


def _oid(dotted: str) -> bytes:
    nums = [int(x) for x in dotted.split(".")]
    body = bytearray()
    for v in [40 * nums[0] + nums[1]] + nums[2:]:
        chunk = [v & 0x7F]
        v >>= 7
        while v:
            chunk.append(0x80 | (v & 0x7F))
            v >>= 7
        body.extend(reversed(chunk))
    return _tlv(0x06, bytes(body))


def _bits(data: bytes) -> bytes:
    return _tlv(0x03, b"\x00" + data)


def _time(t: dt.datetime) -> bytes:
    if t.year < 2050:
        return _tlv(0x17, t.strftime("%y%m%d%H%M%SZ").encode())
    return _tlv(0x18, t.strftime("%Y%m%d%H%M%SZ").encode())


def _name(common: str) -> bytes:
    return _seq(_tlv(0x31, _seq(_oid("2.5.4.3"), _tlv(0x0C, common.encode()))))


def _ext(oid: str, value: bytes, critical: bool = False) -> bytes:
    return _seq(_oid(oid), b"\x01\x01\xff" if critical else b"", _tlv(0x04, value))


def _pem(kind: str, der: bytes) -> str:
    b64 = base64.b64encode(der).decode()
    return f"-----BEGIN {kind}-----\n" + "\n".join(b64[i:i + 64] for i in range(0, len(b64), 64)) + f"\n-----END {kind}-----\n"


_SHA256_RSA = _seq(_oid("1.2.840.113549.1.1.11"), b"\x05\x00")
_DIGEST_INFO = bytes.fromhex("3031300d060960864801650304020105000420")


def make_certificate(ip: str, bits: int = 2048, days: int = 800) -> tuple[str, str]:
    """(certificate PEM, private key PEM) for https://<ip>. Takes a second or two."""
    e = 65537
    while True:
        p, q = _prime(bits // 2, e), _prime(bits // 2, e)
        if p != q and (p * q).bit_length() == bits:
            break
    n, phi = p * q, (p - 1) * (q - 1)
    d = pow(e, -1, phi)

    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    name = _name(f"Collections Voice Agent phone link {ip}")
    alt_names = _tlv(0x87, ipaddress.ip_address(ip).packed) + _tlv(0x82, b"localhost")
    extensions = _tlv(0xA3, _seq(
        _ext("2.5.29.17", _seq(alt_names)),                               # subjectAltName: this PC's address
        _ext("2.5.29.19", _seq()),                                        # basicConstraints: not a CA
        _ext("2.5.29.15", _tlv(0x03, b"\x05\xa0"), critical=True),        # keyUsage: digitalSignature, keyEncipherment
        _ext("2.5.29.37", _seq(_oid("1.3.6.1.5.5.7.3.1"))),               # extendedKeyUsage: serverAuth
    ))
    spki = _seq(_seq(_oid("1.2.840.113549.1.1.1"), b"\x05\x00"), _bits(_seq(_int(n), _int(e))))
    tbs = _seq(_tlv(0xA0, _int(2)), _int(secrets.randbits(63) | 1), _SHA256_RSA, name,
               _seq(_time(now - dt.timedelta(days=1)), _time(now + dt.timedelta(days=days))), name, spki, extensions)

    k = (n.bit_length() + 7) // 8                                         # PKCS#1 v1.5 signature
    digest = _DIGEST_INFO + hashlib.sha256(tbs).digest()
    em = b"\x00\x01" + b"\xff" * (k - len(digest) - 3) + b"\x00" + digest
    signature = pow(int.from_bytes(em, "big"), d, n).to_bytes(k, "big")
    cert = _seq(tbs, _SHA256_RSA, _bits(signature))

    key = _seq(*(_int(v) for v in (0, n, e, d, p, q, d % (p - 1), d % (q - 1), pow(q, -1, p))))
    return _pem("CERTIFICATE", cert), _pem("RSA PRIVATE KEY", key)


def ensure_certificate(folder: Path, ip: str) -> tuple[Path, Path]:
    """The certificate for this address, made the first time (and again if the PC's address changed)."""
    folder.mkdir(parents=True, exist_ok=True)
    cert, key, made_for = folder / "cert.pem", folder / "key.pem", folder / "address.txt"
    try:
        current = made_for.read_text(encoding="utf-8").strip() == ip and cert.exists() and key.exists()
    except OSError:
        current = False
    if not current:
        cert_pem, key_pem = make_certificate(ip)
        key.write_text(key_pem, encoding="ascii")
        cert.write_text(cert_pem, encoding="ascii")
        made_for.write_text(ip, encoding="utf-8")
    return cert, key
