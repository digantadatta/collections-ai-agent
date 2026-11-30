"""Borrower records (seed file) plus mutable call state (state file)."""

from __future__ import annotations

import json
import re
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path, limit: int = 50) -> list[dict[str, Any]]:
    file_path = Path(path)
    if not file_path.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in file_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows[-limit:][::-1]  # newest first


LANGUAGES = ("auto", "hinglish", "hi", "en", "bn")   # auto: open in Hinglish, follow the customer


def validate_customer(data: dict[str, Any], require_security: bool = True) -> tuple[dict[str, Any], dict[str, str]]:
    """Check the customer form. Returns (clean record, {field: error}). Birth year and pincode are only required
    when the call asks a security question (calling.require_security_check)."""
    errors: dict[str, str] = {}
    clean: dict[str, Any] = {}

    def text(key: str, label: str, required: bool = False) -> str:
        value = str(data.get(key, "") or "").strip()
        if required and not value:
            errors[key] = f"{label} is required"
        return value

    def number(key: str, label: str, required: bool = True) -> float:
        raw = str(data.get(key, "") or "").replace(",", "").replace("₹", "").strip()
        if not raw:
            if required:
                errors[key] = f"{label} is required"
            return 0
        try:
            value = float(raw)
        except ValueError:
            errors[key] = f"{label} must be a number"
            return 0
        if value < 0:
            errors[key] = f"{label} cannot be negative"
        return value

    clean["name"] = text("name", "Name", required=True)
    clean["name_hi"] = text("name_hi", "Hindi name")
    clean["name_bn"] = text("name_bn", "Bengali name")
    phone = re.sub(r"[\s\-()]", "", text("phone", "Phone", required=True))
    if phone and not re.fullmatch(r"\+?\d{7,15}", phone):
        errors["phone"] = "Phone must be 7 to 15 digits, e.g. +919800000001"
    clean["phone"] = phone
    language = str(data.get("language", "auto")).strip().lower()
    clean["language"] = language if language in LANGUAGES else "auto"
    if data.get("demo"):
        clean["demo"] = True
    clean["loan_id"] = text("loan_id", "Loan ID", required=True)
    clean["loan_type"] = text("loan_type", "Loan type") or "Personal Loan"

    emi = number("emi_amount", "EMI amount")
    if "emi_amount" not in errors and emi <= 0:
        errors["emi_amount"] = "EMI amount must be more than zero"
    clean["emi_amount"] = int(round(emi))
    clean["late_fee"] = int(round(number("late_fee", "Late fee", required=False)))
    rate = number("interest_rate", "Interest rate", required=False)
    if "interest_rate" not in errors and rate > 60:
        errors["interest_rate"] = "Interest rate is per year, e.g. 18"
    if rate:
        clean["interest_rate"] = rate
    outstanding = number("total_outstanding", "Total outstanding")
    if "total_outstanding" not in errors and outstanding < emi:
        errors["total_outstanding"] = "Total outstanding cannot be less than the EMI"
    clean["total_outstanding"] = int(round(outstanding))

    due = text("due_date", "Due date", required=True)
    if due:
        try:
            date.fromisoformat(due)
        except ValueError:
            errors["due_date"] = "Use YYYY-MM-DD, e.g. 2026-11-15"
    clean["due_date"] = due

    birth_year = text("birth_year", "Birth year", required=require_security)
    if birth_year and not re.fullmatch(r"(19|20)\d{2}", birth_year):
        errors["birth_year"] = "Use a 4-digit year, e.g. 1989"
    pincode = text("pincode", "Pincode", required=require_security)
    if pincode and not re.fullmatch(r"\d{4,10}", pincode):
        errors["pincode"] = "Digits only, e.g. 400053"
    clean["verification"] = {"birth_year": birth_year, "pincode": pincode}
    clean["tester_persona"] = text("tester_persona", "Notes")
    return clean, errors


class BorrowerStore:
    """Customers in a JSON file; runtime changes (status, DNC, promises) in a state file."""

    def __init__(self, seed_path: str | Path, state_path: str | Path):
        self.seed_path = Path(seed_path)
        self.state_path = Path(state_path)
        self._lock = threading.Lock()
        self._seed: dict[str, dict[str, Any]] = {
            b["id"]: b for b in json.loads(self.seed_path.read_text(encoding="utf-8"))
        }

    def _load_state(self) -> dict[str, dict[str, Any]]:
        if not self.state_path.exists():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def _merged(self, borrower_id: str, state: dict[str, dict[str, Any]]) -> dict[str, Any]:
        merged = dict(self._seed[borrower_id])
        merged.setdefault("do_not_call", False)
        merged.setdefault("status", "pending")
        merged.setdefault("attempts", [])
        merged.update(state.get(borrower_id, {}))
        try:  # days overdue always follows the due date, so it never goes stale
            merged["days_past_due"] = max(0, (date.today() - date.fromisoformat(merged["due_date"])).days)
        except (KeyError, ValueError):
            merged.setdefault("days_past_due", 0)
        return merged

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            state = self._load_state()
            return [self._merged(bid, state) for bid in self._seed]

    def get(self, borrower_id: str) -> Optional[dict[str, Any]]:
        with self._lock:
            if borrower_id not in self._seed:
                return None
            return self._merged(borrower_id, self._load_state())

    def update(self, borrower_id: str, **fields: Any) -> dict[str, Any]:
        with self._lock:
            state = self._load_state()
            state.setdefault(borrower_id, {}).update(fields)
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            self.state_path.write_text(
                json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            return self._merged(borrower_id, state)

    def add_attempt(self, borrower_id: str, when_iso: Optional[str] = None) -> None:
        current = self.get(borrower_id) or {}
        attempts = list(current.get("attempts", []))
        attempts.append(when_iso or utc_now_iso())
        self.update(borrower_id, attempts=attempts)

    def _write_seed(self) -> None:
        self.seed_path.parent.mkdir(parents=True, exist_ok=True)
        self.seed_path.write_text(
            json.dumps(list(self._seed.values()), indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _next_id(self) -> str:
        numbers = [int(m.group(1)) for k in self._seed if (m := re.fullmatch(r"[A-Z]+(\d+)", k))]
        return f"C{(max(numbers) + 1 if numbers else 1):03d}"

    def upsert(self, record: dict[str, Any], borrower_id: Optional[str] = None) -> dict[str, Any]:
        """Add a new customer, or replace the details of an existing one (state is kept)."""
        with self._lock:
            bid = borrower_id if borrower_id in self._seed else self._next_id()
            record = {k: v for k, v in record.items() if k != "days_past_due"}
            self._seed[bid] = {"id": bid, **record}
            self._write_seed()
            return self._merged(bid, self._load_state())

    def delete(self, borrower_id: str) -> None:
        with self._lock:
            self._seed.pop(borrower_id, None)
            self._write_seed()
            state = self._load_state()
            if state.pop(borrower_id, None) is not None:
                self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def reset(self) -> None:
        with self._lock:
            if self.state_path.exists():      # kept aside: a reset once removed the only note of a promised remainder
                self.state_path.replace(self.state_path.with_name("state.before-reset.json"))
