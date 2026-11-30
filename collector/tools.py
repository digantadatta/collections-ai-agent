"""Tools the collections agent can call during a call.

All business rules live here, in plain Python, so the language model can talk
but never decides what is allowed: identity must be verified before any loan
detail is shared, payment promises are range-checked against config, and a
do-not-call or dispute request is honoured immediately.
"""

from __future__ import annotations

import math
import re
from datetime import date, datetime, timedelta
from typing import Any, Optional

from collector.borrowers import BorrowerStore, append_jsonl, utc_now_iso
from collector.config import AppConfig
from collector.dates import spoken_amount, spoken_date, spoken_days

OUTCOMES = [
    "promise_to_pay",
    "callback_scheduled",
    "dispute",
    "refused",
    "wrong_person",
    "no_consent",
    "do_not_call",
    "escalated",
    "escalated_strategy",
    "identity_failed",
    "paid_already",
    "no_resolution",
]

# Tool schemas in the Ollama / OpenAI function-calling format.
TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "record_consent",
            "description": (
                "Record whether the person agreed to continue the call. Call this right after you asked "
                "'is this a good time to talk for a couple of minutes?' and they answered."
            ),
            "parameters": {
                "type": "object",
                "properties": {"consented": {"type": "boolean", "description": "True if they said yes or okay."}},
                "required": ["consented"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "verify_identity",
            "description": (
                "Check an identity answer the borrower gave. Call this once they have "
                "confirmed who they are and answered a security question."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "field": {"type": "string", "enum": ["birth_year", "pincode"]},
                    "value": {"type": "string", "description": "Digits the borrower said, e.g. 1989."},
                },
                "required": ["field", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_loan_details",
            "description": "Get the borrower's overdue amount and loan details. Only works after identity is verified.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_payment_options",
            "description": "Get the payment options the company allows for this borrower. Only after identity is verified. Never offer anything that is not returned here.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_promise_to_pay",
            "description": (
                "Record the borrower's promise to pay (PTP) an amount by a date. First read the amount and date "
                "back to them and get a clear yes, then set customer_confirmed true. Amount and date must follow "
                "get_payment_options."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "amount": {"type": "number", "description": "Rupees the borrower agrees to pay."},
                    "promise_date": {"type": "string", "description": "YYYY-MM-DD"},
                    "method": {"type": "string", "enum": ["upi", "netbanking", "card", "branch", "other"]},
                    "customer_confirmed": {"type": "boolean", "description": "True only after they said yes to your read-back."},
                },
                "required": ["amount", "promise_date", "customer_confirmed"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_payment_link",
            "description": "Send the borrower a payment link by SMS or WhatsApp. Only after identity is verified.",
            "parameters": {
                "type": "object",
                "properties": {"channel": {"type": "string", "enum": ["sms", "whatsapp"]}},
                "required": ["channel"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "schedule_callback",
            "description": "Schedule a call back at a time the borrower prefers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "callback_time": {"type": "string", "description": "Local date and time, YYYY-MM-DD HH:MM (24h)."},
                    "reason": {"type": "string"},
                },
                "required": ["callback_time"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_dispute",
            "description": "Log that the borrower disputes the amount or says they already paid. Collection pressure stops and a human reviews it.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "request_human_agent",
            "description": "Escalate to a human agent, for example for hardship, restructuring, complaints, or when the borrower asks for a person.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "escalate_to_strategy_expert",
            "description": (
                "Hand this case to the Customer Strategy expert. Use it when the customer keeps refusing to pay "
                "after you have kindly tried several different ways to help, or the case needs a specialist."
            ),
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string", "description": "Why they refuse and what you tried."}},
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "mark_do_not_call",
            "description": "The borrower asked to stop being called. Honour it immediately.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "end_call",
            "description": "End the call. Say goodbye in the same turn you call this. Always call it when the conversation is finished.",
            "parameters": {
                "type": "object",
                "properties": {
                    "outcome": {"type": "string", "enum": OUTCOMES},
                    "summary": {"type": "string", "description": "One or two sentences on what happened."},
                },
                "required": ["outcome"],
            },
        },
    },
]

_ONES = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def _below_hundred(n: int) -> str:
    if n < 20:
        return _ONES[n]
    word = _TENS[n // 10]
    return word if n % 10 == 0 else f"{word} {_ONES[n % 10]}"


def number_to_words(n: int) -> str:
    """Indian-style English words: lakh and crore, which borrowers actually say."""
    if n < 0:
        return "minus " + number_to_words(-n)
    if n < 100:
        return _below_hundred(n)
    parts: list[str] = []
    for unit, name in ((10_000_000, "crore"), (100_000, "lakh"), (1000, "thousand"), (100, "hundred")):
        if n >= unit:
            parts.append(f"{number_to_words(n // unit)} {name}")
            n %= unit
    if n:
        parts.append(_below_hundred(n))
    return " ".join(parts)


def say_amount(amount: float, currency: str = "INR") -> str:
    noun = "rupees" if currency == "INR" else currency
    whole = int(round(amount))
    return f"{number_to_words(whole)} {noun}"


def _ordinal(day: int) -> str:
    special = {1: "first", 2: "second", 3: "third", 5: "fifth", 8: "eighth", 9: "ninth",
               12: "twelfth", 20: "twentieth", 30: "thirtieth"}
    if day in special:
        return special[day]
    if day < 20:
        return number_to_words(day) + "th"
    tens, ones = divmod(day, 10)
    return f"{_TENS[tens]} {special.get(ones, number_to_words(ones) + 'th')}"


def say_date(d: date) -> str:
    return f"{_ordinal(d.day)} {d.strftime('%B')}"


def _digits(text: str) -> str:
    return re.sub(r"\D", "", str(text))


def short_date(d: date) -> str:
    """2nd Dec, 23rd Oct: how a collections agent would note it down."""
    suffix = "th" if 10 <= d.day % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
    return f"{d.day}{suffix} {d.strftime('%b')}"


def describe_remaining(remaining: Optional[dict[str, Any]]) -> str:
    """The rest of a part payment, e.g. 'rest ₹3,950 on 7th Jan (to confirm)'."""
    if not remaining or not remaining.get("amount"):
        return ""
    text = f"rest ₹{int(remaining['amount']):,}"
    if remaining.get("date"):
        text += f" on {short_date(date.fromisoformat(remaining['date']))}"
    elif remaining.get("month"):
        text += f" in {date.fromisoformat(remaining['month'] + '-01').strftime('%b')}"
    else:
        return text + ", date not given"
    return text + " (to confirm)"


def describe_status(outcome: str, promise: Optional[dict[str, Any]] = None,
                    callback: Optional[dict[str, Any]] = None,
                    remaining: Optional[dict[str, Any]] = None) -> str:
    """The human-readable status saved on the customer, e.g. 'PTP on 2nd Dec · ₹8,950'."""
    if outcome == "promise_to_pay" and promise:
        when = short_date(date.fromisoformat(promise["date"]))
        rest = describe_remaining(remaining)
        return f"PTP on {when} · ₹{int(promise['amount']):,}" + (f" · {rest}" if rest else "")
    if outcome == "callback_scheduled" and callback:
        when = datetime.strptime(callback["time"], "%Y-%m-%d %H:%M")
        return f"Callback on {short_date(when.date())}, {when.strftime('%I:%M %p').lstrip('0')}"
    return {
        "promise_to_pay": "PTP recorded",
        "callback_scheduled": "Callback scheduled",
        "dispute": "Dispute raised, under review",
        "refused": "Refused to pay",
        "wrong_person": "Wrong person, retry later",
        "no_consent": "Did not consent to talk, retry later",
        "do_not_call": "Do not call",
        "escalated": "Escalated to a human agent",
        "escalated_strategy": "Escalated to Customer Strategy expert",
        "identity_failed": "Identity check failed",
        "paid_already": "Says already paid, verify",
        "no_resolution": "No resolution, follow up",
        "declined": "Declined the call",
        "no_answer": "No answer",
        "borrower_hung_up": "Hung up, follow up",
        "max_duration": "Call timed out, follow up",
    }.get(outcome, outcome.replace("_", " ").capitalize())


def follow_up_date(outcome: str, today: date, promise: Optional[dict[str, Any]] = None,
                   callback: Optional[dict[str, Any]] = None) -> Optional[str]:
    """When someone should pursue this customer next. None means no automatic follow-up."""
    if outcome == "promise_to_pay" and promise:
        return (date.fromisoformat(promise["date"]) + timedelta(days=1)).isoformat()
    if outcome == "callback_scheduled" and callback:
        return callback["time"][:10]
    days = {"no_answer": 1, "declined": 1, "no_resolution": 1, "borrower_hung_up": 1, "max_duration": 1,
            "wrong_person": 1, "no_consent": 2, "refused": 2, "identity_failed": 2}.get(outcome)
    return (today + timedelta(days=days)).isoformat() if days else None


class ToolExecutor:
    """Executes tool calls for one call with one borrower."""

    def __init__(
        self,
        config: AppConfig,
        store: BorrowerStore,
        borrower_id: str,
        call_id: str,
        events_path: str = "data/events.jsonl",
        today: Optional[date] = None,
    ):
        self.config = config
        self.store = store
        self.borrower_id = borrower_id
        self.call_id = call_id
        self.events_path = events_path
        self._today = today

        self.consent: Optional[bool] = None   # None = not asked yet
        self.verified = False
        self.identity_attempts = 0
        self.identity_locked = False
        self.ended = False
        self.outcome: Optional[str] = None
        self.summary: str = ""
        self.promise: Optional[dict[str, Any]] = None
        self.remaining: Optional[dict[str, Any]] = None    # the rest of a part payment, as the customer stated it
        self.callback: Optional[dict[str, Any]] = None
        self.actions: list[dict[str, Any]] = []
        self.language: Optional[str] = None   # the language the call is in now; the session updates it on a switch

        # Signals the session reads to apply guardrails the model cannot be trusted with.
        self.refusal_count = 0
        self.abuse_count = 0
        self.dnc_requested = False
        self.escalated_strategy = False

    def _set_status(self, outcome: str) -> str:
        """Save the readable status on the customer right away, so it survives a crash."""
        text = describe_status(outcome, self.promise, self.callback, self.remaining)
        follow_up = follow_up_date(outcome, self.today(), self.promise, self.callback)
        self.store.update(self.borrower_id, status=outcome, status_text=text, next_follow_up=follow_up)
        return text

    def withdraw_promise(self) -> None:
        """They took their promise back: it must not stay in the books. The event log keeps that it was made."""
        if not self.promise:
            return
        gone, self.promise, self.remaining = self.promise, None, None
        if self.outcome == "promise_to_pay":
            self.outcome = None
        self.store.update(self.borrower_id, promise=None, remaining=None, status_text="Promise taken back on the call")
        self._log("promise_withdrawn", **gone)

    def final_status(self, outcome: str) -> tuple[str, str, Optional[str]]:
        """(outcome, status text, next follow-up date) once the call is over."""
        # A promise made on the call always wins over a vague ending.
        if self.promise and outcome in ("no_resolution", "refused", "borrower_hung_up", "max_duration"):
            outcome = "promise_to_pay"
        text = describe_status(outcome, self.promise, self.callback, self.remaining)
        return outcome, text, follow_up_date(outcome, self.today(), self.promise, self.callback)

    # -- helpers ------------------------------------------------------------

    @property
    def borrower(self) -> dict[str, Any]:
        borrower = self.store.get(self.borrower_id)
        assert borrower is not None
        return borrower

    def today(self) -> date:
        return self._today or self.config.calling.now().date()

    def lang(self) -> str:
        lang = self.language or self.borrower.get("language") or self.config.company.default_language
        if lang == "auto":       # Auto-detect opens in the default language (Hinglish)
            default = self.config.company.default_language
            lang = default if default != "auto" else "hinglish"
        return lang

    def _amount(self, value: float) -> str:
        return spoken_amount(value, self.lang(), self.config.company.currency)

    def _date(self, value: date) -> str:
        return spoken_date(value, self.lang())

    def _log(self, kind: str, **data: Any) -> None:
        record = {"call_id": self.call_id, "borrower_id": self.borrower_id, "kind": kind,
                  "at": utc_now_iso(), **data}
        self.actions.append(record)
        append_jsonl(self.events_path, record)

    def _need_verification(self) -> Optional[dict[str, Any]]:
        if self.verified:
            return None
        return {
            "success": False,
            "message": "The customer has not confirmed who they are and agreed to talk yet. Do not share any "
                       "loan information. Confirm you are speaking to the right person and ask if it is a good time "
                       "to talk, then call record_consent.",
        }

    def interest_until(self, when: date) -> int:
        """Simple interest on the overdue EMI from its due date to the day it is paid. 0 if no rate is on file: the agent
        never invents one. The late fee bears no interest."""
        b = self.borrower
        rate = float(b.get("interest_rate") or 0)
        try:
            days = (when - date.fromisoformat(str(b.get("due_date")))).days
        except ValueError:
            return 0
        return int(round(float(b["emi_amount"]) * rate * max(0, days) / 36500))

    def interest_on_rest(self, paid: int, paid_on: date, rest_on: date) -> int:
        """All the interest until the rest is paid: on the whole EMI until the first payment, then on what is left of it."""
        b = self.borrower
        left = max(0.0, float(b["emi_amount"]) - paid)
        rate = float(b.get("interest_rate") or 0)
        return self.interest_until(paid_on) + int(round(left * rate * max(0, (rest_on - paid_on).days) / 36500))

    def overdue_amount(self) -> int:
        b = self.borrower
        return int(b["emi_amount"] + b["late_fee"])

    def max_promise_date(self) -> date:
        pay = self.config.payment
        days = (
            pay.max_promise_days_severe
            if self.borrower["days_past_due"] > pay.severe_dpd
            else pay.max_promise_days
        )
        return self.today() + timedelta(days=days)

    def min_partial_amount(self) -> int:
        return math.ceil(self.overdue_amount() * self.config.payment.min_partial_percent / 100)

    # -- dispatch -------------------------------------------------------------

    def dispatch(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        handler = getattr(self, f"tool_{name}", None)
        if handler is None:
            return {"success": False, "message": f"Unknown tool: {name}"}
        try:
            result = handler(**(arguments or {}))
        except TypeError as exc:
            result = {"success": False, "message": f"Bad arguments for {name}: {exc}"}
        return result

    # -- tools ------------------------------------------------------------------

    def tool_record_consent(self, consented: bool = False) -> dict[str, Any]:
        self.consent = bool(consented)
        self._log("consent", consented=self.consent)
        if self.consent and not self.config.calling.require_security_check:
            self.verified = True              # no security question: name confirmed + consent is enough
            self._log("identity_verified", field="name_confirmed")
            return {"success": True,
                    "message": "Consent recorded. Do NOT ask for a year of birth, age, pincode or any ID. "
                               "Now call get_loan_details."}
        if self.consent:
            return {"success": True,
                    "message": "Consent recorded. Thank them, then ask for their year of birth as a quick "
                               "security check before you go on."}
        return {"success": True,
                "message": "They do not want to talk now. Say that is completely fine, offer to call back at a "
                           "time that suits them (schedule_callback), then end_call with outcome no_consent "
                           "(or callback_scheduled if you booked a time). Do not mention the loan."}

    def tool_verify_identity(self, field: str = "", value: str = "") -> dict[str, Any]:
        if self.verified:
            return {"success": True, "verified": True, "message": "Already verified."}
        if self.consent is not True:
            return {"success": False, "verified": False,
                    "message": "You do not have their consent to continue yet. Ask: is this a good time to "
                               "talk for a couple of minutes? Then call record_consent."}
        if self.identity_locked:
            return {"success": False, "verified": False,
                    "message": "Too many wrong answers. Politely say you cannot continue, "
                               "then call end_call with outcome identity_failed."}
        expected = _digits(self.borrower.get("verification", {}).get(field, ""))
        given = _digits(value)
        if expected and given and given == expected:
            self.verified = True
            self._log("identity_verified", field=field)
            return {"success": True, "verified": True, "message": "Identity verified. You may now discuss the loan."}

        self.identity_attempts += 1
        remaining = self.config.calling.max_identity_attempts - self.identity_attempts
        self._log("identity_failed_attempt", field=field, attempt=self.identity_attempts)
        if remaining <= 0:
            self.identity_locked = True
            return {"success": False, "verified": False,
                    "message": "Too many wrong answers. Politely say you cannot continue, "
                               "then call end_call with outcome identity_failed. Share nothing."}
        return {"success": False, "verified": False,
                "message": f"That does not match. {remaining} attempt(s) left. "
                           "Do not reveal the correct answer or hint at it."}

    def tool_get_loan_details(self) -> dict[str, Any]:
        blocked = self._need_verification()
        if blocked:
            return blocked
        b = self.borrower
        due = date.fromisoformat(b["due_date"])
        latest = self.max_promise_date()
        return {
            "success": True,
            "loan_type": b["loan_type"],
            "emi_amount": b["emi_amount"],
            "emi_amount_spoken": self._amount(b["emi_amount"]),
            "late_fee": b["late_fee"],
            "late_fee_spoken": self._amount(b["late_fee"]),
            "overdue_amount": self.overdue_amount(),
            "overdue_amount_spoken": self._amount(self.overdue_amount()),
            "due_date_spoken": self._date(due),
            "days_past_due": b["days_past_due"],
            "days_past_due_spoken": spoken_days(b["days_past_due"], self.lang()),
            "today": self.today().isoformat(),
            "latest_allowed_date": latest.isoformat(),
            "latest_allowed_date_spoken": self._date(latest),
            "note": "The due date has already passed. Never offer the due date or any date before today as a payment "
                    "date. Say the overdue amount using overdue_amount_spoken, then ask if they can pay it today.",
        }

    def tool_get_payment_options(self) -> dict[str, Any]:
        blocked = self._need_verification()
        if blocked:
            return blocked
        overdue = self.overdue_amount()
        minimum = self.min_partial_amount()
        latest = self.max_promise_date()
        return {
            "success": True,
            "today": self.today().isoformat(),
            "options": [
                {"id": "pay_in_full", "amount": overdue, "amount_spoken": self._amount(overdue),
                 "note": "Clears the overdue amount. Can be paid today or on any date up to the latest allowed date."},
                {"id": "part_payment", "min_amount": minimum, "min_amount_spoken": self._amount(minimum),
                 "note": "Smaller payment, at least this much, on or before the latest allowed date."},
            ],
            "latest_allowed_date": latest.isoformat(),
            "latest_allowed_date_spoken": self._date(latest),
            "other": "Late fee waivers or restructuring are not available from you. For hardship, "
                     "use request_human_agent.",
        }

    def tool_record_promise_to_pay(self, amount: float = 0, promise_date: str = "", method: str = "other",
                                   customer_confirmed: bool = False) -> dict[str, Any]:
        blocked = self._need_verification()
        if blocked:
            return blocked
        if customer_confirmed is not True:
            return {"success": False,
                    "message": "Not confirmed yet. Read the amount and date back to the customer, "
                               "get a clear yes, then call this again with customer_confirmed true."}
        try:
            amount_value = float(amount)
            when = date.fromisoformat(promise_date)
        except (TypeError, ValueError):
            return {"success": False, "message": "Need a numeric amount and a date in YYYY-MM-DD form."}
        if when < self.today():
            return {"success": False, "message": "That date is in the past. Ask for a date from today onwards."}
        if when > self.max_promise_date():
            return {"success": False,
                    "message": f"Too far away. The latest allowed date is {self._date(self.max_promise_date())}. "
                               "Ask for an earlier date, or offer a human agent."}
        if amount_value < self.min_partial_amount():
            return {"success": False,
                    "message": f"Too low. The minimum is {self._amount(self.min_partial_amount())}."}
        if amount_value > self.borrower["total_outstanding"]:
            return {"success": False, "message": "That is more than the total outstanding amount."}

        self.promise = {"amount": amount_value, "date": when.isoformat(), "method": method}
        rest = round(self.overdue_amount() - amount_value)
        self.remaining = self._remaining(rest) if rest > 0 else None    # a part payment always leaves a rest on record
        self.store.update(self.borrower_id, promise=self.promise, remaining=self.remaining)
        status = self._set_status("promise_to_pay")
        self._log("promise_to_pay", status_text=status, **self.promise)
        return {"success": True,
                "message": "Promise accepted and saved. Thank them warmly, offer the payment link, "
                           "remind them of the date, and say you will check in after.",
                "status_saved": status,
                "amount_spoken": self._amount(amount_value),
                "date_spoken": self._date(when)}

    def _remaining(self, amount: int, when: Optional[date] = None, month: Optional[date] = None) -> dict[str, Any]:
        stated = when or month
        return {"amount": amount, "date": when.isoformat() if when else None,
                "month": stated.strftime("%Y-%m") if stated else None,
                # What the customer said, not an approved extension: someone has to agree to a date past the limit.
                "within_limit": bool(when and when <= self.max_promise_date()),
                "status": "customer_stated" if stated else "date_not_given", "noted_at": utc_now_iso()}

    def record_remaining(self, when: Optional[date] = None, month: Optional[date] = None) -> Optional[dict[str, Any]]:
        """Note when the customer said they will pay the rest. Called by the session, never by the model."""
        if not self.promise:
            return None
        rest = round(self.overdue_amount() - self.promise["amount"])
        if rest <= 0:
            return None
        self.remaining = self._remaining(rest, when, month)
        self.store.update(self.borrower_id, remaining=self.remaining)
        self._set_status("promise_to_pay")
        self._log("remaining_noted", **self.remaining)
        return self.remaining

    def tool_send_payment_link(self, channel: str = "sms") -> dict[str, Any]:
        blocked = self._need_verification()
        if blocked:
            return blocked
        link = f"{self.config.payment.payment_link_base}{self.borrower['loan_id']}"
        self._log("payment_link_sent", channel=channel, link=link)
        return {"success": True, "message": f"Payment link sent by {channel} to the number on file."}

    def tool_schedule_callback(self, callback_time: str = "", reason: str = "") -> dict[str, Any]:
        try:
            when = datetime.strptime(callback_time.strip(), "%Y-%m-%d %H:%M")
        except ValueError:
            return {"success": False, "message": "Need the time as YYYY-MM-DD HH:MM in 24 hour format."}
        start, end = self.config.calling.window()
        if not (start <= when.time() <= end):
            return {"success": False,
                    "message": f"Calls are only made between {self.config.calling.window_start} and "
                               f"{self.config.calling.window_end}. Ask for a time in that window."}
        now = self.config.calling.now().replace(tzinfo=None)
        if when <= now or when > now + timedelta(days=14):
            return {"success": False, "message": "Pick a time in the future, within the next 14 days."}
        record = {"time": when.strftime("%Y-%m-%d %H:%M"), "reason": reason}
        self.callback = record
        self.store.update(self.borrower_id, callback=record)
        if not self.promise:   # never overwrite a promise with a callback
            self._set_status("callback_scheduled")
        self._log("callback_scheduled", **record)
        return {"success": True, "message": "Callback scheduled."}

    def tool_record_dispute(self, reason: str = "") -> dict[str, Any]:
        self.store.update(self.borrower_id, dispute={"reason": reason, "at": utc_now_iso()})
        self._set_status("dispute")
        self._log("dispute", reason=reason)
        return {"success": True,
                "message": "Dispute logged for human review. Do not push for payment. "
                           "Thank them, say the team will check and call back, then call end_call."}

    def tool_request_human_agent(self, reason: str = "") -> dict[str, Any]:
        self.store.update(self.borrower_id, escalation={"reason": reason, "at": utc_now_iso()})
        self._set_status("escalated")
        self._log("escalated", reason=reason)
        phone = self.config.company.support_phone
        return {"success": True,
                "message": "Escalation logged; a human will call back. "
                           + (f"They can also call {phone} themselves." if phone else "")}

    def tool_escalate_to_strategy_expert(self, reason: str = "") -> dict[str, Any]:
        team = self.config.persuasion.escalation_team
        self.escalated_strategy = True
        self.store.update(self.borrower_id,
                          escalation={"team": team, "reason": reason, "at": utc_now_iso()})
        self._set_status("escalated_strategy")
        self._log("escalated_strategy", team=team, reason=reason)
        return {"success": True,
                "message": f"Case forwarded to our {team}. Tell the customer calmly and kindly, without any "
                           f"threat, that you are forwarding their case to the {team}, who will look at it and "
                           "contact them. Thank them, say goodbye, and call end_call with outcome escalated_strategy."}

    def tool_mark_do_not_call(self, reason: str = "") -> dict[str, Any]:
        self.store.update(self.borrower_id, do_not_call=True)
        self.dnc_requested = True
        self._set_status("do_not_call")
        self._log("do_not_call", reason=reason)
        return {"success": True,
                "message": "Done. Apologise briefly, confirm they will not be called again by this "
                           "system, and call end_call with outcome do_not_call."}

    def tool_end_call(self, outcome: str = "no_resolution", summary: str = "") -> dict[str, Any]:
        if outcome not in OUTCOMES:
            outcome = "no_resolution"
        self.ended = True
        self.outcome = outcome
        self.summary = summary
        self._log("call_ended", outcome=outcome, summary=summary)
        return {"success": True, "message": "Call will end after you finish speaking."}
