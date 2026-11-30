"""Make a Bengali sentence speakable by the Bengali voice.

Same idea as ``hindi_speech``: English words, digits, amounts and dates inside a Bengali sentence are rewritten
in Bengali script, so one voice says all of it ("8950" -> "আট হাজার নয়শো পঞ্চাশ"). Anything unknown stays Roman and
is read by the English voice.
"""

from __future__ import annotations

import re
from typing import Mapping, Optional

from collector.hindi_speech import rewrite_speech

BN_UNITS = [
    "শূন্য", "এক", "দুই", "তিন", "চার", "পাঁচ", "ছয়", "সাত", "আট", "নয়", "দশ", "এগারো", "বারো", "তেরো", "চৌদ্দ",
    "পনেরো", "ষোলো", "সতেরো", "আঠারো", "উনিশ", "বিশ", "একুশ", "বাইশ", "তেইশ", "চব্বিশ", "পঁচিশ", "ছাব্বিশ",
    "সাতাশ", "আটাশ", "ঊনত্রিশ", "ত্রিশ", "একত্রিশ", "বত্রিশ", "তেত্রিশ", "চৌত্রিশ", "পঁয়ত্রিশ", "ছত্রিশ", "সাঁইত্রিশ",
    "আটত্রিশ", "ঊনচল্লিশ", "চল্লিশ", "একচল্লিশ", "বিয়াল্লিশ", "তেতাল্লিশ", "চুয়াল্লিশ", "পঁয়তাল্লিশ", "ছেচল্লিশ",
    "সাতচল্লিশ", "আটচল্লিশ", "ঊনপঞ্চাশ", "পঞ্চাশ", "একান্ন", "বাহান্ন", "তিপ্পান্ন", "চুয়ান্ন", "পঞ্চান্ন", "ছাপ্পান্ন",
    "সাতান্ন", "আটান্ন", "ঊনষাট", "ষাট", "একষট্টি", "বাষট্টি", "তেষট্টি", "চৌষট্টি", "পঁয়ষট্টি", "ছেষট্টি", "সাতষট্টি",
    "আটষট্টি", "ঊনসত্তর", "সত্তর", "একাত্তর", "বাহাত্তর", "তিয়াত্তর", "চুয়াত্তর", "পঁচাত্তর", "ছিয়াত্তর", "সাতাত্তর",
    "আটাত্তর", "ঊনআশি", "আশি", "একাশি", "বিরাশি", "তিরাশি", "চুরাশি", "পঁচাশি", "ছিয়াশি", "সাতাশি", "আটাশি",
    "ঊননব্বই", "নব্বই", "একানব্বই", "বিরানব্বই", "তিরানব্বই", "চুরানব্বই", "পঁচানব্বই", "ছিয়ানব্বই", "সাতানব্বই",
    "আটানব্বই", "নিরানব্বই",
]


def number_to_bengali(n: int) -> str:
    """8950 -> 'আট হাজার নয়শো পঞ্চাশ'."""
    if n < 0:
        return "ঋণ " + number_to_bengali(-n)
    if n < 100:
        return BN_UNITS[n]
    parts = []
    for size, word, glue in ((10_000_000, "কোটি", " "), (100_000, "লক্ষ", " "), (1000, "হাজার", " "), (100, "শো", "")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{number_to_bengali(q)}{glue}{word}")
    if n:
        parts.append(BN_UNITS[n])
    return " ".join(parts)


MONTHS = {
    "january": "জানুয়ারি", "february": "ফেব্রুয়ারি", "march": "মার্চ", "april": "এপ্রিল", "may": "মে", "june": "জুন",
    "july": "জুলাই", "august": "আগস্ট", "september": "সেপ্টেম্বর", "october": "অক্টোবর", "november": "নভেম্বর",
    "december": "ডিসেম্বর",
}
WEEKDAYS = {
    "monday": "সোমবার", "tuesday": "মঙ্গলবার", "wednesday": "বুধবার", "thursday": "বৃহস্পতিবার",
    "friday": "শুক্রবার", "saturday": "শনিবার", "sunday": "রবিবার",
}
WORDS = {
    "company": "কোম্পানি", "virtual": "ভার্চুয়াল", "assistant": "অ্যাসিস্ট্যান্ট", "call": "কল", "calls": "কল",
    "called": "কল", "calling": "কল", "record": "রেকর্ড", "recorded": "রেকর্ড", "recording": "রেকর্ডিং",
    "confirm": "কনফার্ম", "rupees": "টাকা", "rupee": "টাকা", "emi": "ই এম আই", "upi": "ইউ পি আই",
    "sms": "এস এম এস", "link": "লিংক", "payment": "পেমেন্ট", "pay": "পে", "paid": "পেইড", "loan": "লোন",
    "account": "অ্যাকাউন্ট", "amount": "অ্যামাউন্ট", "date": "তারিখ", "security": "সিকিউরিটি", "check": "চেক",
    "okay": "ঠিক আছে", "ok": "ঠিক আছে", "sorry": "দুঃখিত", "thank": "ধন্যবাদ", "thanks": "ধন্যবাদ",
    "please": "অনুগ্রহ করে", "yes": "হ্যাঁ", "no": "না", "hello": "হ্যালো", "number": "নম্বর", "pincode": "পিনকোড",
    "bank": "ব্যাংক", "overdue": "বকেয়া", "late": "দেরি", "fee": "ফি", "fees": "ফি", "total": "মোট",
    "due": "বকেয়া", "expert": "বিশেষজ্ঞ", "team": "টিম", "colleague": "সহকর্মী", "customer": "গ্রাহক",
    "today": "আজ", "tomorrow": "আগামীকাল", "now": "এখন", "finance": "ফাইন্যান্স", "minutes": "মিনিট",
    "minute": "মিনিট", "and": "এবং", "or": "অথবা",
}


def has_bengali(text: str) -> bool:
    return bool(re.search(r"[ঀ-৿]", text))


def to_bengali_speech(text: str, extra: Optional[Mapping[str, str]] = None) -> str:
    """Rewrite English words, digits, amounts and dates in Bengali script. A no-op for text without Bengali."""
    if not has_bengali(text):
        return text
    return rewrite_speech(text, extra, number_to_bengali, MONTHS, WEEKDAYS, WORDS)
