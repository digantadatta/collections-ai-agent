"""Dates the customer says, worked out in code, and dates and amounts said back in the customer's language.

A small local model is bad at calendars: in one call it kept offering the EMI's due date (already two weeks in the
past) and never understood "अगले सात तारीख को" (on the 7th of next month). So the session reads dates out of what
the customer said, checks them against today and the allowed window, and tells the model exactly what was meant.

Speech recognition often writes "सात" (seven) as "साथ" (with) and "तारीख" as "तरिक" / "तारिक", so those spellings
are understood too.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from typing import Optional

from collector import phonetic
from collector.hindi_speech import HI_UNITS, number_to_hindi

HI_MONTHS = ["जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून", "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर",
             "दिसंबर"]
HI_WEEKDAYS = ["सोमवार", "मंगलवार", "बुधवार", "गुरुवार", "शुक्रवार", "शनिवार", "रविवार"]

_MONTH_NAMES: dict[str, int] = {}
for _i, _name in enumerate(calendar.month_name[1:], start=1):
    _MONTH_NAMES[_name.lower()] = _i
    _MONTH_NAMES[_name[:3].lower()] = _i
_MONTH_NAMES["sept"] = 9
for _i, _spellings in enumerate((
        "जनवरी जैनवरी जेनवरी जनुअरी जैनुअरी जानेवारी जैनुवरी जनुवरी जैनूली जनवेदी जनुरी जैनुरी जनूरी",
        # February as people say it and Whisper writes it (from real calls: "फेवरुरी 12", "फेबरुरी बारा", "फैवरी")
        "फ़रवरी फरवरी फरबरी फ़ेब्रुअरी फेब्रुअरी फेब्रुवरी फेबरुरी फेबरूरी फेवरुरी फेवरूरी फेवररी फेवरिरी फेवरी फैवरी "
        "फ़ेवरी फेबरवरी फेब्रवरी फेबुरी", "मार्च", "अप्रैल अप्रेल", "मई", "जून", "जुलाई", "अगस्त",
        "सितंबर सितम्बर सेप्टेंबर सेप्टेम्बर", "अक्टूबर अक्तूबर अक्तोबर अक्टोबर ऑक्टोबर अक्टवर",
        "नवंबर नवम्बर नवेंबर नवेम्बर नोवेंबर नोवेम्बर नावंबर नॉवंबर नवमबर",
        "दिसंबर दिसम्बर डिसेंबर डिसेम्बर दिसमबर दिसमवर दिसेंबर डिसम्बर डिसमबर डिसंबर"), start=1):
    for _s in _spellings.split():
        _MONTH_NAMES[_s] = _i
for _i, _bn in enumerate(("জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর",
                          "অক্টোবর", "নভেম্বর", "ডিসেম্বর"), start=1):
    _MONTH_NAMES[_bn] = _i
_MONTH_NAMES.update({"জানুয়ারী": 1, "ডিসেম্বরে": 12, "জানুয়ারিতে": 1, "ডিসেম্বরের": 12})

_DAY_WORDS: dict[str, int] = {HI_UNITS[n]: n for n in range(1, 32)}
_DAY_WORDS.update({
    "पांच": 5, "छः": 6, "छे": 6, "छै": 6, "पन्द्रह": 15, "पन्द्र": 15, "पन्द्रा": 15, "पंद्रा": 15, "पंदरह": 15,
    "सोला": 16, "सत्रा": 17, "अठारा": 18, "उन्निस": 19, "इक्किस": 21, "पच्चिस": 25, "पचीस": 25, "तिस": 30,
    "ग्यारा": 11, "बारा": 12, "तेरा": 13, "चौदा": 14,
})
for _n, _w in enumerate(("first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth "
                         "thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth").split(),
                        start=1):
    _DAY_WORDS[_w] = _n
for _n, _w in enumerate("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                        "sixteen seventeen eighteen nineteen twenty".split(), start=1):
    _DAY_WORDS[_w] = _n
_DAY_WORDS.update({"thirtieth": 30, "thirty": 30, "thirty first": 31, "thirty-first": 31, "twenty first": 21,
                   "twenty-first": 21, "twenty second": 22, "twenty third": 23, "twenty fifth": 25})
# "साथ" (with) is how Whisper usually writes "सात" (seven). Only trusted right before "तारीख".
_TARIKH_ONLY = {"साथ": 7, "सात्त": 7, "शात": 7, "शाद": 7}   # "शात/शाद" = Bengali "সাত" heard in Hindi letters
# Bengali numbers, in Bengali script and as Whisper writes Bengali speech in Hindi letters.
from collector.bengali_speech import BN_UNITS  # noqa: E402
_DAY_WORDS.update({BN_UNITS[n]: n for n in range(1, 32)})
_DAY_WORDS.update({"ছ": 6, "ছয়": 6, "নয়": 9})

_TARIKH = (r"(?:तरिको|तारीखो|तारिखो|तारीको|तारिको|तारीख़?|तारिख|तारीक|तरीख|तरिक|तारिक|तरीक|तारिख़|तारीखे|तारिखे|तारीके|तारिके|tarikh|tareekh|tarik|"
           r"tareek|date|তারিখ|তারিখে|তারিখের|তারিক)")
_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789")
_NEXT_MONTH = re.compile(r"अगले\s*महीने|अगला\s*महीना|next\s*month|agle\s*mahine|পরের\s*মাসে", re.IGNORECASE)

_WORD = re.compile(r"[\wऀ-ॿঀ-৿]+")
# A day number glued to "तारीख": "सात्तरिक", "सातारीख", "पाँचतारीख".
_GLUED_DAY = re.compile(r"^(एक|दो|तीन|चार|पाँच|पांच|छह|सात|साथ|आठ|नौ|दस|पंद्रह|बीस|पच्चीस|तीस)्?(?:त्?)?"
                        r"(?:तारीख|तारिख|तरिक|तारिक|तरीख|तारीक|ारीख|ारिख|रिक|रीख)[ोेा]?$")
_TARIKH_WORD = re.compile(_TARIKH + r"$", re.IGNORECASE)


def _day_at(words: list[str], i: int, tarikh: bool = False) -> tuple[Optional[int], int]:
    """(day, number of words used) for a day of the month starting at words[i]."""
    if i >= len(words):
        return None, 0
    w = words[i].lower()
    m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?", w)
    if m:
        value = int(m.group(1))
        return (value, 1) if 1 <= value <= 31 else (None, 0)
    if i + 1 < len(words) and f"{w} {words[i + 1].lower()}" in _DAY_WORDS:   # "twenty first"
        return _DAY_WORDS[f"{w} {words[i + 1].lower()}"], 2
    if w in _DAY_WORDS:
        return _DAY_WORDS[w], 1
    if tarikh and w in _TARIKH_ONLY:
        return _TARIKH_ONLY[w], 1
    if tarikh and phonetic.is_five(w):
        return 5, 1
    return None, 0


def _month_of(word: str) -> Optional[int]:
    word = word.lower().strip(".,")
    return _MONTH_NAMES.get(word) or phonetic.month_by_sound(word)


def _safe_date(year: int, month: int, day: int) -> Optional[date]:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _day_of_month(day: int, today: date, next_month: bool) -> Optional[date]:
    """'7 तारीख': the next 7th from today (this month if still ahead, else next month)."""
    year, month = today.year, today.month
    if next_month or day < today.day:
        month += 1
        if month == 13:
            year, month = year + 1, 1
    return _safe_date(year, month, day)


def _with_month(day: int, month: int, today: date) -> Optional[date]:
    """'15 November': this year's, unless that is long gone (then next year's). A recent past date stays in the past
    so it can be pointed out kindly instead of silently moved a year ahead."""
    candidate = _safe_date(today.year, month, day)
    if candidate and candidate < today - timedelta(days=120):
        candidate = _safe_date(today.year + 1, month, day)
    return candidate


_RELATIVE = (
    (re.compile(r"\bday after tomorrow\b|परसों|परसो|\bparso[n]?\b|পরশু", re.IGNORECASE), 2),
    (re.compile(r"\btomorrow\b|\bkal\b|(?<![ऀ-ॿ])कल(?![ऀ-ॿ])|আগামীকাল|কাল", re.IGNORECASE), 1),
    (re.compile(r"\btoday\b|\baaj\b|(?<![ऀ-ॿ])आज(?![ऀ-ॿ])|আজ", re.IGNORECASE), 0),
)


_MERGED = re.compile(r"(?<!\d)(\d{1,2}),?00([1-9])(?=\s)")


def _split_merged(text: str) -> str:
    """Whisper writes "छह हज़ार आठ दिसंबर" as "6,008 दिसंबर": an amount and a day run together before a month."""
    for m in reversed(list(_MERGED.finditer(text))):
        following = _WORD.search(text, m.end())
        if following and _month_of(following.group(0)):
            text = text[:m.start()] + f"{m.group(1)}000 {m.group(2)}" + text[m.end():]
    return text


def _prepare(text: str) -> str:
    text = text.translate(_DIGITS)
    text = re.sub(r"(?<=\d),(?=\d{2,3}(?!\d))", "", text) if not _MERGED.search(text) else text
    text = _split_merged(text)
    return re.sub(r"(?<=\d),(?=\d{2,3}(?!\d))", "", text)       # "5,000" -> "5000"


def _says_next_month(words: list[str]) -> bool:
    low = [w.lower() for w in words]
    return any(phonetic.is_next_word(a) and phonetic.is_month_word(b) for a, b in zip(low, low[1:]))


def find_dates_at(text: str, today: date) -> list[tuple[int, int, date]]:
    """Every date the customer mentioned, as (start, end, date), in the order they said them."""
    text = _prepare(text)
    found: list[tuple[int, int, date]] = []

    def add(pos: int, end: int, when: Optional[date]) -> None:
        if when and not any(a <= pos < b for a, b, _d in found):
            found.append((pos, end, when))

    matches = list(_WORD.finditer(text))
    words = [m.group(0) for m in matches]
    next_month = bool(_NEXT_MONTH.search(text)) or _says_next_month(words)

    def end_of(k: int) -> int:
        return matches[min(k, len(matches) - 1)].end()

    i = 0
    while i < len(words):
        pos = matches[i].start()
        # "नवंबर 15", "December 7th", "December the 7th"
        month = _month_of(words[i])
        if month:
            j = i + 1 + (i + 1 < len(words) and words[i + 1].lower() == "the")
            day, used = _day_at(words, j)
            after = words[j + used] if day and j + used < len(words) else ""
            # "दिसंबर पाँच हज़ार": the number after the month is money, not a day
            if day and not (_THOUSAND.match(after.lower()) or phonetic.is_thousand(after) or _HUNDRED.match(after)):
                if not (after and _month_of(after)):          # "जनवरी, सात दिसंबर": the day belongs to the next month
                    add(pos, end_of(j + used - 1), _with_month(day, month, today))
                    i = j + used
                    continue
            i += 1
            continue
        glued_day = _GLUED_DAY.match(words[i])
        if glued_day:                          # "सात्तरिक" = "सात तारीख" run together
            day, used = _DAY_WORDS.get(glued_day.group(1)) or _TARIKH_ONLY.get(glued_day.group(1)), 1
            if day:
                month = _month_of(words[i + 1]) if i + 1 < len(words) else None
                add(pos, end_of(i + bool(month)), _with_month(day, month, today) if month
                    else _day_of_month(day, today, next_month))
            i += 1
            continue
        day, used = _day_at(words, i, tarikh=True)
        if not day:
            i += 1
            continue
        j = i + used
        if j < len(words) and words[j].lower() == "of":
            j += 1
        month = _month_of(words[j]) if j < len(words) else None
        is_tarikh = j < len(words) and (_TARIKH_WORD.match(words[i + used]) or phonetic.is_tarikh(words[i + used]))
        if month:                                   # "15 नवंबर", "7th of December", "साथ दिसंबर" (= सात)
            add(pos, end_of(j), _with_month(day, month, today))
            i = j + 1
        elif is_tarikh:                             # "सात तारीख", "साथ तरिक", "12th date", "7 तारीख दिसंबर"
            month = _month_of(words[j + 1]) if j + 1 < len(words) else None
            add(pos, end_of(j + bool(month)), _with_month(day, month, today) if month
                else _day_of_month(day, today, next_month))
            i = j + 1 + bool(month)
        else:
            i += used
    for pattern, offset in _RELATIVE:
        for m in pattern.finditer(text):
            add(m.start(), m.end(), today + timedelta(days=offset))
    return sorted(found)


def find_dates(text: str, today: date) -> list[date]:
    unique: list[date] = []
    for _start, _end, when in find_dates_at(text, today):
        if when not in unique:
            unique.append(when)
    return unique


def find_lone_months(text: str, today: date) -> list[date]:
    """Months named without a day ("जनवरी में"), as the first day of that month."""
    text = _prepare(text)
    spans = [(a, b) for a, b, _d in find_dates_at(text, today)]
    out: list[date] = []
    for m in _WORD.finditer(text):
        month = _month_of(m.group(0))
        if month and not any(a <= m.start() < b for a, b in spans):
            out.append(date(today.year + (1 if month < today.month else 0), month, 1))
    return out


# -- amounts the customer says ------------------------------------------------------------------------------------

_HI_NUM = {w: n for n, w in enumerate(HI_UNITS) if n}
_HI_NUM.update({BN_UNITS[n]: n for n in range(1, 100)})
_HI_NUM.update({"पाछे": 5, "पाचे": 5, "पांचे": 5, "पाँचे": 5, "पाछ": 5,   # misheard पाँच
                "पांच": 5, "पाच": 5, "छः": 6, "छे": 6, "डेढ़": 1.5, "ढाई": 2.5, "साढ़े": 0.5,
                "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                "ten": 10, "twenty": 20, "fifty": 50})
_THOUSAND = re.compile(r"^(?:हज़ार|हजार|हाजार|हज़ारी|हजारी|हाज़ार|हजर|हज़र|हाजर|जर|जार|ज़ार|thousand|k|হাজার)$",
                       re.IGNORECASE)   # "जर": Whisper's "पाछे जर" for पाँच हज़ार
_HUNDRED = re.compile(r"^(?:सौ|hundred|শো|শ|শত)$", re.IGNORECASE)
# Words right after a number that make it money, not a year: "2000 रुपये", "2000 दूंगा", "2000 दे दूँगा", "2000 भरूँगा".
_MONEY_AFTER = re.compile(r"(?:रुप|रूप|रु\b|rupee|rs\b|₹|টাকা|টকা|दू|दें|दे\b|दे\s|देन|देंग|दिय|भर|डाल|जमा|कर\s*दू|"
                          r"pay|give|দেব|দিব|দিতে|দেওয়া)", re.IGNORECASE)
_LAKH = re.compile(r"^(?:लाख|lakh|lakhs)$", re.IGNORECASE)
# Whisper glues and garbles "पाँच हज़ार" into one word: "पाच्छाजारी", "पासचचाजार", "पाज्चाजारी". Such a word starts
# with the number and ends in "-जार/-जारी".
_GLUED_THOUSAND = re.compile(r"^(?P<num>पाँ?च?|पांच|पास|पाज|पाच|चार|तीन|दो|एक|छह?|सात|साथ|आठ|नौ|दस)"
                             r"[्]?[ऀ-ॿ]{0,4}?(?:ज़|ज|झ)(?:ा?र[ीे]?|े)$")
_GLUED_EXTRA = {"पाचर": 5000, "पाँचर": 5000, "पांचर": 5000, "पाचार": 5000, "पाँचार": 5000, "चारर": 4000, "तिनर": 3000,
                "दोर": 2000, "सातर": 7000, "आठर": 8000}
_GLUED_VALUES = {"पा": 5, "पाँ": 5, "पाँच": 5, "पांच": 5, "पास": 5, "पाज": 5, "पाच": 5, "चार": 4, "तीन": 3, "दो": 2,
                 "एक": 1, "छ": 6, "छह": 6, "सात": 7, "साथ": 7, "आठ": 8, "नौ": 9, "दस": 10}


def find_amounts_at(text: str) -> list[tuple[int, int, int]]:
    """Rupee amounts in what the customer said, as (start, end, rupees): "पाँच हज़ार", "5,000", "five thousand", "5k",
    "5 जर", "पाच्छदर"."""
    text = _prepare(text)
    matches = list(re.finditer(r"[^\s,।!?]+", text))
    words = [m.group(0).strip(".").lower() for m in matches]
    found: list[tuple[int, int, int]] = []

    def thousand(word: str) -> bool:
        return bool(_THOUSAND.match(word)) or phonetic.is_thousand(word)

    i = 0
    while i < len(words):
        w = words[i]
        at = matches[i].start()
        number: Optional[float] = None
        if re.fullmatch(r"\d+(?:\.\d+)?k?", w):
            number = float(w.rstrip("k")) * (1000 if w[-1:] == "k" else 1)
            nxt = " ".join(words[i + 1:i + 3])
            # "1989" on its own is a year (a birth year), not money. But "मैं 2000 दूंगा" is two thousand rupees: in one
            # call this rule turned the customer's ₹2,000 offer into nothing, and the full amount was read back instead.
            if 1900 <= number <= 2099 and not _MONEY_AFTER.match(nxt):
                i += 1
                continue
        elif w in _HI_NUM:
            number = float(_HI_NUM[w])
        elif phonetic.is_five(w):
            number = 5.0
        else:
            glued = _GLUED_THOUSAND.match(w)
            value = (_GLUED_EXTRA.get(w) or phonetic.glued_thousands(w)
                     or (_GLUED_VALUES.get(glued.group("num"), 0) * 1000 if glued else 0))
            if value:
                found.append((at, matches[i].end(), int(value)))
            i += 1
            continue
        # Read on: "चार हज़ार चार सौ पचहत्तर", "five thousand two hundred"
        total, current, j, scaled = 0.0, number, i + 1, False
        while j < len(words):
            nxt = words[j]
            if thousand(nxt):
                total, current, scaled = total + current * 1000, 0.0, True
            elif _LAKH.match(nxt):
                total, current, scaled = total + current * 100_000, 0.0, True
            elif _HUNDRED.match(nxt):
                current, scaled = (current or 1) * 100, True
            elif nxt.endswith(("শো", "शो")) and nxt[:-2] in _HI_NUM:   # নয়শো = nine hundred, one word
                current += _HI_NUM[nxt[:-2]] * 100
            elif not scaled:
                break                          # "सात पाँच ...": two numbers side by side are not one amount
            elif nxt in _HI_NUM and not _HI_NUM[nxt] % 1:
                follows = words[j + 1] if j + 1 < len(words) else ""
                if _month_of(follows) or phonetic.is_tarikh(follows) or _TARIKH_WORD.match(follows):
                    break                      # "पाँच हज़ार सात दिसंबर": the seven is a day
                if total and (thousand(follows) or _LAKH.match(follows)):
                    break                      # "दो हजार दो हजार": the same amount said twice, not four thousand
                current += _HI_NUM[nxt]
            elif re.fullmatch(r"\d+", nxt) and float(nxt) < 1000:
                follows = words[j + 1] if j + 1 < len(words) else ""
                if _month_of(follows) or phonetic.is_tarikh(follows) or _TARIKH_WORD.match(follows):
                    break
                current += float(nxt)
            else:
                break
            j += 1
        value = int(total + current)
        if value >= 100:                       # "सात तारीख", "2 दिन" are not amounts
            found.append((at, matches[j - 1].end(), value))
        i = j
    return found


def find_amounts(text: str) -> list[int]:
    return [value for _start, _end, value in find_amounts_at(text)]


def offer_note(text: str, offer: dict, today: date, latest: date, minimum: int, overdue: int, lang: str) -> str:
    """Keep track of what the customer has offered so far (``offer`` is updated in place: a date from one turn and an
    amount from the next belong together) and tell the model exactly what it means and what to do."""
    dates = find_dates(text, today)
    amounts = [a for a in find_amounts(text) if a <= overdue * 20]
    future_dates = [d for d in dates if d >= today]
    if future_dates and future_dates[0] <= latest:
        offer["date"] = future_dates[0]
    elif dates and not offer.get("date"):
        offer["date_problem"] = dates[-1]
    if amounts:
        offer["amount"] = amounts[0]
    later_month = _later_month(text, latest)
    if not (dates or amounts or later_month):
        return ""
    when, amount = offer.get("date"), offer.get("amount")
    notes: list[str] = []
    if dates and not future_dates:
        notes.append(date_note(dates, today, latest, spoken_amount(amount or overdue, lang), lang))
    elif dates and future_dates[0] > latest:
        notes.append(date_note(future_dates[:1], today, latest, spoken_amount(amount or overdue, lang), lang))
    if amount is not None and amount < minimum:
        notes.append(f"The customer offered {spoken_amount(amount, lang)}. That is below the smallest part payment "
                     f"you may accept, {spoken_amount(minimum, lang)}. Acknowledge it kindly and ask whether they can "
                     f"manage {spoken_amount(minimum, lang)}.")
        amount = None
    if when and amount:
        part = amount < overdue
        rest = (f" The remaining {spoken_amount(overdue - amount, lang)} is still due; say a colleague will follow up "
                f"about it. Do not invent a date for the rest.") if part else ""
        notes.append(f"The customer's offer: {spoken_amount(amount, lang)} on {spoken_date(when, lang)} "
                     f"({when.isoformat()}). This IS allowed{' as a part payment' if part else ''}. Accept it: read "
                     f"back exactly this amount and date and ask them to confirm. When they say yes, call "
                     f"record_promise_to_pay with amount {amount}, promise_date {when.isoformat()} and "
                     f"customer_confirmed true. Do not change their amount or date and do not escalate.{rest}")
    elif when and not dates and not amounts:
        pass
    elif when:
        notes.append(date_note([when], today, latest, spoken_amount(overdue, lang), lang)
                     + f" If they cannot pay the full amount then, ask how much they can pay on that date (at least "
                       f"{spoken_amount(minimum, lang)}).")
    elif amount:
        notes.append(f"The customer offered {spoken_amount(amount, lang)}. That amount is allowed. Ask on which date, "
                     f"today or any day up to {spoken_date(latest, lang)}.")
    if later_month:
        notes.append(f"They also mentioned {later_month} for the rest. That is after the latest date you can accept "
                     f"({spoken_date(latest, lang)}), so do not promise it; a colleague will follow up about the rest.")
    return " ".join(n for n in notes if n)


def _later_month(text: str, latest: date) -> str:
    """'जनवरी में' when that month starts after the latest allowed date."""
    for word in _WORD.findall(text):
        month = _month_of(word)
        if month:
            year = latest.year + (1 if month < latest.month else 0)
            if date(year, month, 1) > latest:
                return f"{HI_MONTHS[month - 1]} ({calendar.month_name[month]})"
    return ""


# -- saying amounts and dates in the customer's language ---------------------------------------------------------

BN_MONTHS = ["জানুয়ারি", "ফেব্রুয়ারি", "মার্চ", "এপ্রিল", "মে", "জুন", "জুলাই", "আগস্ট", "সেপ্টেম্বর", "অক্টোবর",
             "নভেম্বর", "ডিসেম্বর"]


def spoken_date(d: date, lang: str) -> str:
    if lang in ("hi", "hinglish"):
        return f"{number_to_hindi(d.day)} {HI_MONTHS[d.month - 1]}"
    if lang == "bn":
        from collector.bengali_speech import number_to_bengali
        return f"{number_to_bengali(d.day)} {BN_MONTHS[d.month - 1]}"
    from collector.tools import say_date
    return say_date(d)


def spoken_amount(amount: float, lang: str, currency: str = "INR") -> str:
    if lang in ("hi", "hinglish") and currency == "INR":
        return f"{number_to_hindi(int(round(amount)))} रुपये"
    if lang == "bn" and currency == "INR":
        from collector.bengali_speech import number_to_bengali
        return f"{number_to_bengali(int(round(amount)))} টাকা"
    from collector.tools import say_amount
    return say_amount(amount, currency)


def spoken_days(days: int, lang: str) -> str:
    if lang in ("hi", "hinglish"):
        return f"{number_to_hindi(days)} दिन"
    from collector.tools import number_to_words
    return f"{number_to_words(days)} day{'s' if days != 1 else ''}"


def date_note(dates: list[date], today: date, latest: date, amount_spoken: str, lang: str) -> str:
    """Tell the model what the customer's date means and whether it can be accepted."""
    if not dates:
        return ""
    when = dates[-1]                       # the last date said is their answer
    said = spoken_date(when, lang)
    latest_said = spoken_date(latest, lang)
    if when < today:
        return (f"The customer mentioned {said} ({when.isoformat()}). That date is already in the PAST (today is "
                f"{today.isoformat()}). Never offer it. Kindly ask for a date from today up to {latest_said} "
                f"({latest.isoformat()}).")
    if when > latest:
        return (f"The customer offered to pay on {said} ({when.isoformat()}). That is later than the latest date you "
                f"can accept, {latest_said} ({latest.isoformat()}). Acknowledge it warmly, explain the latest you can "
                f"note is {latest_said}, and ask if they can manage it by then, or a part payment before that.")
    example = (f"So I'll note that you will pay {amount_spoken} on {said}, is that right?" if lang == "en" else
               f"তাহলে আমি লিখে রাখি, আপনি {said} {amount_spoken} দেবেন, ঠিক আছে?" if lang == "bn" else
               f"तो मैं नोट कर लूँ कि आप {said} को {amount_spoken} भरेंगे, ठीक है?")
    return (f"The customer offered to pay on {said} ({when.isoformat()}). That date IS allowed. Do not ask for an "
            f"earlier date again. Read it back and ask them to confirm, for example: \"{example}\" When they say yes, "
            f"call record_promise_to_pay with promise_date {when.isoformat()} and customer_confirmed true.")
