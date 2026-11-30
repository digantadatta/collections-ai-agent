"""Make a Hindi or Hinglish sentence speakable by ONE voice.

Hinglish replies mix Devanagari with Roman-letter English words, amounts and dates. Piper's Hindi voice reads
Roman letters badly, and switching to the English voice mid-sentence sounds like two different people. So before
speaking, English words are rewritten in Devanagari ("company" -> "कंपनी"), digits become Hindi numbers
("8950" -> "आठ हज़ार नौ सौ पचास"), and dates become Hindi dates. Anything unknown stays Roman and is
spoken by the English voice, which is the rare exception rather than the rule.
"""

from __future__ import annotations

import re
from typing import Callable, Mapping, Optional

HI_UNITS = [
    "शून्य", "एक", "दो", "तीन", "चार", "पाँच", "छह", "सात", "आठ", "नौ", "दस", "ग्यारह", "बारह", "तेरह", "चौदह",
    "पंद्रह", "सोलह", "सत्रह", "अठारह", "उन्नीस", "बीस", "इक्कीस", "बाईस", "तेईस", "चौबीस", "पच्चीस", "छब्बीस",
    "सत्ताईस", "अट्ठाईस", "उनतीस", "तीस", "इकतीस", "बत्तीस", "तैंतीस", "चौंतीस", "पैंतीस", "छत्तीस", "सैंतीस",
    "अड़तीस", "उनतालीस", "चालीस", "इकतालीस", "बयालीस", "तैंतालीस", "चौवालीस", "पैंतालीस", "छियालीस", "सैंतालीस",
    "अड़तालीस", "उनचास", "पचास", "इक्यावन", "बावन", "तिरपन", "चौवन", "पचपन", "छप्पन", "सत्तावन", "अट्ठावन", "उनसठ",
    "साठ", "इकसठ", "बासठ", "तिरसठ", "चौंसठ", "पैंसठ", "छियासठ", "सड़सठ", "अड़सठ", "उनहत्तर", "सत्तर", "इकहत्तर",
    "बहत्तर", "तिहत्तर", "चौहत्तर", "पचहत्तर", "छिहत्तर", "सतहत्तर", "अठहत्तर", "उन्यासी", "अस्सी", "इक्यासी",
    "बयासी", "तिरासी", "चौरासी", "पचासी", "छियासी", "सत्तासी", "अट्ठासी", "नवासी", "नब्बे", "इक्यानवे", "बानवे",
    "तिरानवे", "चौरानवे", "पंचानवे", "छियानवे", "सत्तानवे", "अट्ठानवे", "निन्यानवे",
]


def number_to_hindi(n: int) -> str:
    """8950 -> 'आठ हज़ार नौ सौ पचास'."""
    if n < 0:
        return "ऋण " + number_to_hindi(-n)
    if n < 100:
        return HI_UNITS[n]
    parts = []
    for size, word in ((10_000_000, "करोड़"), (100_000, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        q, n = divmod(n, size)
        if q:
            parts.append(f"{number_to_hindi(q)} {word}")
    if n:
        parts.append(HI_UNITS[n])
    return " ".join(parts)


_ONES = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_TENS = {w: 10 * i for i, w in enumerate("_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()) if w != "_"}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100_000, "lakhs": 100_000, "crore": 10_000_000}
_ORD_BASE = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7, "eighth": 8, "ninth": 9,
    "tenth": 10, "eleventh": 11, "twelfth": 12, "thirteenth": 13, "fourteenth": 14, "fifteenth": 15,
    "sixteenth": 16, "seventeenth": 17, "eighteenth": 18, "nineteenth": 19, "twentieth": 20, "thirtieth": 30,
}
_NUMBER_WORDS = set(_ONES) | set(_TENS) | set(_SCALES)

MONTHS = {
    "january": "जनवरी", "february": "फ़रवरी", "march": "मार्च", "april": "अप्रैल", "may": "मई", "june": "जून",
    "july": "जुलाई", "august": "अगस्त", "september": "सितंबर", "october": "अक्टूबर", "november": "नवंबर",
    "december": "दिसंबर",
}
WEEKDAYS = {
    "monday": "सोमवार", "tuesday": "मंगलवार", "wednesday": "बुधवार", "thursday": "गुरुवार", "friday": "शुक्रवार",
    "saturday": "शनिवार", "sunday": "रविवार",
}

# Everyday call vocabulary. Lower-case keys. Words not listed here stay Roman and use the English voice.
WORDS = {
    "company": "कंपनी", "virtual": "वर्चुअल", "assistant": "असिस्टेंट", "call": "कॉल", "calls": "कॉल्स",
    "called": "कॉल", "calling": "कॉल", "record": "रिकॉर्ड", "recorded": "रिकॉर्ड", "recording": "रिकॉर्डिंग",
    "confirm": "कन्फ़र्म", "escalate": "एस्कलेट", "rupees": "रुपये", "rupee": "रुपया", "emi": "ई एम आई",
    "upi": "यू पी आई", "sms": "एस एम एस", "otp": "ओ टी पी", "link": "लिंक", "payment": "पेमेंट", "pay": "पे",
    "paid": "पेड", "loan": "लोन", "account": "अकाउंट", "amount": "अमाउंट", "date": "डेट", "security": "सिक्योरिटी",
    "check": "चेक", "okay": "ओके", "ok": "ओके", "sorry": "सॉरी", "thank": "थैंक", "thanks": "थैंक्स", "you": "यू",
    "please": "प्लीज़", "yes": "यस", "no": "नो", "hello": "हेलो", "hi": "हाय", "number": "नंबर", "pincode": "पिन कोड",
    "pin": "पिन", "code": "कोड", "bank": "बैंक", "overdue": "ओवरड्यू", "late": "लेट", "fee": "फ़ीस", "fees": "फ़ीस",
    "charges": "चार्जेस", "total": "टोटल", "due": "ड्यू", "expert": "एक्सपर्ट", "team": "टीम",
    "colleague": "कलीग", "customer": "कस्टमर", "service": "सर्विस", "support": "सपोर्ट", "mobile": "मोबाइल",
    "online": "ऑनलाइन", "app": "ऐप", "time": "टाइम", "good": "गुड", "morning": "मॉर्निंग", "evening": "ईवनिंग",
    "minutes": "मिनट", "minute": "मिनट", "personal": "पर्सनल", "matter": "मैटर", "verify": "वेरिफ़ाई",
    "verified": "वेरिफ़ाइड", "details": "डिटेल्स", "detail": "डिटेल", "birth": "बर्थ", "year": "ईयर",
    "partial": "पार्शियल", "part": "पार्ट", "full": "फ़ुल", "instalment": "इंस्टॉलमेंट", "installment": "इंस्टॉलमेंट",
    "today": "आज", "tomorrow": "कल", "strategy": "स्ट्रैटेजी", "customer": "कस्टमर", "finance": "फ़ाइनेंस",
    "now": "अभी", "again": "अगेन", "line": "लाइन", "sure": "श्योर", "right": "राइट", "fine": "फ़ाइन",
    "good": "गुड", "bye": "बाय", "goodbye": "गुडबाय", "welcome": "वेलकम", "problem": "प्रॉब्लम",
    "option": "ऑप्शन", "options": "ऑप्शन्स", "plan": "प्लान", "discount": "डिस्काउंट", "offer": "ऑफ़र",
    "message": "मैसेज", "phone": "फ़ोन", "email": "ईमेल", "address": "एड्रेस", "balance": "बैलेंस",
    "outstanding": "आउटस्टैंडिंग", "status": "स्टेटस", "update": "अपडेट", "request": "रिक्वेस्ट",
    "registered": "रजिस्टर्ड", "personal": "पर्सनल", "and": "और", "or": "या", "the": "द", "of": "ऑफ़",
}

WORDS.update({
    "whatsapp": "व्हाट्सऐप", "message": "मैसेज", "google": "गूगल", "paytm": "पेटीएम", "phonepe": "फ़ोनपे",
    "gpay": "जी पे", "netbanking": "नेट बैंकिंग", "card": "कार्ड", "branch": "ब्रांच", "salary": "सैलरी",
    "job": "जॉब", "office": "ऑफ़िस", "manager": "मैनेजर", "senior": "सीनियर", "case": "केस", "file": "फ़ाइल",
    "follow": "फ़ॉलो", "up": "अप", "promise": "प्रॉमिस", "note": "नोट", "noted": "नोटेड", "send": "सेंड",
    "virtual assistant": "वर्चुअल असिस्टेंट", "fine": "फ़ाइन", "great": "ग्रेट", "perfect": "परफ़ेक्ट",
})

# Letters said one by one, for acronyms nobody pronounces as a word (EMI, KYC, ATM).
_LETTER_NAMES = {
    "a": "ए", "b": "बी", "c": "सी", "d": "डी", "e": "ई", "f": "एफ़", "g": "जी", "h": "एच", "i": "आई", "j": "जे",
    "k": "के", "l": "एल", "m": "एम", "n": "एन", "o": "ओ", "p": "पी", "q": "क्यू", "r": "आर", "s": "एस", "t": "टी",
    "u": "यू", "v": "वी", "w": "डब्ल्यू", "x": "एक्स", "y": "वाई", "z": "ज़ेड",
}
_CLUSTERS = (("sh", "श"), ("ch", "च"), ("th", "थ"), ("ph", "फ़"), ("wh", "व"), ("ck", "क"), ("kh", "ख"),
             ("gh", "घ"), ("qu", "क्व"), ("x", "क्स"), ("b", "ब"), ("c", "क"), ("d", "ड"), ("f", "फ़"), ("g", "ग"),
             ("h", "ह"), ("j", "ज"), ("k", "क"), ("l", "ल"), ("m", "म"), ("n", "न"), ("p", "प"), ("q", "क"),
             ("r", "र"), ("s", "स"), ("t", "ट"), ("v", "व"), ("w", "व"), ("y", "य"), ("z", "ज़"))
_VOWELS = (("ee", "ी", "ई"), ("oo", "ू", "ऊ"), ("ea", "ी", "ई"), ("ai", "े", "ए"), ("ay", "े", "ए"),
           ("ou", "ाउ", "आउ"), ("ow", "ाउ", "आउ"), ("au", "ॉ", "ऑ"), ("a", "ा", "आ"), ("e", "े", "ए"),
           ("i", "ि", "इ"), ("o", "ो", "ओ"), ("u", "ु", "उ"))


def roman_to_devanagari(word: str) -> str:
    """A rough phonetic spelling of an English word in Devanagari ("WhatsApp" -> "वाट्साप"), so the Hindi voice says it
    instead of a second, English voice cutting in mid-sentence. Known words use the dictionary above."""
    low = word.lower()
    if low in WORDS:
        return WORDS[low]
    if word.isupper() and len(word) <= 5:
        return " ".join(_LETTER_NAMES.get(ch, ch) for ch in low)
    out, i, pending = [], 0, False        # pending: the last thing written was a bare consonant
    while i < len(low):
        for key, matra, independent in _VOWELS:
            if low.startswith(key, i):
                out.append(matra if pending else independent)
                pending, i = False, i + len(key)
                break
        else:
            for key, letter in _CLUSTERS:
                if low.startswith(key, i):
                    if pending:
                        out.append("्")          # consonant cluster: join with a halant
                    out.append(letter)
                    pending, i = True, i + len(key)
                    if i < len(low) and low[i] == low[i - 1] and low[i] not in "aeiou":
                        i += 1                    # doubled consonant ("pp") is said once
                    break
            else:
                i += 1
    return "".join(out)


def devanagari_to_bengali(text: str) -> str:
    """The Bengali block mirrors the Devanagari one 0x80 higher, so a Devanagari spelling becomes a Bengali one."""
    out = []
    for ch in text:
        code = ord(ch)
        if 0x0900 <= code <= 0x097F and ch not in "।॥":   # both scripts share the full stop (danda)
            special = {"व": "ভ", "़": "", "ॉ": "ো", "ऑ": "অ"}
            ch = special[ch] if ch in special else chr(code + 0x80)
        out.append(ch)
    return "".join(out)


def bengali_to_devanagari(text: str) -> str:
    """Bengali script -> Devanagari, so the agent's own (Hindi) voice can say a Bengali sentence. The customer then
    hears the same person all through the call, instead of a different Bengali voice cutting in. The blocks mirror
    each other 0x80 apart; a few letters are said differently in Bengali and are mapped by sound."""
    out: list[str] = []
    for i, ch in enumerate(text):
        code = ord(ch)
        if not 0x0980 <= code <= 0x09FF or ch in "।॥":
            out.append(ch)
            continue
        prev = text[i - 1] if i else ""
        nxt = text[i + 1] if i + 1 < len(text) else ""
        if ch == "়" and prev == "য":                 # য + nukta is য় ("y"), already written as य
            continue
        if ch == "য":                               # য is "j" (যদি = jodi), except as a ya-phala (্য) or য়
            out.append("य" if prev == "্" or nxt == "়" else "ज")
        elif ch == "য়":
            out.append("य")
        elif ch == "ৎ":
            out.append("त्")
        elif ch == "ড়":
            out.append("ड़")
        elif ch == "ঢ়":
            out.append("ढ़")
        elif ch == "ৗ":                               # au length mark
            out.append("ौ")
        elif 0x09E6 <= code <= 0x09EF:               # Bengali digits
            out.append(str(code - 0x09E6))
        else:
            out.append(chr(code - 0x80))
    return "".join(out)


_TOKEN = re.compile(r"[A-Za-z][A-Za-z'’]*|\d[\d,]*(?:\.\d+)?|[^A-Za-z\d]+")


def _num_run_value(words: list[str]) -> int:
    total = current = 0
    for w in words:
        if w in _ONES:
            current += _ONES[w]
        elif w in _TENS:
            current += _TENS[w]
        elif w == "hundred":
            current = (current or 1) * 100
        else:
            total += (current or 1) * _SCALES[w]
            current = 0
    return total + current


def _ordinal_value(words: list[str]) -> Optional[int]:
    """['twenty','first'] -> 21, ['fifteenth'] -> 15."""
    if len(words) == 1 and words[0] in _ORD_BASE:
        return _ORD_BASE[words[0]]
    if len(words) == 2 and words[0] in _TENS and words[1] in _ORD_BASE and _ORD_BASE[words[1]] < 10:
        return _TENS[words[0]] + _ORD_BASE[words[1]]
    return None


def has_devanagari(text: str) -> bool:
    return bool(re.search(r"[ऀ-ॿ]", text))


def rewrite_speech(text: str, extra: Optional[Mapping[str, str]], number_fn: Callable[[int], str],
                   months: Mapping[str, str], weekdays: Mapping[str, str], words: Mapping[str, str],
                   currency_signs: tuple[str, ...] = ("₹", "Rs.")) -> str:
    """The shared rewriter behind Hindi and Bengali speech: names, ISO dates, digits, number words, months,
    weekdays and everyday English words all become words of the target language. Unknown words stay Roman."""
    month_list = list(months.values())

    def iso_date(match: "re.Match[str]") -> str:
        month, day = int(match.group(2)), int(match.group(3))
        if 1 <= month <= 12 and 1 <= day <= 31:
            return f"{number_fn(day)} {month_list[month - 1]}"
        return match.group(0)

    # Names first, longest phrase first ("Diganta Finance" -> "दिगंत फ़ाइनेंस").
    for phrase in sorted(extra or {}, key=len, reverse=True):
        text = re.sub(rf"(?<![A-Za-z]){re.escape(phrase)}(?![A-Za-z])", extra[phrase], text, flags=re.IGNORECASE)
    text = re.sub(r"(?<!\d)(\d{4})-(\d{2})-(\d{2})(?!\d)", iso_date, text)      # 2026-11-28 -> 28 नवंबर
    for sign in currency_signs:
        text = text.replace(sign, " ")
    text = re.sub(r"(\d[\d,]*)(?:\.\d+)?", lambda m: " " + number_fn(int(m.group(1).replace(",", ""))) + " ", text)

    tokens = _TOKEN.findall(text)
    out: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        low = tok.lower()
        if low.isalpha() and tok.isascii():
            # A run of number words ("eight thousand nine hundred fifty") or an ordinal ("twenty first").
            j, run = i, []
            while j < len(tokens):
                w = tokens[j].lower()
                if w in _NUMBER_WORDS or w in _ORD_BASE:
                    run.append(w)
                    j += 1
                elif re.fullmatch(r"[\s-]+", tokens[j]) and j + 1 < len(tokens) and (
                        tokens[j + 1].lower() in _NUMBER_WORDS or tokens[j + 1].lower() in _ORD_BASE
                        or (tokens[j + 1].lower() == "and" and j + 3 < len(tokens)
                            and tokens[j + 3].lower() in _NUMBER_WORDS)):
                    j += 1
                elif w == "and" and run and j + 2 < len(tokens) and tokens[j + 2].lower() in _NUMBER_WORDS:
                    j += 1
                else:
                    break
            if run:
                ordinal = _ordinal_value(run) if any(w in _ORD_BASE for w in run) else None
                if ordinal is not None:
                    out.append(number_fn(ordinal))
                    i = j
                    continue
                if not any(w in _ORD_BASE for w in run):
                    out.append(number_fn(_num_run_value(run)))
                    i = j
                    continue
            if low in months:
                out.append(months[low])
            elif low in weekdays:
                out.append(weekdays[low])
            elif low in words:
                out.append(words[low])
            else:
                out.append(tok)               # unknown: stays Roman, spoken by the English voice
        else:
            out.append(tok)
        i += 1
    return re.sub(r"[ 	]+", " ", "".join(out)).strip()


def to_hindi_speech(text: str, extra: Optional[Mapping[str, str]] = None) -> str:
    """Rewrite English words, digits, amounts and dates in Devanagari. A no-op for text without Devanagari."""
    if not has_devanagari(text):
        return text
    return rewrite_speech(text, extra, number_to_hindi, MONTHS, WEEKDAYS, WORDS)
