"""Match Hindi words by how they SOUND, not by how speech recognition happened to spell them.

Whisper writes the same spoken word differently every time: "ठीक है" came out as "तीके", "तेके", "तेख ये", "तीक है";
"दिसंबर" as "दिसमबर", "दिसमपर", "दसमपर". Listing spellings never ends. The consonants stay nearly the same, so words are
compared by a consonant skeleton with the pairs Whisper mixes up (क/ख, ट/त/ठ/थ, ...) merged.
"""

from __future__ import annotations

import re

_GROUPS = {"कख": "k", "गघ": "g", "चछ": "c", "जझ": "j", "टठतथ": "t", "डढदध": "d", "नण": "n", "पफ": "p", "बभ": "b",
           "म": "m", "र": "r", "ल": "l", "व": "v", "शषस": "s"}
_SOUND = {ch: key for group, key in _GROUPS.items() for ch in group}     # य, ह, vowels and nasal signs carry no weight
_STRIP = ".,!?।॥\"'()-:;…"


def words(text: str) -> list[str]:
    return [w for w in (t.strip(_STRIP) for t in re.split(r"[\s,।]+", text.lower())) if w]


def skeleton(word: str) -> str:
    """'दिसमपर' -> 'dsmpr', 'तेख' -> 'tk'. Repeated sounds collapse. Non-Hindi letters are ignored."""
    out: list[str] = []
    for ch in word:
        key = _SOUND.get(ch)
        if key and (not out or out[-1] != key):
            out.append(key)
    return "".join(out)


# -- months, "तारीख", numbers ------------------------------------------------------------------------------------

_MONTH_SOUNDS = {"jnr": 1, "dsbr": 12, "ktbr": 10, "stbr": 9, "sptbr": 9, "sbtbr": 9}
_NOT_MONTHS = {"जानवर", "जनरल"}


def month_by_sound(word: str) -> int | None:
    if word in _NOT_MONTHS or len(word) < 4:
        return None
    key = skeleton(word).replace("v", "").replace("p", "b").replace("mb", "b")
    return _MONTH_SOUNDS.get(re.sub(r"(.)\1+", r"\1", key))


def is_tarikh(word: str) -> bool:
    """"तारीख" in any of its misspellings. Only meaningful right after a day number."""
    return word[:1] in "तट" and skeleton(word) == "trk"


def is_month_word(word: str) -> bool:
    """"महीने", "मन्त", "मंथ" (after "अगले" / "नेक्स्ट")."""
    return word[:1] == "म" and skeleton(word) in {"mn", "mnt", "mt"}


def is_next_word(word: str) -> bool:
    return word in {"अगले", "अगला", "अगली", "next"} or (word[:1] == "न" and skeleton(word) in {"nks", "nkst"})


def is_five(word: str) -> bool:
    return bool(re.match(r"^[पफ][ाॉ]", word)) and skeleton(word) == "pc"


def is_thousand(word: str) -> bool:
    """"हज़ार" and what is left of it after a number: "जर", "डर"."""
    return skeleton(word) in {"jr", "dr"} and len(word) <= 6


def glued_thousands(word: str) -> int | None:
    """"पाँच हज़ार" run together: "पाच्छदर", "पाचेर", "पाँचाजर", "पाचचाजार"."""
    key = skeleton(word)
    if re.match(r"^[पफ][ाॉ]", word) and re.fullmatch(r"p[cjs]+[jd]*r", key):
        return 5000
    m = re.fullmatch(r"(tn|d|cr|st|at|t|n|ds)jr", key)
    if m and len(word) >= 5:
        first = {"tn": 3, "d": 2, "cr": 4, "st": 7, "ds": 10}.get(m.group(1))
        return first * 1000 if first else None
    return None


# -- short answers -----------------------------------------------------------------------------------------------

_ACK = {"yes", "yeah", "yep", "ok", "okay", "sure", "fine", "done", "confirm", "confirmed", "correct", "right", "haan",
        "haa", "ha", "ji", "theek", "thik", "uh-huh", "हाँ", "हां", "हा", "हाँजी", "हांजी", "जी", "यस", "येस", "सही",
        "अच्छा", "पक्का", "बिल्कुल", "ज़रूर", "जरूर", "ओके", "डन", "হ্যাঁ", "হ্যা", "হাঁ", "জি", "ঠিক", "ওকে", "আচ্ছা",
        "অবশ্যই"}
_NOT_ACK = {"तक", "ताकि", "ताकी", "एक", "इक", "कि", "की", "का", "के", "को"}
_FILLER = {"है", "हैं", "ये", "यह", "ए", "अ", "आ", "अह", "अब", "अगे", "अगर", "अग", "अख", "अपी", "तो", "सर", "भाई", "बाई",
           "मैडम", "फिर", "चलो", "चलिए", "चलीए", "हम्म", "आछे", "আছে", "sir", "it", "take", "then", "and", "so", "huh",
           "uh", "um", "the", "hai"}
_THANKS = {"thanks", "thank", "you", "धन्यवाद", "शुक्रिया", "थैंक", "थैंक्यू", "यू", "तेंक्य", "तेंक्यू", "तांक्यू", "ধন্যবাদ"}
_NO = {"no", "nei", "nehi", "nahi", "nahin", "nope", "nah", "not", "नहीं", "नही", "नहि", "ना", "नाना", "नना", "नो", "না", "নাহ", "নয়"}
_ASKING = {"कब", "कैसे", "क्यों", "क्यूँ", "कितना", "कितने", "कौन", "क्या", "कहाँ", "किस", "किसली", "किसलिए", "when", "how", "why", "what", "who",
           "কবে", "কেন", "কত", "কী"}
_NO_PROBLEM = re.compile(r"(?:नो|no)\s*(?:इश\S*|issue|problem|प्रॉ\S*|प्रो\S*)|(?:दिक्कत|समस्या|प्रॉब्लम|बात)\s+नह\S+|"
                         r"সমস্যা নেই", re.IGNORECASE)
_HANG_UP = re.compile(r"फ़?ोन\s*(?:को\s*)?(?:रख|काट|कट|बंद)|रखता\s*हू|रखते\s*है|हैंग\s*(?:अप|अब|ऑफ)|हैंग़ब|हैंगअप|"
                      r"(?:कॉल|call)\s*(?:काट|कट|रख|cut|end)|\bhang up\b|(?:अप|ऑफ)\s*कर\s*(?:दी\S*|दो)\s*(?:ये\s*|यह\s*)?फ़?ोन|"
                      r"ফোন রাখ|রাখছি", re.IGNORECASE)


ASKING = _ASKING


def is_ack(word: str) -> bool:
    if word in _ACK:
        return True
    if word in _NOT_ACK:
        return False
    if re.match(r"^[चछ][ीि]क[ेै]?$", word):                                   # ठीक again: छीक, चीके (a real call, 30 Nov)
        return True
    if word[:1] in "टठतथ" and skeleton(word) == "tk" and len(word) <= 6:      # ठीक: तीके, तेके, तेख, तीक
        return True
    if word.startswith("ये") and skeleton(word) in {"s", "st"} and len(word) <= 5:            # yes: येश, येस्ट
        return True
    return word[:1] in "ओअआ" and skeleton(word) == "k" and len(word) <= 4     # ओके: अके, अखे, ओखे


def _is_bye_word(word: str) -> int:
    """How many "bye" syllables this word is: "बाय" 1, "बेबे" / "बैबे" / "बईबे" 2, "टाटा" 2."""
    if word in {"bye", "goodbye", "tata", "বাই", "bye-bye", "byebye", "bye-bye-bye"}:
        return 2
    if re.fullmatch(r"[टतठथ]ा[टतठथ]ा", word):
        return 2
    if re.fullmatch(r"(?:ब[ािीेैयईइएय़]*){1,3}", word):
        return min(2, word.count("ब"))
    return 0


def is_no(text: str) -> bool:
    """Starts with a no ("नहीं, ..."), or says nothing but no."""
    heard = words(_NO_PROBLEM.sub(" ", text))
    while heard and heard[0] in {"अ", "आ", "अह", "अरे", "uh", "um", "हम्म"}:
        heard.pop(0)
    return bool(heard) and heard[0] in _NO


def has_no(text: str) -> bool:
    heard = words(_NO_PROBLEM.sub(" ", text))
    # "ठीक है ना" ends in a tag, not a no
    return any(w in _NO for w in (heard[:-1] if heard and heard[-1] in {"ना", "न"} else heard))


def is_farewell(text: str) -> bool:
    """The customer is ending the call: "ओके बाय बाय", "ताटा बैबे", "फोन रखता हूँ". One stray "बाय"/"बाई" inside a
    sentence is usually "भाई", so everything else in a short answer must be small talk."""
    if _HANG_UP.search(text):
        return True
    heard = words(text)
    if not heard or len(heard) > 8:
        return False
    syllables = sum(_is_bye_word(w) for w in heard)
    small = all(_is_bye_word(w) or is_ack(w) or w in _FILLER or w in _THANKS for w in heard)
    return small and (syllables >= 2 or "बाय" in heard)


def is_question(text: str) -> bool:
    """A question, also when the question mark was lost or the word misheard ("कुन्सा कंपनी", "कहापे")."""
    heard = words(text)
    return "?" in text or any(w in _ASKING or re.match(r"^(?:कौन|कोन|कुन|कुईन|कहाँ|कहां|कहाप|किधर)", w) for w in heard)


def asks_company(text: str) -> bool:
    """"कौन सी कंपनी", "कुन्सा कंपनी", "कुईन्सा कंपनी"."""
    heard = words(text)
    return (any(re.match(r"^(?:कौन|कोन|कुन|कुईन)", w) for w in heard)
            and any(w[:1] == "क" and skeleton(w) in {"kpn", "kmpn"} for w in heard))


def is_confused(text: str) -> bool:
    """"समझ नहीं आया", "समजनी", "... मतलब?", "क्या बोल रहे हैं" / "क्या बोल्ट्रे है"."""
    heard = words(text)
    for i, w in enumerate(heard):
        following = heard[i + 1] if i + 1 < len(heard) else ""
        if skeleton(w).startswith("smj") and (skeleton(w) == "smjn" or following in _NO | {"नी", "नि"}):
            return True
        if w == "क्या" and skeleton(following).startswith("bl"):
            return True
    return bool(heard) and len(heard) <= 6 and heard[-1][:1] == "म" and skeleton(heard[-1]) in {"mtlp", "mtlb"}


_WEAK = {"अच्छा", "right", "सही", "আচ্ছা"}         # "I see": not a yes on its own
_NOTE_IT = re.compile(r"नोट\s*कर\s*(?:ली|लि|लो|लें|दी|दो)|लिख\s*(?:ली|लि|लो|लें|दी|दो)|लिखिए|पक्का|कन्फ़?र्म|"
                      r"\bnote (?:it|that)\b|\bwrite it\b|\bconfirm(?:ed)?\b|লিখে (?:রাখ|নি)|নোট কর", re.IGNORECASE)


def is_yes(text: str, same_terms: bool = False) -> bool:
    """A clear yes to a read-back, by sound. Only to be trusted straight after the agent read an offer back.

      * nothing but agreement:          "तीके", "आ, तीके, अपी", "ओके बाय बाय"
      * agreement at the very end:      "और बाकी जनवरी में, ठीक है"
      * told to write it down:          "हाँ ये नोट कर लीजिए, और ..."
      * agreement first, and they repeat the date or amount that was read back (same_terms)

    "हाँ" or "ठीक" at the start of some other sentence is NOT a yes: "हाँ बताइए, किस लिए फोन किया" once saved a promise
    for the full amount.
    """
    cleaned = _NO_PROBLEM.sub(" ", text)
    heard = words(cleaned)
    if not heard or is_question(text) or is_no(text):
        return False
    if _NOTE_IT.search(text) and not re.search(r"(?:नोट|लिख\S*)\s+(?:मत|नहीं)", text):
        return True
    if has_no(cleaned):
        return False
    if len(heard) > 1 and heard[-1] in {"ना", "न"}:
        heard.pop()                                   # "ठीक है ना": a tag, not a no
    if re.fullmatch(r"(?:yes[, ]+)?that(?:'s| is) (?:right|correct|fine|ok(?:ay)?)", " ".join(heard)):
        return True
    if not any(is_ack(w) and w not in _WEAK for w in heard):
        return False
    if all(is_ack(w) or w in _FILLER or w in _THANKS or _is_bye_word(w) for w in heard):
        return True
    if len(heard) <= 8 and all(is_ack(w) or w in _FILLER or w in _THANKS for w in heard[:2]) and _THANKS & set(heard):
        return True                                   # "ठीक है thank you ...": agreed, thanked, trailing off
    tail = [w for w in heard if w not in _FILLER]
    ends_agreed = bool(tail) and is_ack(tail[-1]) and tail[-1] not in _WEAK | {"जी", "हा", "ha", "ji"}
    starts_agreed = is_ack(heard[0]) and heard[0] not in _WEAK
    return ends_agreed or (starts_agreed and same_terms)


def is_explicit_yes(text: str) -> bool:
    """"हाँ" or "ठीक है", as opposed to a bare "ओके". "ओके बाय बाय" is how people leave a call: on its own it must not
    commit anyone to a payment, "ठीक है, बाय बाय" may."""
    return any(w in {"हाँ", "हां", "हा", "हाँजी", "हांजी", "yes", "yeah", "haan", "যস", "यस", "येस", "হ্যাঁ", "ঠিক"}
               or (is_ack(w) and w[:1] in "टठतथ") for w in words(text))


_WILL_PAY = re.compile(r"(?:कर|भर|दे|पे|भेज)\s*(?:ही\s*)?(?:द|ड)(?:[ूुेो]|ूँ|ूं|ें|ों)\S*|(?:करूँ|करूं|करुं|भरूँ|भरूं|भरुं|दूँगा|दूंगा|दूँगी|दूंगी|दोंगा|दुंगा)\S*|"
                       r"कर\s*देत[ाी]|\bi(?:'ll| will) (?:pay|do it)\b|\bwill pay\b|করে\s*দেব|দিয়ে\s*দেব|দেবো?\b", re.IGNORECASE)


def will_pay(text: str) -> bool:
    """"येस कर दूंदे", "भेजिए, कर दूँगा": they say they will do it. Only meaningful right after being asked to."""
    return bool(_WILL_PAY.search(text)) and not has_no(text) and not is_question(text)
