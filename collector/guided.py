"""The first minute of a call, run by code instead of by the language model.

A small local model is unreliable at the strict early steps (confirm the name, ask for consent, ask for the
birth year or pincode), especially in Hindi: it loops, mangles the wording and forgets to record consent.
These steps are short and rigid, so they are scripted here with correct wording. The model only takes over
once consent is recorded and identity is verified.
"""

from __future__ import annotations

import re
from typing import Any, Optional

_STRIP = ".,!?।\"'()-:;…"

_AFFIRM = {
    "yes", "yeah", "yep", "yup", "yea", "sure", "okay", "ok", "k", "fine", "speaking", "correct", "right", "absolutely",
    "go", "proceed", "tell", "haan", "han", "haa", "ha", "hanji", "haanji", "ji", "jee", "boliye", "boliyega",
    "bolo", "bataiye", "batao", "bataye", "sunao", "suniye", "theek", "thik", "achha", "accha", "kahiye", "sahi",
    "हाँ", "हां", "हा", "हाँजी", "हांजी", "जी", "बोलिए", "बोलिये", "बोलो", "बोलें", "बताइए", "बताईए", "बताइये",
    "बताओ", "यस", "येस", "यैस", "ओके", "ओके,", "राइट", "स्पीकिंग", "सुनाओ", "सुनिए", "ठीक", "अच्छा", "कहिए", "कहिये", "सही", "बोल",
    # Bengali
    "হ্যাঁ", "হ্যা", "হাঁ", "হ্যাঁজি", "জি", "জী", "ঠিক", "বলুন", "বলো", "বলেন", "ওকে", "অবশ্যই", "আচ্ছা", "ঠিকআছে",
    "শুনছি", "বলছি", "হ্যালো",
}
_NEGATE = {
    "no", "nope", "nah", "not", "never", "nahi", "nahin", "nai", "wrong", "galat", "busy", "later", "baad",
    "नहीं", "नही", "नहि", "गलत", "व्यस्त", "बिज़ी", "बिजी", "बाद",
    # Bengali
    "না", "নাহ", "নয়", "নেই", "ভুল", "ব্যস্ত", "পরে", "বিজি",
}
# "no problem" and friends are agreement even though they contain a negative word.
_NO_PROBLEM = re.compile(
    r"\bno (?:problem|worries|issue|issues)\b|\bnot a problem\b|\bproblem nahi\b|\bdikkat nahi\b|"
    r"दिक्कत नहीं|दिक्कत नही|प्रॉब्लम नहीं|प्रोब्लम नहीं|समस्या नहीं|कोई बात नहीं|"
    r"সমস্যা নেই|অসুবিধা নেই|কোনো সমস্যা নেই", re.IGNORECASE)

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९০১২৩৪৫৬৭৮৯", "01234567890123456789")
_DIGIT_WORDS = {
    "शून्य": "0", "जीरो": "0", "ज़ीरो": "0", "zero": "0", "एक": "1", "one": "1", "दो": "2", "two": "2", "तीन": "3",
    "three": "3", "चार": "4", "four": "4", "पाँच": "5", "पांच": "5", "five": "5", "छह": "6", "छः": "6", "छे": "6",
    "six": "6", "सात": "7", "seven": "7", "आठ": "8", "आत": "8", "eight": "8", "नौ": "9", "नाव": "9", "नव": "9",
    "nine": "9",
    "শূন্য": "0", "এক": "1", "দুই": "2", "তিন": "3", "চার": "4", "পাঁচ": "5", "ছয়": "6", "সাত": "7", "আট": "8",
    "নয়": "9",
}


def _tokens(text: str) -> list[str]:
    return [t.strip(_STRIP) for t in text.lower().split() if t.strip(_STRIP)]


# "नाना, अभी बोलिए, अभी मैं बाहर हूँ पर फ्री हूँ": the "ना" is "no, no, go ahead", not "no". Telling the agent to talk, or
# saying they are free, wins over a no-word in the same sentence.
_GO_AHEAD_NOW = re.compile(
    r"(?:अभी|अब|हाँ|हां)?\s*(?:बोलि[एये]|बोलो|बोलें|बताइ[एये]|बताओ|कहि[एये]|कहो)|(?:फ्री|फ़्री|free)\s*(?:हूँ|हूं|हु|हैं|है|hu|hoon|hun)|"
    r"बात\s*कर\s*(?:सकते|सकती|सकता)|टाइम\s*है|समय\s*है|\bgo ahead\b|\bi'?m free\b|\btell me\b|"
    r"বলুন|বলো|বলেন|ফ্রি\s*আছি|সময়\s*আছে", re.IGNORECASE)


def says_go_ahead(text: str) -> bool:
    """They tell the agent to carry on now ("अभी बोलिए", "मैं फ्री हूँ", "go ahead"), even with a "ना" in it."""
    # "नहीं अभी मत बोलो" (don't talk now) and "busy" / "later" are a no, whatever else is in the sentence.
    return bool(_GO_AHEAD_NOW.search(text)) and not re.search(
        r"मत\s*(?:बोल|बता|कह)|न\s*(?:बोल|बता)ें|बाद\s*में|बिज़ी|बिजी|व्यस्त|\blater\b|\bbusy\b|\bdon'?t\b|পরে|বলবেন\s*না|ব্যস্ত",
        text, re.IGNORECASE)


def is_negative(text: str) -> bool:
    if says_go_ahead(text):
        return False
    cleaned = _NO_PROBLEM.sub(" ", text)
    return any(t in _NEGATE for t in _tokens(cleaned))


_SOUNDS_YES = re.compile(r"^हा[ँंआओोगजी]{0,3}$")      # "हाओ", "हाग", "हागो", "हांजी": a soft or hoarse "हाँ"
_SAYS_YES_PHRASE = re.compile(r"हो\s*रही\s*है|हुरी\s*है|हो\s*सकती|हो\s*जाएगा|बोल\s*रहा\s*हूँ|बोल\s*रही\s*हूँ|"
                              r"হচ্ছে|বলছি|হ্যাঁ", re.IGNORECASE)


def is_affirmative(text: str) -> bool:
    # A hyphen joins words ("Ha-ha.", "हाँ-हाँ"). In one call a customer with a cough said "हाओ" and "हागो सक्थिय" (हाँ, हो
    # सकती है) and was asked the same question four times.
    tokens = [p for t in _tokens(text) for p in t.split("-") if p]
    return (any(t in _AFFIRM or _SOUNDS_YES.match(t) for t in tokens)
            or (bool(_SAYS_YES_PHRASE.search(text)) and not is_negative(text)))


def says_own_name(text: str, borrower: dict[str, Any]) -> bool:
    """Did the customer say their own name (in English or Hindi letters)?"""
    names = []
    for key in ("name", "name_hi", "name_bn"):
        names += [n.lower() for n in str(borrower.get(key) or "").split()]
    heard = _tokens(text)
    for name in names:
        if len(name) < 3:
            continue
        for word in heard:
            if word == name or (len(word) >= 4 and len(name) >= 4 and word[:4] == name[:4]):
                return True
    return False


_SOMEONE_ELSE = re.compile(
    r"(?:का|की|के)\s+(?:भाई|बहन|बेटा|बेटी|पिता|पापा|माँ|मां|मम्मी|पत्नी|वाइफ|पति|दोस्त|चाचा|मामा|नौकर)|घर (?:पर|पे|में) नहीं|"
    r"(?:बाहर|ऑफिस) (?:गए|गया|गई|गये)|(?:यहाँ|यहां) नहीं|\bnot (?:here|home|available|at home)\b|"
    r"\b(?:his|her|'s) (?:brother|sister|son|daughter|father|mother|wife|husband|friend)\b|"
    r"\b(?:he|she) is (?:not|out|away)\b|বাড়িতে নেই|(?:ভাই|বোন|স্ত্রী|স্বামী|বাবা|মা) বলছি", re.IGNORECASE)


def speaks_for_someone_else(text: str) -> bool:
    """"राहुल घर पर नहीं है", "मैं राहुल का भाई हूँ": the name is said, but it is not them. Nothing may be revealed."""
    return bool(_SOMEONE_ELSE.search(text))


def extract_verification(text: str) -> Optional[tuple[str, str]]:
    """Pull a birth year or a pincode out of what the customer said: ("birth_year", "1989") or ("pincode", ...)."""
    text = text.translate(_DEVANAGARI_DIGITS)
    text = " ".join(_DIGIT_WORDS.get(t.strip(_STRIP).lower(), t) for t in text.split())   # "एक नौ आठ नौ" -> "1 9 8 9"
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)                                    # "1,989" -> "1989"
    text = re.sub(r"(?<!\d)\d(?:[\s,.\-]+\d){3,5}(?!\d)",
                  lambda m: re.sub(r"[\s,.\-]", "", m.group(0)), text)                      # "1 9 8 9", "4, 0, 0" -> joined
    pin = re.search(r"(?<!\d)\d{6}(?!\d)", text)
    if pin:
        return "pincode", pin.group(0)
    year = re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", text)
    if year:
        return "birth_year", year.group(0)
    return None


# -- asking to change the language of the call ---------------------------------------------------------------------

_LANG_WORDS = {
    "en": re.compile(r"\benglish\b|\binglish\b|इंग्लिश|अंग्रेज़ी|अंग्रेजी|अँग्रेजी|ইংরেজি|ইংলিশ", re.IGNORECASE),
    "hi": re.compile(r"\bhindi\b|\bhindee\b|हिंदी|हिन्दी|हिंदि|হিন্দি", re.IGNORECASE),
    "bn": re.compile(r"\bbengali\b|\bbangla\b|\bbengoli\b|बंगाली|बांग्ला|बंगला|बांगला|बाँगला|बां?ग\s+ला|बंग्ला|बेंगुली|बेंगली|बेंगाली|बेंगोली|বাংলা|বাঙালি|বাঙলা", re.IGNORECASE),
}
# "please speak in English", "Hindi mein baat kijiye", "বাংলায় কথা বলুন", "हिंदी में बोलिए" ...
_LANG_CUE = re.compile(
    r"\b(?:speak|talk|say|reply|continue|switch|change|use|in|mein|me|main|baat|bol|bolo|boliye|kijiye|karo|please|"
    r"can you|could you|prefer)\b|में|मे|बात|बोल|कीजिए|करो|प्लीज|चाहता|चाता|बोज|बोझ|बुझ|बुज|আতা|কথা|বলুন|বলো|"
    r"বলেন|বলতে|করুন|পারেন|ভাষায়|বোঝ|য়$",
    re.IGNORECASE)


def detect_language_request(text: str) -> Optional[str]:
    """The customer asks to continue in another language. Returns "en", "hi" or "bn", or None.

    A language name counts as a request when the sentence is short, or when it is a medium-length sentence with a cue
    such as "speak", "in", "में", "বলুন". "English please" and "Hindi mein baat kijiye" are requests; a long sentence
    that only mentions a language ("I can speak Hindi but tell me about the loan") is not.
    """
    found = [lang for lang, pattern in _LANG_WORDS.items() if pattern.search(text)]
    if len(found) != 1:
        return None            # none, or several named: not a clear request
    words = len(text.split())
    if words <= 3 or (words <= 8 and _LANG_CUE.search(text)):
        return found[0]
    return None


# Bengali said aloud but written by Whisper in Hindi letters: "तुमी की बंगला बोज हो" (তুমি কি বাংলা বোঝো).
_BN_IN_DEVANAGARI = {"तुमी", "तुमि", "आमी", "आमि", "अमी", "आमार", "आमर", "तोमार", "आपनी", "आपनि", "कोथा", "कोता",
                     "बोझो", "बोजो", "बोज", "बुझी", "बुझि", "बुजी", "होबे", "कोरबो", "करबो", "देबो", "पारबो", "पारब",
                     "एकटू", "टाका", "बोलबेन", "बोलून", "कोरून", "आछे", "आछी", "नेई", "एखन", "एखोन", "अक्खन",
                     "गेछे", "होये", "बोलबो", "शुनुन", "तारीके", "तारिखे", "बांगाय", "बांग्लाय", "बांगलाय"}


# ... and Bengali that Whisper wrote in English letters: "Arre hai, akhon bolo ki bolbe" (আরে হ্যাঁ, এখন বলো কী বলবে).
_BN_IN_ROMAN = {"akhon", "ekhon", "bolbe", "bolben", "bolchen", "bolchi", "ami", "amar", "tumi", "tomar", "apni",
                "apnar", "kotha", "bujhi", "bujhte", "bujhlam", "achhe", "ache", "nai", "taka", "debo", "dibo", "korbo",
                "parbo", "hobe", "keno", "kothay", "bhalo", "shuno", "shunun", "bangla", "bolun", "korun", "jani"}


def sounds_bengali_roman(text: str) -> bool:
    """Two or more Bengali words written in English letters."""
    return len({w.strip(".,!?").lower() for w in text.split()} & _BN_IN_ROMAN) >= 2


_HINDI_WORDS = {"क्या", "है", "हैं", "आप", "मैं", "नहीं", "और", "हूँ", "मुझे", "रहे", "रहा", "रही", "का", "मेरा", "आपको"}


def sounds_hindi(text: str) -> bool:
    """Plainly Hindi, in a call that is in Bengali: they went back to Hindi ("क्या बोल रहे हैं आप?")."""
    return len({w.strip(".,!?।") for w in text.split()} & _HINDI_WORDS) >= 2 and not sounds_bengali(text)


def sounds_bengali(text: str) -> bool:
    """Two or more Bengali words written in Devanagari: the customer is speaking Bengali."""
    return len({w.strip(".,!?।") for w in text.split()} & _BN_IN_DEVANAGARI) >= 2


def first_name(borrower: dict[str, Any], lang_key: str) -> str:
    if lang_key == "bn":
        return str(borrower.get("name_bn") or borrower["name"])
    if lang_key == "en":
        return str(borrower["name"]).split()[0]
    return str(borrower.get("name_hi") or borrower["name"])   # Hindi: the full name, with "जी"


# Wording. Hindi is written in the feminine form; the session switches it to masculine for a male agent.
# It avoids gendered verbs wherever it can.
_LINES = {
    "restate_identity": {
        "en": "Am I speaking with {name}?",
        "hi": "क्या मेरी बात {name} जी से हो रही है?",
        "bn": "আমি কি {name}-এর সাথে কথা বলছি?",
    },
    "restate_consent": {
        "en": "Is this a good time to talk for a couple of minutes?",
        "hi": "क्या अभी दो मिनट बात करने का सही समय है?",
        "bn": "এখন কি দুই মিনিট কথা বলার ঠিক সময়?",
    },
    "restate_birth_year": {
        "en": "Could you tell me your year of birth?",
        "hi": "कृपया अपना जन्म वर्ष एक-एक अंक बोलकर बताइए।",
        "bn": "অনুগ্রহ করে আপনার জন্মসাল বলুন।",
    },
    "ask_identity_again": {
        "en": "Sorry, I didn't catch that. Am I speaking with {name}?",
        "hi": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई। क्या मेरी बात {name} जी से हो रही है?",
        "bn": "দুঃখিত, ঠিক শুনতে পাইনি। আমি কি {name}-এর সাথে কথা বলছি?",
    },
    # "Who are you? Why are you calling?" before they confirmed who they are: say who we are, never why (it could be
    # someone else on the line), and ask the pending question again.
    "who_identity": {
        "en": "I'm {agent}, the virtual assistant of {company}. I have an important matter to discuss with {name}. "
              "Am I speaking with {name}?",
        "hi": "मैं {company} से {agent} बोल रही हूँ, कंपनी की virtual assistant। मुझे {name} जी से एक ज़रूरी बात करनी है। "
              "क्या मेरी बात उन्हीं से हो रही है?",
        "bn": "আমি {company} থেকে {agent} বলছি, কোম্পানির ভার্চুয়াল অ্যাসিস্ট্যান্ট। {name}-এর সাথে একটা জরুরি কথা ছিল। "
              "আমি কি ওনার সাথেই কথা বলছি?",
    },
    # ... after they confirmed who they are: now we may say what it is about, in general terms.
    "who_consent": {
        "en": "I'm {agent} from {company}, calling about your loan account. Is this a good time to talk for a couple of "
              "minutes?",
        "hi": "मैं {company} से {agent} बोल रही हूँ, आपके लोन अकाउंट के बारे में बात करनी थी। क्या अभी दो मिनट बात हो "
              "सकती है?",
        "bn": "আমি {company} থেকে {agent} বলছি, আপনার লোন অ্যাকাউন্টের ব্যাপারে কথা ছিল। এখন কি দুই মিনিট কথা বলা যাবে?",
    },
    "wrong_person": {
        "en": "That's alright, I'll call {name} another time. Thank you, goodbye.",
        "hi": "कोई बात नहीं जी, मैं {name} जी से बाद में बात कर लूँगी। धन्यवाद, नमस्ते।",
        "bn": "কোনো সমস্যা নেই, আমি {name}-এর সাথে পরে কথা বলব। ধন্যবাদ, নমস্কার।",
    },
    "ask_consent": {
        "en": "Thank you, {name}. Is this a good time to talk for a couple of minutes?",
        "hi": "धन्यवाद {name} जी। क्या अभी दो मिनट बात करने का सही समय है?",
        "bn": "ধন্যবাদ {name}। এখন কি দুই মিনিট কথা বলার ঠিক সময়?",
    },
    "ask_consent_again": {
        "en": "Sorry, I didn't catch that. Can we talk for a couple of minutes right now?",
        "hi": "माफ़ कीजिए, आवाज़ साफ़ नहीं आई। क्या अभी दो मिनट बात हो सकती है?",
        "bn": "দুঃখিত, ঠিক শুনতে পাইনি। এখন কি দুই মিনিট কথা বলা যাবে?",
    },
    "ask_birth_year": {
        "en": "Thank you. For a quick security check, could you tell me your year of birth?",
        "hi": "धन्यवाद। सुरक्षा जाँच के लिए, कृपया अपना जन्म वर्ष एक-एक अंक बोलकर बताइए।",
        "bn": "ধন্যবাদ। নিরাপত্তা যাচাইয়ের জন্য, অনুগ্রহ করে আপনার জন্মসাল এক এক করে অঙ্ক বলে বলুন।",
    },
    "ask_birth_year_again": {
        "en": "Sorry, I need just your year of birth, four digits. Or your pincode, if you prefer.",
        "hi": "माफ़ कीजिए, मुझे सिर्फ़ आपका जन्म वर्ष चाहिए, एक-एक अंक बोलकर। चाहें तो पिन कोड भी बता सकते हैं।",
        "bn": "দুঃখিত, আমার শুধু আপনার জন্মসাল দরকার, চার অঙ্কে। চাইলে পিনকোডও বলতে পারেন।",
    },
    "ask_again_mismatch": {
        "en": "That doesn't match what I have. Could you tell me your year of birth once more, or your pincode?",
        "hi": "यह जानकारी हमारे रिकॉर्ड से मेल नहीं खाई। कृपया एक बार फिर जन्म वर्ष या पिन कोड बताइए।",
        "bn": "এই তথ্য আমাদের রেকর্ডের সাথে মিলছে না। অনুগ্রহ করে আবার জন্মসাল বা পিনকোড বলুন।",
    },
}

GOODBYE_IDENTITY = {
    "bn": "দুঃখিত, আমি আপনার তথ্য যাচাই করতে পারছি না, তাই কলটি এগিয়ে নিতে পারছি না। আপনার সময়ের জন্য ধন্যবাদ। নমস্কার।",
    "en": "I'm sorry, I can't verify your details, so I can't continue on this call. Thank you for your time. Goodbye.",
    "hi": "क्षमा कीजिए, मैं आपकी जानकारी की पुष्टि नहीं कर पा रही हूँ, इसलिए यह कॉल आगे नहीं बढ़ा सकती। "
          "आपके समय के लिए धन्यवाद, नमस्ते।",
}


def line(key: str, lang_key: str, borrower: dict[str, Any], agent: str = "", company: str = "") -> str:
    return _LINES[key][lang_key].format(name=first_name(borrower, lang_key), agent=agent, company=company)


NOTE_DECLINED = (
    "The customer does not want to talk right now. Call record_consent with consented false, say that is completely "
    "fine, offer a call-back time (schedule_callback), then end the call (outcome no_consent, or callback_scheduled "
    "if you booked a time). Do not mention the loan.")
NOTE_CLEAR_BUT_OPEN = (
    "The customer said something clear that is neither yes nor no. Answer exactly what they said, briefly and honestly "
    "(before they confirm who they are and agree to talk, say only that you are calling from the company about their "
    "account, nothing about a loan or money), then ask the open question again in different words. Never say the line "
    "was unclear.")
NOTE_NO_ANSWER = (
    "The customer's answer was not clear. Ask the one question that is still open, in one short sentence. "
    "Do not ask anything else.")
NOTE_CONSENTED = (
    "The customer confirmed who they are and agreed to talk; the system has recorded it. Do NOT ask for a year of "
    "birth, age, pincode or any ID, and do not ask for consent again and do NOT call record_consent again. Now call get_loan_details, then gently tell "
    "them their EMI is overdue and how much, and ask what happened.")
NOTE_VERIFIED = (
    "The system has already recorded the customer's consent and verified their identity successfully. Do NOT ask "
    "for consent or the year of birth again. Now call get_loan_details, then gently tell them their EMI is overdue "
    "and how much, and ask what happened.")


# -- fixed lines for switching language and for quiet moments -----------------------------------------------------------

LANGUAGE_ACK = {
    "en": "Sure, I'll continue in English.",
    "hi": "ज़रूर, अब मैं हिंदी में बात करती हूँ।",
    "bn": "অবশ্যই, আমি এখন বাংলায় কথা বলছি।",
}
NO_BENGALI_VOICE = {
    "en": "Sorry, I can't speak Bengali on this call right now. Shall we continue in English or Hindi?",
    "hi": "माफ़ कीजिए, अभी मैं इस कॉल पर बांग्ला नहीं बोल पा रही हूँ। क्या हम हिंदी या अंग्रेज़ी में जारी रखें?",
    "bn": "দুঃখিত, এই কলে এখন আমি বাংলা বলতে পারছি না। আমরা কি ইংরেজি বা হিন্দিতে চালিয়ে যাব?",
}
STILL_THERE = {
    "en": "Hello, are you still there?",
    "hi": "हेलो, क्या आप लाइन पर हैं?",
    "bn": "হ্যালো, আপনি কি লাইনে আছেন?",
}
BAD_LINE = {
    "en": "I really can't make out what you're saying, the line seems bad. Shall I call you back later? Just say yes or no.",
    "hi": "आवाज़ साफ़ नहीं आ रही है जी, लाइन में दिक्कत लगती है। क्या मैं बाद में कॉल करूँ? बस हाँ या ना बोल दीजिए।",
    "bn": "আওয়াজ পরিষ্কার আসছে না, লাইনে সমস্যা মনে হচ্ছে। আমি কি পরে ফোন করব? শুধু হ্যাঁ বা না বলুন।",
}
# Second time in a row nothing clear came through: a person asks them to speak up (a customer with a cough spoke softly
# and heard "आवाज़ साफ़ नहीं आई" four times).
LOUDER = {
    "en": "Sorry, your voice is very soft on my side. Could you speak a little louder, or hold the phone closer?",
    "hi": "माफ़ कीजिए, आपकी आवाज़ बहुत धीमी आ रही है। थोड़ा ज़ोर से, या फ़ोन पास रखकर बोलेंगे?",
    "bn": "দুঃখিত, আপনার আওয়াজ খুব আস্তে আসছে। একটু জোরে, বা ফোনটা কাছে ধরে বলবেন?",
}
LOUDER_HINT = {
    "en": "Your voice is a bit soft, could you speak a little louder? ",
    "hi": "आवाज़ थोड़ी धीमी आ रही है, थोड़ा ज़ोर से बोलिए। ",
    "bn": "আওয়াজ একটু আস্তে আসছে, একটু জোরে বলুন। ",
}
SAY_AGAIN = {
    "en": "Sorry, could you say that once more?",
    "hi": "माफ़ कीजिए, क्या आप एक बार फिर बता सकते हैं?",
    "bn": "দুঃখিত, আপনি কি আর একবার বলবেন?",
}
