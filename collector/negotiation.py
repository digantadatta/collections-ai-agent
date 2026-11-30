"""What the customer has offered to pay, kept in code instead of in the language model's head.

The model talks; this decides what was offered, what to ask next and what may be saved:

  offer heard  ->  read back (amount + date)  ->  clear yes  ->  saved  ->  ask about the rest  ->  goodbye

Nothing is ever saved that was not read back first and then agreed to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

from collector import phonetic
from collector.dates import (BN_MONTHS, HI_MONTHS, find_amounts_at, find_dates_at, find_lone_months, spoken_amount,
                             spoken_date)

_JOIN = {"और", "ओर", "अर", "फिर", "लेकिन", "मगर", "and", "then", "but", "আর", "এবং", "কিন্তু"}
_NEGATION = {"नहीं", "नही", "नहि", "not", "can't", "cannot", "won't", "না"}
_FULL = {"पूरा", "पुरा", "पूरी", "सारा", "full", "whole", "পুরো"}
_PARTIAL = {"आधा", "थोड़ा", "थोडा", "कुछ", "पार्ट", "part", "half", "some", "क्लीर", "क्लियर", "clear", "অর্ধেক", "কিছু"}
_REST = {"rest", "remaining", "balance", "बकाया", "बचा", "बचे", "বাকি", "বাকিটা"}


def is_rest_word(word: str) -> bool:
    """"बाकी" and its misspellings ("बाखी", "बागी")."""
    return word in _REST or (re.match(r"^ब[ाॉ]", word) is not None and word.endswith(("ी", "ि"))
                             and phonetic.skeleton(word) in {"bk", "bg"})


@dataclass
class Heard:
    """What one utterance said about paying."""
    date: Optional[date] = None          # a date on which they can pay now (within the allowed limit)
    late_date: Optional[date] = None     # a date beyond the limit, with nothing to show it is about the rest
    amount: Optional[int] = None
    full: bool = False
    tiny: bool = False            # an amount that cannot be a payment: "50 rupees" on 8,950
    partial: bool = False                # they mean only part of it, whether or not the amount was understood
    rest_date: Optional[date] = None
    rest_month: Optional[date] = None    # first day of the month they named for the rest
    past_date: Optional[date] = None

    def anything(self) -> bool:
        return bool(self.date or self.late_date or self.amount or self.full or self.rest_date or self.rest_month)


def _clauses(text: str) -> list[str]:
    parts: list[list[str]] = [[]]
    for token in text.split():
        bare = token.strip(".,।").lower()
        if bare in _JOIN:
            parts.append([])
        elif bare == "बाद" and parts[-1][-1:] and parts[-1][-1].strip(".,।") in {"उसके", "इसके", "उस्के"}:
            parts[-1].pop()
            parts.append(["बाकी"])       # "उसके बाद ..." speaks about the rest
        else:
            parts[-1].append(token)
    return [" ".join(p) for p in parts if p]


def _next_month(after: date) -> date:
    return date(after.year + (after.month == 12), after.month % 12 + 1, 1)


def _negated(clause: str, end: int) -> bool:
    """"आज नहीं हो पाएगा": a no that follows the date or amount closely belongs to it."""
    following = phonetic.words(clause[end:])[:4]
    return any(w in _NEGATION for w in following)


ODD_AMOUNT = re.compile(r"(?<![\d,])\d{1,3}\s*(?:रुप|रु\b|टका|टाका|₹|rupee|rs\b|दू|दूँ|दूं|दुं|दें|भर|डाल)|"
                         r"(?<!सौ )(?<!हज़ार )(?<!हजार )(?:दस|बीस|तीस|चालीस|पचास|साठ|सत्तर|अस्सी|नब्बे)\s*(?:रुप|टका|टाका)|(?:rs\.?|₹)\s*\d{1,3}(?![\d,])", re.IGNORECASE)


def hear(text: str, today: date, latest: date, known_date: Optional[date] = None) -> Heard:
    h = Heard()
    for clause in _clauses(text):
        heard = phonetic.words(clause)
        rest = any(is_rest_word(w) for w in heard)
        rest_at = next((clause.find(w) for w in heard if is_rest_word(w)), -1)
        says_next_month = any(phonetic.is_next_word(a) and phonetic.is_month_word(b) for a, b in zip(heard, heard[1:]))
        dates = [(s, e, d) for s, e, d in find_dates_at(clause, today) if not _negated(clause, e)]
        months = find_lone_months(clause, today)
        for _s, _e, when in dates:
            if when < today:
                h.past_date = when
            elif when > latest:
                h.rest_date = when
            elif rest and (h.date or known_date) not in (None, when):
                h.rest_date = when
            else:
                h.date = h.date or when
        far = [m for m in months if m > latest] + [d for _s, _e, d in dates if d > latest]
        if far and not rest and any(w in _FULL for w in heard):
            h.late_date = far[0]          # "जनवरी में पूरा दे दूँगा": all of it, too late. Not "the rest".
            continue
        for month in months:
            if month > latest and h.rest_date is None:
                h.rest_month = month
        month_at = next((clause.find(a) for a, b in zip(heard, heard[1:])
                         if phonetic.is_next_word(a) and phonetic.is_month_word(b)), -1)
        if rest and says_next_month and not months and not h.rest_date and (not dates or 0 <= rest_at < month_at):
            h.rest_month = _next_month(h.date or known_date or today)
        for start, end, amount in find_amounts_at(clause):
            if _negated(clause, end):
                continue
            if rest and 0 <= rest_at < start:
                continue                  # the amount of the rest: worked out from the overdue amount instead
            h.amount = h.amount or amount
        if rest and (dates or months or h.date or known_date):
            h.partial = True
        if any(w in _PARTIAL for w in heard):
            h.partial = True
        if any(w in _FULL for w in heard) and not rest:
            h.full = True
        if re.search(r"(?<!\d)\d,\d(?!\d)", clause):       # "5,0": an amount that was cut off
            h.partial = True
    # "50 दूँगा" for five thousand: some amount was said, but not one that makes sense. Ask, never assume the full amount.
    if h.amount is None and not h.full and ODD_AMOUNT.search(text):
        h.partial = h.tiny = True
    if h.amount is not None and h.amount < 1000:
        h.tiny = True
    # A far date is about the rest only if something is being paid before it. On its own it is a late offer.
    if h.rest_date and not (h.date or known_date) and not h.partial:
        h.late_date, h.rest_date = h.rest_date, None
    return h


class Deal:
    """The offer on the table."""

    def __init__(self, overdue: int, minimum: int, latest: date):
        self.overdue, self.minimum, self.latest = overdue, minimum, latest
        self.date: Optional[date] = None
        self.amount: Optional[int] = None
        self.partial = False
        self.rest_date: Optional[date] = None
        self.rest_month: Optional[date] = None
        self.pending: Optional[tuple[int, date]] = None    # exactly what was read back and awaits a yes
        self.phase = ""            # "" | amount | minimum | date | late | confirm | rest
        self.asked: dict[str, int] = {}

    def take(self, h: Heard) -> bool:
        """Add what was just heard. True if the payment itself (amount or date) changed."""
        before = (self.date, self.amount, self.partial)
        if h.late_date and not h.date:
            self.date, self.rest_date, self.rest_month = None, None, None    # the earlier date no longer stands
            self.amount, self.partial = None, False
        if h.date:
            self.date = h.date
        if h.amount:
            self.amount = h.amount
            self.partial = h.amount < self.overdue
        elif h.full and not h.partial:
            self.amount, self.partial = self.overdue, False
        if h.partial and self.amount is None:
            self.partial = True
        if h.rest_date:
            self.rest_date, self.rest_month = h.rest_date, None
        elif h.rest_month and not self.rest_date:
            self.rest_month = h.rest_month
        if (self.rest_date or self.rest_month) and self.amount is None:
            self.partial = True            # they named a time for "the rest", so they are not paying all of it: ask how much
        return (self.date, self.amount, self.partial) != before

    def next_step(self, late: bool = False) -> str:
        if self.amount is not None and self.amount < self.minimum:
            return "minimum"
        if self.date is None:
            return "late" if late else "date"
        if self.amount is None and self.partial:
            return "amount"                # they said "part": never read back the full amount at them
        return "confirm"

    def may_ask(self, step: str, limit: int = 3) -> bool:
        self.asked[step] = self.asked.get(step, 0) + 1
        return self.asked[step] <= limit

    def rest_amount(self, paid: Optional[int] = None) -> int:
        paid = paid if paid is not None else (self.amount or self.overdue)
        return max(0, self.overdue - int(paid))


def spoken_month(month: date, lang: str) -> str:
    if lang == "bn":
        return BN_MONTHS[month.month - 1]
    return month.strftime("%B") if lang == "en" else HI_MONTHS[month.month - 1]


def rest_when(rest_date: Optional[date], rest_month: Optional[date], lang: str) -> str:
    """"सात जनवरी को" / "जनवरी में", or "" if they have not said."""
    if rest_date:
        said = spoken_date(rest_date, lang)
        return f"on {said}" if lang == "en" else f"{said} তারিখে" if lang == "bn" else f"{said} को"
    if rest_month:
        said = spoken_month(rest_month, lang)
        return f"in {said}" if lang == "en" else f"{said} মাসে" if lang == "bn" else f"{said} में"
    return ""


# Hindi is written in the feminine form; the session switches it for a male agent.
LINES = {
    # Said right after they agree to talk. Scripted, because the model often stated the amount and never asked.
    "overdue": {
        "hi": "आपकी EMI {days} से बाकी है, कुल {amount}। क्या आप यह पेमेंट आज कर पाएँगे?",
        "en": "Your EMI is {days} overdue, {amount} in total. Could you pay it today?",
        "bn": "আপনার ইএমআই {days} ধরে বাকি, মোট {amount}। আপনি কি এই পেমেন্টটা আজ করতে পারবেন?"},
    # They agreed a moment ago and now back out. Firm and surprised, the way a person would be; never a threat.
    "uturn": {
        "hi": "अभी तो आप बोले थे कि पेमेंट करेंगे, अब ये क्या है? ऐसे नहीं चलेगा जी। बताइए, दिक्कत क्या है, और कब तक दे पाएँगे?",
        "en": "Wait, you just told me you would pay, and now you won't? That's not going to work. Tell me what the problem is, and when you can pay.",
        "bn": "এইমাত্র তো বললেন পেমেন্ট করবেন, এখন এটা কী? এভাবে চলবে না। বলুন, সমস্যাটা কী, আর কবে দিতে পারবেন?"},
    # "No" again and again: every step is a different question, so the call always moves. The last step is a handover.
    "no1": {
        "hi": "कोई बात नहीं जी। कल या परसों तक हो पाएगा?",
        "en": "That's okay. Could you do it tomorrow, or the day after?",
        "bn": "ঠিক আছে, কোনো সমস্যা নেই। কাল বা পরশুর মধ্যে হবে?"},
    "no2": {
        "hi": "ठीक है। कोई परेशानी चल रही है क्या, सैलरी रुकी है, तबीयत, या कुछ और? बताइए, मैं सुन रही हूँ।",
        "en": "Alright. Is something making it difficult, a delayed salary, your health, anything else? Tell me, I'm listening.",
        "bn": "ঠিক আছে। কোনো সমস্যা চলছে কি, বেতন আটকে আছে, শরীর খারাপ, বা অন্য কিছু? বলুন, আমি শুনছি।"},
    "no3": {
        "hi": "मैं चाहती हूँ कि इसका हल निकले। {latest} से पहले कम से कम {minimum} दे पाएँगे क्या?",
        "en": "I'd like us to find a way. Could you pay at least {minimum} before {latest}?",
        "bn": "আমি চাই এর একটা সমাধান হোক। {latest}-এর আগে কমপক্ষে {minimum} দিতে পারবেন কি?"},
    "no4": {
        "hi": "आप हर बात पर ना बोल रहे हैं, ऐसे तो बात आगे नहीं बढ़ेगी जी। या तो एक तारीख बता दीजिए, या मैं यह मामला अपने सीनियर को भेज दूँ?",
        "en": "You're saying no to everything, and we're getting nowhere like this. Give me one date, or shall I pass this to my senior?",
        "bn": "আপনি সবকিছুতেই না বলছেন, এভাবে কথা এগোবে না। একটা তারিখ বলুন, নাকি আমি এটা আমার সিনিয়রকে পাঠাব?"},
    # Somebody died. The first answer has nothing to do with money; the second ends the call kindly.
    "grief1": {
        "hi": "बहुत अफ़सोस हुआ सुनकर। यह बहुत बड़ा दुख है। आप कैसे हैं? घर पर कोई साथ में है?",
        "en": "I'm so sorry to hear that. That is a terrible loss. How are you holding up? Is someone there with you?",
        "bn": "শুনে খুব খারাপ লাগল। এটা খুব বড় শোক। আপনি কেমন আছেন? বাড়িতে কেউ সঙ্গে আছেন?"},
    "grief2": {
        "hi": "अभी पेमेंट की बात करना ठीक नहीं होगा। आपकी स्थिति मैं अपनी टीम को बता देती हूँ, कोई साथी बाद में आराम से बात करेगा और रास्ता निकालेगा। अपना और घरवालों का ध्यान रखिए। नमस्ते।",
        "en": "This isn't the time to talk about a payment. I'll tell our team about your situation, and a colleague will talk to you later and find a way. Please take care of yourself and your family. Goodbye.",
        "bn": "এখন পেমেন্টের কথা বলা ঠিক হবে না। আপনার পরিস্থিতি আমি আমাদের টিমকে জানাব, কেউ পরে ধীরে সুস্থে কথা বলবেন। নিজের আর পরিবারের খেয়াল রাখবেন। নমস্কার।"},
    # A job lost, a divorce, an illness: say so first, ask one human question, then a way out. No amount is named.
    "hard1": {
        "hi": "यह सुनकर सच में अफ़सोस हुआ, इतना सब एक साथ झेलना आसान नहीं होता। पैसों की बात बाद में, पहले बताइए, अभी घर कैसे चल रहा है?",
        "en": "I'm really sorry to hear that, it can't be easy. Money can wait a moment: how are you managing at home right now?",
        "bn": "শুনে সত্যি খারাপ লাগল, এত কিছু একসঙ্গে সামলানো সহজ নয়। টাকার কথা পরে, আগে বলুন, এখন সংসার কীভাবে চলছে?"},
    "hard2": {
        "hi": "समझ रही हूँ, मैं आप पर दबाव नहीं डालूँगी। आपके हिसाब से कब तक कुछ इंतज़ाम हो सकता है? अगर अभी कुछ भी मुश्किल है तो मैं यह मामला अपनी टीम को भेज देती हूँ, वे आसान रास्ता देख सकते हैं।",
        "en": "I understand, and I won't push you. When do you think something could be possible? If nothing is, I can pass this to our team, who can look for an easier way.",
        "bn": "বুঝতে পারছি, আমি চাপ দেব না। আপনার হিসেবে কবে কিছু করা সম্ভব? এখন কিছুই সম্ভব না হলে আমি এটা আমাদের টিমকে পাঠাই, তারা সহজ উপায় দেখতে পারে।"},
    "hard3": {
        "hi": "ठीक है जी। आपने जो बताया, वह सब मैं अपनी टीम को भेज रही हूँ। वे आपकी स्थिति देखकर आपसे बात करेंगे, तब तक परेशान मत होइए। अपना ध्यान रखिए। नमस्ते।",
        "en": "Alright. I'm passing everything you told me to our team. They will look at your situation and talk to you, so please don't worry. Take care. Goodbye.",
        "bn": "ঠিক আছে। আপনি যা বললেন সব আমি আমাদের টিমকে পাঠাচ্ছি। তারা আপনার পরিস্থিতি দেখে কথা বলবে, চিন্তা করবেন না। ভালো থাকবেন। নমস্কার।"},
    # They will pay, but cannot say when or how much, or they have had enough of the questions. Asking on is harassment: stop, say
    # plainly that it is not taken as a promise, agree one reminder, and let them go.
    "enough": {
        "hi": "ठीक है जी, आप सही कह रहे हैं, मैं बार-बार नहीं पूछूँगी। आप देने की कोशिश करेंगे, यह मैं बता दूँगी, इसे पक्का वादा नहीं माना जाएगा। {date} को एक बार याद दिलाने के लिए कॉल करूँगी। आपका समय देने के लिए धन्यवाद, नमस्ते।",
        "en": "Alright, you're right, I won't keep asking. I'll pass on that you'll try to pay, and it won't be treated as a promise. I'll call once on {date} to remind you. Thank you for your time, goodbye.",
        "bn": "ঠিক আছে, আপনি ঠিকই বলেছেন, আমি বারবার জিজ্ঞেস করব না। আপনি চেষ্টা করবেন, সেটা জানিয়ে দেব, এটাকে পাকা কথা ধরা হবে না। {date} তারিখে একবার মনে করিয়ে দিতে ফোন করব। সময় দেওয়ার জন্য ধন্যবাদ, নমস্কার।"},
    # "What happens if I don't pay?" The truth, with the figure if there is one, and nothing that could be a threat.
    "whatif": {
        "hi": "साफ़ बता देती हूँ जी, कोई धमकी नहीं है। {extra}पैसा नहीं आया तो खाता लेट में रहेगा और लेट फ़ीस बनी रहेगी। थोड़ा भी समय से दे देंगे तो खाता सही रहेगा। आप क्या सोच रहे हैं?",
        "en": "I'll be straight with you, and this is no threat. {extra}If it isn't paid, the account stays overdue and the late fee remains. Even a part on time keeps it in order. What are you thinking?",
        "bn": "পরিষ্কার বলি, এটা কোনো হুমকি নয়। {extra}টাকা না এলে অ্যাকাউন্ট লেট থাকবে, লেট ফি থেকে যাবে। অল্প হলেও সময়ে দিলে অ্যাকাউন্ট ঠিক থাকবে। আপনি কী ভাবছেন?"},
    "whatif_interest": {
        "hi": "{date} तक ब्याज {interest} बनता है। ", "en": "Interest up to {date} comes to {interest}. ", "bn": "{date} পর্যন্ত সুদ {interest}। "},
    # "Which shirt am I wearing?" Only what the camera is sure of, otherwise an honest no.
    "see_off": {
        "hi": "आपका कैमरा बंद है जी, इसलिए मैं आपको देख नहीं पा रही हूँ।", "en": "Your camera is off, so I can't see you.",
        "bn": "আপনার ক্যামেরা বন্ধ, তাই আমি আপনাকে দেখতে পাচ্ছি না।"},
    "see_unclear": {
        "hi": "वीडियो साफ़ नहीं आ रहा जी, इसलिए मैं अंदाज़ा नहीं लगाऊँगी।", "en": "The picture isn't clear, so I won't guess.",
        "bn": "ভিডিও পরিষ্কার আসছে না, তাই আন্দাজ করব না।"},
    "see_plain": {
        "hi": "जी, आप दिख रहे हैं, पर कपड़े साफ़ समझ नहीं आ रहे, गलत बोलना ठीक नहीं।", "en": "Yes, I can see you, but I can't make out your clothes well enough to say.",
        "bn": "হ্যাঁ, আপনাকে দেখা যাচ্ছে, তবে জামাকাপড় পরিষ্কার বোঝা যাচ্ছে না।"},
    "see_colour": {
        "hi": "जी, दिख रहे हैं, {colour} रंग के कपड़े लग रहे हैं।", "en": "Yes, I can see you, it looks like you're wearing {colour}.",
        "bn": "হ্যাঁ, দেখা যাচ্ছে, {colour} রঙের জামা মনে হচ্ছে।"},
    # Flirting. Light, once, and back to business.
    "flirt": {
        "hi": "जी, मैं तो कंपनी की वर्चुअल असिस्टेंट हूँ, काम की बात करते हैं।", "en": "That's kind, but I'm the company's virtual assistant, so let's stick to business.",
        "bn": "আমি কোম্পানির ভার্চুয়াল অ্যাসিস্ট্যান্ট, কাজের কথা বলি।"},
    # Put in front of a read-back, so that they know the whole cost before they say yes.
    "interest": {
        "hi": "{date} तक का ब्याज {interest} बनेगा, जो इसके अलावा है। ",
        "en": "Interest up to {date} comes to {interest}, on top of this. ",
        "bn": "{date} পর্যন্ত সুদ হবে {interest}, যা এর অতিরিক্ত। "},
    # A few rupees on an overdue of thousands is not an offer. No lecture: something is probably wrong, so ask.
    "too_little": {
        "hi": "इतने कम में तो बात नहीं बनेगी जी, कुल {overdue} बाकी है और कम से कम {minimum} देने होंगे। कोई परेशानी चल रही है क्या? बताइए।",
        "en": "That's too little to settle this. {overdue} is overdue, and it has to be at least {minimum}. Is something making it hard right now? Tell me.",
        "bn": "এত কমে হবে না, মোট {overdue} বাকি, কমপক্ষে {minimum} দিতে হবে। কোনো সমস্যা চলছে কি? বলুন।"},
    "confirm": {
        "hi": "तो मैं नोट कर लूँ कि आप {date} को {amount} भरेंगे, ठीक है?",
        "en": "So I'll note {amount} on {date}, is that right?",
        "bn": "তাহলে আমি লিখে রাখি, আপনি {date} তারিখে {amount} দেবেন, ঠিক আছে?"},
    "confirm_rest": {
        "hi": "तो मैं नोट कर लूँ कि आप {date} को {amount} भरेंगे, और बाकी {rest} {when}, ठीक है?",
        "en": "So I'll note {amount} on {date}, and the remaining {rest} {when}, is that right?",
        "bn": "তাহলে আমি লিখে রাখি, আপনি {date} তারিখে {amount} দেবেন, আর বাকি {rest} {when}, ঠিক আছে?"},
    "amount": {
        "hi": "ठीक है जी, {date} को आप कितने रुपये दे पाएँगे?",
        "en": "Okay, how much can you pay on {date}?",
        "bn": "ঠিক আছে, {date} তারিখে আপনি কত টাকা দিতে পারবেন?"},
    "date": {
        "hi": "ठीक है जी, {amount}। किस तारीख को दे पाएँगे?",
        "en": "Okay, {amount}. On which date can you pay it?",
        "bn": "ঠিক আছে, {amount}। কোন তারিখে দিতে পারবেন?"},
    "minimum": {
        "hi": "समझ गई जी, पर कम से कम {minimum} तो देने होंगे। क्या इतना हो पाएगा?",
        "en": "I understand, but it needs to be at least {minimum}. Could you manage that?",
        "bn": "বুঝতে পারছি, কিন্তু কমপক্ষে {minimum} দিতে হবে। এতটা কি হবে?"},
    "late": {
        "hi": "समझ गई जी, पर मैं {latest} तक की ही तारीख नोट कर सकती हूँ। उससे पहले आप कितना दे पाएँगे, और कब?",
        "en": "I understand, but the latest date I can note is {latest}. How much could you pay before then, and when?",
        "bn": "বুঝতে পারছি, কিন্তু আমি {latest} পর্যন্ত তারিখ লিখতে পারি। তার আগে কত দিতে পারবেন, আর কবে?"},
    # They named a date past the limit again: offer the last allowed day with their own amount, never the same words.
    "late2": {
        "hi": "{latest} के बाद की तारीख मेरे हाथ में नहीं है जी। {latest} तक {amount} हो पाएगा?",
        "en": "A date after {latest} isn't in my hands. Could you manage {amount} by {latest}?",
        "bn": "{latest}-এর পরের তারিখ আমার হাতে নেই। {latest}-এর মধ্যে {amount} হবে?"},
    "again": {
        "hi": "माफ़ कीजिए, मुझे ठीक से समझ नहीं आया। आप कितने रुपये, और किस तारीख को देंगे?",
        "en": "Sorry, I didn't get that right. How much will you pay, and on which date?",
        "bn": "দুঃখিত, ঠিক বুঝতে পারিনি। আপনি কত টাকা, আর কোন তারিখে দেবেন?"},
    "when": {
        "hi": "आप कितने रुपये, और किस तारीख तक दे पाएँगे?",
        "en": "How much could you pay, and by which date?",
        "bn": "আপনি কত টাকা, আর কোন তারিখের মধ্যে দিতে পারবেন?"},
    "yes_or_no": {
        "hi": "बस एक बार हाँ या ना बता दीजिए: {date} को {amount}, ठीक है?",
        "en": "Just a yes or no, please: {amount} on {date}, is that right?",
        "bn": "শুধু হ্যাঁ বা না বলুন: {date} তারিখে {amount}, ঠিক আছে?"},
    "rest": {
        "hi": "धन्यवाद जी, {date} को {amount} नोट कर लिया है। बाकी {rest} आप कब तक दे पाएँगे?",
        "en": "Thank you, I've noted {amount} on {date}. When could you pay the remaining {rest}?",
        "bn": "ধন্যবাদ, {date} তারিখে {amount} লিখে রেখেছি। বাকি {rest} কবে দিতে পারবেন?"},
    "close": {
        "hi": "ठीक है जी, मैंने {date} को {amount} नोट कर लिया है। पेमेंट लिंक आपको SMS पर मिल जाएगा। धन्यवाद, नमस्ते।",
        "en": "Alright, I've noted {amount} on {date}. You'll get the payment link by SMS. Thank you, goodbye.",
        "bn": "ঠিক আছে, {date} তারিখে {amount} লিখে রেখেছি। পেমেন্ট লিংক SMS-এ পাবেন। ধন্যবাদ, নমস্কার।"},
    # The rest is written down as what the customer SAID. It is not an approved extension, and must not sound like one.
    "close_rest": {
        "hi": "ठीक है जी, मैंने {date} को {amount} नोट कर लिया है, और बाकी {rest} के लिए आपने {when} कहा है, वह भी लिख लिया है। "
              "हमारी टीम उसे आपसे कन्फ़र्म करेगी। पेमेंट लिंक SMS पर मिल जाएगा। धन्यवाद, नमस्ते।",
        "en": "Alright, I've noted {amount} on {date}, and that you said you'd pay the remaining {rest} {when}. Our team "
              "will confirm that part with you. You'll get the payment link by SMS. Thank you, goodbye.",
        "bn": "ঠিক আছে, {date} তারিখে {amount} লিখে রেখেছি, আর বাকি {rest} আপনি {when} বলেছেন, সেটাও লিখে নিয়েছি। আমাদের টিম "
              "সেটা কনফার্ম করবে। পেমেন্ট লিংক SMS-এ পাবেন। ধন্যবাদ, নমস্কার।"},
    # The same, with what January will cost in total, so that nothing comes as a surprise.
    "close_rest_interest": {
        "hi": "ठीक है जी, {date} को कम से कम {amount} ज़रूर दे दीजिएगा, मैंने नोट कर लिया है। बाकी {rest} के लिए आपने {when} कहा है। तब तक "
              "{about}{interest} ब्याज जुड़कर आपको {about}{total} देने होंगे, इसका ध्यान रखिए। हमारी टीम उसे कन्फ़र्म करेगी। "
              "समय से पेमेंट ज़रूर कीजिएगा। धन्यवाद, नमस्ते।",
        "en": "Alright, please make sure to pay at least {amount} on {date}, I've noted it. You said you'd pay the remaining {rest} {when}. "
              "By then {about}{interest} of interest is added, so you'd have to pay {about}{total}, please keep that in mind. Our team "
              "will confirm that part. Please do pay on time. Thank you, goodbye.",
        "bn": "ঠিক আছে, {date} তারিখে কমপক্ষে {amount} অবশ্যই দেবেন, আমি লিখে রেখেছি। বাকি {rest} আপনি {when} বলেছেন। ততদিনে {about}{interest} "
              "সুদ যোগ হয়ে আপনাকে {about}{total} দিতে হবে, মনে রাখবেন। আমাদের টিম সেটা কনফার্ম করবে। সময়মতো পেমেন্ট অবশ্যই করবেন। ধন্যবাদ, নমস্কার।"},
    "close_rest_open": {
        "hi": "ठीक है जी, मैंने {date} को {amount} नोट कर लिया है। बाकी {rest} के लिए हमारी टीम आपसे बात करेगी। पेमेंट लिंक SMS "
              "पर मिल जाएगा। धन्यवाद, नमस्ते।",
        "en": "Alright, I've noted {amount} on {date}. Our team will talk to you about the remaining {rest}. You'll get "
              "the payment link by SMS. Thank you, goodbye.",
        "bn": "ঠিক আছে, {date} তারিখে {amount} লিখে রেখেছি। বাকি {rest} নিয়ে আমাদের টিম কথা বলবে। পেমেন্ট লিংক SMS-এ পাবেন। "
              "ধন্যবাদ, নমস্কার।"},
}


def say(key: str, lang: str, **values) -> str:
    """One scripted line. Amounts and dates are passed as values and spoken in the call's language."""
    lang = lang if lang in ("en", "bn") else "hi"
    spoken = {}
    for name, value in values.items():
        if isinstance(value, date):
            spoken[name] = spoken_date(value, lang)
        elif isinstance(value, (int, float)):
            spoken[name] = spoken_amount(value, lang)
        else:
            spoken[name] = value
    return LINES[key][lang].format(**spoken)
