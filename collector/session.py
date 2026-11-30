"""One call, one borrower, fully local.

The session is transport-agnostic: it receives microphone PCM through ``on_mic`` and
pushes events through two callbacks (JSON to the browser, PCM audio to the speaker).
That keeps it testable with fake STT/LLM/TTS and no network or audio hardware.

Turn loop:
  mic -> Endpointer -> utterance -> STT -> LLM (+tools) -> sentence -> TTS -> speaker
Barge-in: if the borrower talks over the bot for long enough, playback is cleared and
the in-flight turn is cancelled.
"""

from __future__ import annotations

import asyncio
import difflib
import json
import logging
import re
import threading
import time
import uuid
from datetime import date, timedelta

import numpy as np
from typing import Any, Awaitable, Callable, Optional, Protocol

from collector.audio import SPEAKER_RATE, Endpointer
from collector.borrowers import BorrowerStore, append_jsonl, utc_now_iso
from collector.recorder import CallRecorder
from collector.config import AppConfig
from collector.guardrails import (
    GOODBYE_ABUSE,
    GOODBYE_DNC,
    GOODBYE_CUSTOMER,
    GOODBYE_HUMAN,
    GOODBYE_LIMIT,
    abuse_note,
    evasive_note,
    check_bot_text,
    detect_signals,
    goodbye_escalate,
    long_call_note,
    note_for,
    refusal_note,
)
from collector import guided
from collector import phonetic
from collector.dates import find_amounts, find_dates, spoken_amount, spoken_date
from collector.negotiation import Deal, hear, rest_when, say
from collector.prompt import adapt_gender, borrower_language, build_system_prompt, opening_line
from collector.tools import TOOL_DEFINITIONS, ToolExecutor

logger = logging.getLogger("collector.session")

SendJson = Callable[[dict[str, Any]], Awaitable[None]]
SendAudio = Callable[[bytes], Awaitable[None]]

_SENTENCE_END = re.compile(r"(?<=[.!?।])\s+")
_IDLE_PROMPT_AFTER_S = 12.0
_MAX_TOOL_ROUNDS = 5
_MAX_USER_TURNS = 60
_MAX_ABUSE = 3
_SAY_AGAIN_MIN_BYTES = 35200   # 1.1 s of sound that gave no words: say so, a person would (noise never gets this far)
_BENGALI_OPENERS = ("আচ্ছা, ", "জি, ", "ঠিক আছে, ", "হ্যাঁ, ", "বুঝতে পারছি, ")
_BENGALI_TURN_NOTE = ("The customer is speaking BENGALI. Speech recognition may have written their Bengali words in Hindi "
                      "(Devanagari) letters, e.g. \"आमार नाम राहुल\" = \"আমার নাম রাহুল\". Understand it as Bengali. "
                      "Reply ONLY in Bengali, in Bengali script (বাংলা). Never write Hindi or Devanagari. Use only "
                      "amounts and dates the customer actually said or the system note gives you.")
_SWITCH_MIN_WORDS = 3          # a language switch needs a real sentence, not a lone "Yes"
# Signals the scripted opening handles itself (anything else, like "stop calling", goes to the guardrails).
_OPENING_SIGNALS = {"refusal", "who_are_you", "confused", "are_you_there", "evasive", "cash_shortage"}
# The agent asked for consent ("is this a good time to talk?").
_ASKS_CONSENT = re.compile(r"सही समय|बात करने (?:का|में|के लिए) समय|दो मिनट|बात हो सकती|good time|couple of minutes|"
                           r"talk (?:now|right now)|সময়|দুই মিনিট", re.IGNORECASE)
_WRAP_UP_SILENCE_S = 8.0      # promise saved and nobody speaks for this long: say goodbye and hang up
# The agent has said goodbye (the call should end now, even if the model forgot end_call).
_SAYS_GOODBYE = re.compile(r"नमस्ते[।.!]?\s*$|अपना ध्यान रख|गुड ?बाय|फिर मिलते|शुभ दिन|\bgood ?bye\b|\btake care\b|"
                           r"\bhave a (?:good|nice|great) day\b|নমস্কার[।.!]?\s*$|ভালো থাকবেন|শুভ দিন", re.IGNORECASE)
# The customer said one of these: the offer on the table can wait, something else comes first.
_DEAL_WAITS = {"stop_calling", "distress", "legal", "human_request", "already_paid", "recording_objection", "injection",
               "are_you_human", "abuse", "refusal", "hardship", "grief"}
# The model claiming to have saved something. Only the code saves, so without a saved promise this is never true.
# "जी बोलो", "हाँ बोलिए", "आजी बोले?": go ahead and talk. Only at the question whether it is a good time.
_SHORT_GO = re.compile(r"जल्दी\s*(?:से\s*)?(?:बोल|बता|कर|कह)|(?:बात|बाचीत|बातचीत)\s*करने का समय है|^(?:\S{1,5}\s+){0,2}ब[तोा][ीिताएइय]?\S{0,4}[\s।.!?]*$|हो\s*सकत[ीेा]\s*(?:है|हैं|हूँ)")      # "हाब बतीय?", "इस हो सकते है"
_GO_AHEAD = re.compile(r"^(?:\S{1,5}\s+){0,2}(?:बोल(?:ो|िए|िये|े|ें)|बता(?:ओ|इए|इये|ए|एँ)|कहिए|कहो|सुन रहा हूँ|सुन रही हूँ)[\s।.!?]*$")
# Only looked for while something is promised or on the table: then "नहीं करूँगा" can only mean the payment.
_TAKES_BACK = re.compile(r"(?:नहीं|नही)\s*(?:करूँ|करूं|करुं|करना|दूँ|दूं|दुं|देना|देंगे|भरूँ|भरूं|भरना)|\b(?:no|not),? (?:I )?(?:won't|will not|can't|am not)\b|"
                         r"\bI (?:won't|will not)\b", re.IGNORECASE)
_CLAIMS_SAVED = re.compile(r"नोट (?:कर|किया)|लिख (?:लिया|लेत|लूँ)|दर्ज कर|\b(?:I(?:'ve| have)? noted|I'll note|I have recorded)\b|"
                           r"লিখে (?:রাখ|নিয়ে)|নোট কর", re.IGNORECASE)
_CLAIMS_SENT = re.compile(r"लिंक.{0,25}भेज (?:दे|रह|दिय|चुक)|\b(?:sending|sent|I'll send).{0,20}link\b|লিংক.{0,25}পাঠা(?:চ্ছি|লাম|ব)",
                          re.IGNORECASE)
_OLD_NOTE = re.compile(r"\s*\[Internal note for you\..*?\](?=\s|$)", re.DOTALL)
# -38 dBFS: quieter than this is a breath or a click, not words. It was -30 dBFS, which threw away a customer with a
# cough who spoke softly (and 12 utterances of another call); Silero VAD and Whisper still reject real noise.
_MIN_SPEECH_PEAK = 0.012
# The customer asks for information: interest, the total, what happens if they pay late. In one call the scripted offer
# steps answered "how much interest by 12 February, what's my total?" with "it must be at least ₹12,950" three times.
_INFO_QUESTION = re.compile(
    r"ब्याज|ब्याज़|इंटरेस्ट|इन्टरेस्ट|\binterest\b|टोटल|\btotal\b|कुल\s*(?:कितना|कितने|रकम)|"
    r"कितना\s*(?:हो|बन|लग|देना|पड़)|कितने\s*(?:हो|बन|लग|देने)|क्या\s*(?:होगा|हो\s*जाएगा|हो\s*जायेगा|हो\s*जाएगी)|"
    r"\bwhat (?:happens|will happen|if)\b|\bhow much (?:will|would|is|do|does)\b|সুদ|কত\s*(?:হবে|লাগবে|দিতে)|কী\s*হবে|কি\s*হবে",
    re.IGNORECASE)
_HYPOTHETICAL = re.compile(r"अगर|यदि|\bif\b|যদি", re.IGNORECASE)
# The model may re-word a fixed line only if it is this quick; otherwise the line is said as is. On a video call the face
# shares the graphics card and the model missed 2.5 s every time, so each line came after 2.5 s of silence: after the
# first miss, fixed lines are said straight away for the rest of the call.
_PHRASE_TIMEOUT_S = 1.5
# The customer cannot hear the agent well ("आपका वॉइस कट गया, रिपीट करिए", "ज़ोर से बोलिए", "I can't hear you").
_CANT_HEAR = re.compile(
    r"आवाज़?\s*(?:नहीं|नही|कम|धीमी|धीरे|कट|टूट|साफ़?\s*नहीं)|(?:वॉइस|वोइस|वाइस|वैस|वेस)\s*(?:कट|नहीं|नही|कम|टूट)|"
    r"सुनाई\s*(?:नहीं|नही|कम)|(?:ज़ोर|जोर)\s*से\s*बोल|(?:थोड़ा|थोडा)\s*(?:ज़ोर|जोर|तेज़|तेज)|लाउड|"
    r"\bcan'?t hear\b|\bcannot hear\b|\blouder\b|\bspeak up\b|\bvoice (?:is )?(?:low|breaking|cutting)\b|"
    r"শুনতে\s*পাচ্ছি\s*না|আওয়াজ\s*(?:আসছে\s*না|কম|কাটছে)|জোরে\s*বলুন", re.IGNORECASE)
_LOUDER_STEP, _LOUDEST = 1.4, 2.0   # +3 dB each time they say it, at most +6 dB (the limiter keeps it from cracking)
# "क्या आप मुझे देख सकते हैं?", "मैं दिख रहा हूँ?", "can you see me?"
_SEE_ME = re.compile(r"(?:मुझे|मुझको|हमें)\s*(?:देख|दिख)|(?:मैं|हम)\s*(?:दिख|नज़र आ|नजर आ)|देख\s*(?:पा\s*रहे|सकते|रहे\s*हो)|"
                     r"\bcan you see me\b|\bdo you see me\b|\bam i visible\b|আমাকে\s*দেখতে|আমায়\s*দেখতে", re.IGNORECASE)
# The customer is joking or laughing ("हाहा", "मज़ाक कर रहा था", "just kidding").
_JOKE = re.compile(r"हा\s*हा|हाहा|हीही|मज़ाक|मजाक|जोक|\bha\s*ha\b|\bhaha+\b|\blol\b|\bjust kidding\b|\bjoking\b|😂|🤣|হাহা|মজা",
                   re.IGNORECASE)
_HARDSHIP_WORDS = re.compile(r"जॉब|जोब|नौकरी|\bjob\b|চাকরি|बीमार|अस्पताल|हॉस्पिटल|तलाक|डिवोर्स|डिवर्स|divorce|"
                             r"शादी\s*(?:भी\s*)?(?:टूट|तूट)|गुज़र|गुजर|निधन|मौत|सैलरी\s*(?:नहीं|बंद|रुक)|হাসপাতাল|অসুস্থ",
                             re.IGNORECASE)
# "मैं कौन सी शर्ट पहना हूँ?", "मेरे कपड़े का रंग बताइए". The model answered "आपने कुर्ता पहना है" to somebody in a sweater.
_CLOTHES = re.compile(r"(?:कौन|कुन|क्या|कैसे|किस)\S*\s+(?:\S+\s+){0,4}?(?:शर्ट|शर्ट|टीशर्ट|कपड़|कपर|कप्र|कलर|रंग|पहन|पैन)|(?:शर्ट|कपड़\S*|कप्र\S*|कलर|रंग)\s+(?:\S+\s+){0,4}?"
                      r"(?:बता|बोल|क्या|कौन)|कैस[ाे]\s*(?:दिख|लग)|कैसे देखने|\bwhat (?:am i|colou?r am i) wearing\b|\bmy (?:shirt|clothes)\b|কী পরে|কোন রঙ", re.IGNORECASE)
_LOOKS_CLAIM = re.compile(r"(?:आपने|आप)\s+(?:\S+\s+){0,3}?(?:पहन|पैन)|चश्मा (?:लगा|पहन)|\byou(?:'re| are) wearing\b|আপনি\s+(?:\S+\s+){0,3}?পরে(?:ছেন| আছেন)", re.IGNORECASE)
_WHAT_IF = re.compile(r"(?:नहीं|नही)\s*(?:दिया|दिए|भरा|किया|कर\s*पाया|दे\s*पाया|दूँ|दूं|दूंगा|दूँगा|भरूँ)\s*(?:तो|फिर)|क्या\s*(?:कर\s*लोगे|होगा\s*मेरे|बिगाड़)|"
                      r"\bif i (?:don't|do not|can't) pay\b|\bwhat (?:will you do|happens if)\b|না\s*দিলে", re.IGNORECASE)
_MINE = re.compile(r"(?:मेरे|मेरी|मुझ|मुझसे|मुज)\s*(?:से\s*)?(?:ही|बात|हो)|हो?ु?\s*रही\s*है|हुरी\s*है|\bspeaking\b", re.IGNORECASE)
_GARBLED_YES = re.compile(r"^(?:हा[ओवआए]?|हाँ[ओव]?|ha+h?|haan|हू[ँं])(?:[\s,-]+(?:हा[ओव]?|ha+h?|जी|है))*[\s.!।?]*$", re.IGNORECASE)
# They have had enough of being asked: "बार बार एक ही चीज़", RBI guidelines, "आपका काम रिमाइंड कराना है".
_ENOUGH = re.compile(r"बार[\s-]*बार|(?:कितनी|पाँच|पांच|दस)\s*(?:नमबर\s*|नंबर\s*)?बार\s*(?:बोल|बता|पूछ)|आर\s*बी\s*आई|आरबीआई|आरिवे|\bRBI\b|गाइडल|आइंडल|guideline|"
                     r"(?:आपका|तुम्हारा)\s*काम\s+(?:\S+\s+){0,2}?(?:रिमाइंड|याद दिला)|परेशान मत कर|हैरेस|\bharass|\bstop asking\b|\bagain and again\b|বারবার", re.IGNORECASE)
# "I will, but I can't say when": a will without an amount or a date.
_VAGUE = re.compile(r"(?:नेक्स्ट|नेक्स|अगले|next)\s*(?:मं?न?थ|मन्थ|मंथ|मन्त|मंत|महीने|महिने|month)|जब\s*भी|जब मेरे पास|जितना|कितना मैं हो|हो सके|फिक्स नहीं|फ़िक्स नहीं|"
                    r"एक्?जैक्ट|exact|नहीं बता सकत|\bwhenever\b|\bas much as\b|\bwhen i (?:can|have)\b|যখন পারব", re.IGNORECASE)
_ISO_DATE = re.compile(r"\b(20\d\d-\d\d-\d\d)\b")
_FLIRT = re.compile(r"स्वीटी|जानू|जान\s*ए|डार्लिंग|बेबी\b|आई\s*लव|\bi love you\b|\bsweet(?:ie|heart)\b|\bdarling\b|\bbaby\b|जानेमन|मोहतरमा सुंदर|কিউট|সোনা\b", re.IGNORECASE)
_CLAIMS_ESCALATED = re.compile(r"(?:मामल|केस|बात)\S*\s+(?:\S+\s+){0,4}?(?:अगले स्तर|सीनियर|विशेषज्ञ|एक्सपर्ट|टीम)\S*\s+(?:\S+\s+){0,3}?भेज(?:ती|ता|\s*रह|\s*दे|\s*द)|"
                               r"\b(?:escalat|forward)(?:e|ed|ing)\b", re.IGNORECASE)
_COLOUR_HI = {"white": "सफ़ेद", "black": "काले", "blue": "नीले", "red": "लाल", "green": "हरे", "yellow": "पीले",
              "grey": "ग्रे", "pink": "गुलाबी", "orange": "नारंगी", "brown": "भूरे"}


def _peak(pcm16: bytes) -> float:
    if len(pcm16) < 2:
        return 0.0
    samples = np.frombuffer(pcm16[: len(pcm16) // 2 * 2], dtype=np.int16)
    return float(np.abs(samples.astype(np.int32)).max()) / 32768.0
_REPEAT_MIN_CHARS = 15        # short acknowledgements ("जी, समझ गया") may come back; whole sentences may not


_EMOJI = re.compile("[🌀-🫿☀-➿️]")
_MIXED_WORD = re.compile(r"\S*[ऀ-ॿ]\S*[A-Za-z]\S*|\S*[A-Za-z]\S*[ऀ-ॿ]\S*"
                         # Bengali and Hindi letters inside one word ("পাঠिये"); the full stop । is shared, so it
                         # does not count
                         r"|\S*[ঀ-৿][^\s।॥]*[ऀ-ॣ०-ॿ]\S*"
                         r"|\S*[ऀ-ॣ०-ॿ][^\s।॥]*[ঀ-৿]\S*")


_CAMERA_ON = {
    "en": ("Thanks for turning your camera on. I can see you now, so I can tell if it's a bad moment. "
           "The picture isn't recorded or saved, and you can turn it off any time."),
    "hi": ("कैमरा ऑन करने के लिए धन्यवाद। अब मैं आपको देख पा रही हूँ, ताकि समझ सकूँ कि समय ठीक है या नहीं। "
           "यह वीडियो रिकॉर्ड या सेव नहीं होता, और आप इसे कभी भी बंद कर सकते हैं।"),
    "bn": ("ক্যামেরা চালু করার জন্য ধন্যবাদ। এখন আমি আপনাকে দেখতে পাচ্ছি, তাই বুঝতে পারব সময়টা ঠিক আছে কি না। "
           "এই ভিডিও রেকর্ড বা সেভ হয় না, আর আপনি যেকোনো সময় এটা বন্ধ করতে পারেন।"),
}
# The same, when calling.record_customer_camera is on: the customer must be told the truth.
_CAMERA_ON_RECORDED = {
    "en": ("Thanks for turning your camera on. I can see you now, so I can tell if it's a bad moment. "
           "Like the call, your video is recorded, and you can turn it off any time."),
    "hi": ("कैमरा ऑन करने के लिए धन्यवाद। अब मैं आपको देख पा रही हूँ, ताकि समझ सकूँ कि समय ठीक है या नहीं। "
           "कॉल की तरह आपका वीडियो भी रिकॉर्ड हो रहा है, और आप इसे कभी भी बंद कर सकते हैं।"),
    "bn": ("ক্যামেরা চালু করার জন্য ধন্যবাদ। এখন আমি আপনাকে দেখতে পাচ্ছি, তাই বুঝতে পারব সময়টা ঠিক আছে কি না। "
           "কলের মতো আপনার ভিডিওও রেকর্ড হচ্ছে, আর আপনি যেকোনো সময় এটা বন্ধ করতে পারেন।"),
}
_CANT_SEE_YOU = {"en": "Hello, are you still there? I can't see you any more.", "hi": "हेलो, क्या आप वहाँ हैं? आप मुझे दिख नहीं रहे।",
                 "bn": "হ্যালো, আপনি কি আছেন? আপনাকে আর দেখতে পাচ্ছি না।"}
_IN_VEHICLE = {
    "en": "It looks like you're on the road. If you're driving, I'll call later. Is this a good time to talk?",
    "hi": "लगता है आप गाड़ी में हैं। अगर आप चला रहे हैं तो मैं बाद में कॉल करता हूँ। क्या अभी बात करने का सही समय है?",
    "bn": "মনে হচ্ছে আপনি রাস্তায় আছেন। গাড়ি চালালে আমি পরে ফোন করব। এখন কি কথা বলার সময় আছে?",
}
# One light, friendly remark about where they are, said once. Only these scenes exist (see cues.py).
_SCENE_REMARK = {
    "en": {"home": "It looks like you're at home. ", "office": "It looks like you're at work, so I'll keep it short. ",
           "outdoors": "It looks like you're out right now, not at home. If this isn't a good moment, tell me when you'll "
                       "be free and I'll call you then. "},
    "hi": {"home": "लगता है आप घर पर हैं। ", "office": "लगता है आप ऑफिस में हैं, तो मैं जल्दी बात करता हूँ। ",
           "outdoors": "लगता है आप अभी घर पर नहीं हैं, बाहर हैं। अगर अभी ठीक नहीं है, तो बताइए कब तक फ्री होंगे, मैं तब कॉल कर लूँगा। "},
    "bn": {"home": "মনে হচ্ছে আপনি বাড়িতে আছেন। ", "office": "মনে হচ্ছে আপনি অফিসে আছেন, তাই তাড়াতাড়ি বলছি। ",
           "outdoors": "মনে হচ্ছে আপনি এখন বাড়িতে নেই, বাইরে আছেন। এখন সুবিধা না হলে বলুন কখন ফ্রি হবেন, আমি তখন ফোন করব। "},
}
_DAY_OFF = {"en": "It's Sunday, so I hope you're having a good day off. ", "hi": "आज रविवार है, उम्मीद है छुट्टी अच्छी जा रही है। ",
            "bn": "আজ রবিবার, আশা করি ছুটির দিনটা ভালো কাটছে। "}
# On camera, there, and not saying a word. Firm, never insulting.
_SILENT = {
    "en": "I can see you on the screen, but you're not saying anything. Staying quiet won't get the payment done. Should I pass this to my senior?",
    "hi": "मैं आपको स्क्रीन पर देख पा रहा हूँ, पर आप कुछ बोल नहीं रहे। चुप रहने से पेमेंट तो नहीं होगा ना। क्या मैं यह मामला अपने सीनियर को भेज दूँ?",
    "bn": "আমি আপনাকে স্ক্রিনে দেখতে পাচ্ছি, কিন্তু আপনি কিছু বলছেন না। চুপ থাকলে তো পেমেন্ট হবে না। আমি কি এটা আমার সিনিয়রকে পাঠাব?",
}
_OTHERS_THERE = {
    "en": ("I can see someone else with you. This is a private matter. Is this a good time to talk, or would you "
           "like me to call back later?"),
    "hi": ("मुझे आपके साथ कोई और भी दिख रहा है। यह एक निजी बात है। क्या अभी बात करने का सही समय है, या मैं बाद में कॉल करूँ?"),
    "bn": "আপনার সাথে আর কাউকে দেখতে পাচ্ছি। এটা একটা ব্যক্তিগত বিষয়। এখন কি কথা বলার সময় আছে, নাকি আমি পরে ফোন করব?",
}


_FILLER = re.compile(r"(?:m+|h*m+|u+[hm]*|a+h*|ah+e*m*|e+r+m*|hm+|o+h+|अ+|आ+|ह[म्]+|उ+[म्]*|ए+|ओ+)", re.IGNORECASE)


def _clear_sentence(text: str) -> bool:
    """At least three real words, not fillers: "किसलिए आप कॉल करोगे" is a sentence, "mmm uh what" is not."""
    return sum(1 for w in phonetic.words(text) if len(w) >= 2 and not _FILLER.fullmatch(w)) >= 3


def _clean_reply(sentence: str) -> str:
    """Remove what a person could never say: emojis, and broken words that mix scripts ("बेझि-d")."""
    sentence = _EMOJI.sub("", sentence)
    sentence = _MIXED_WORD.sub("", sentence)
    sentence = re.sub(r"\s+([,.!?।])", r"\1", re.sub(r"\s+", " ", sentence)).strip()
    return sentence if re.search(r"[\wऀ-৿]{2,}", sentence) else ""


def _norm(sentence: str) -> str:
    return re.sub(r"[\s.,!?।\-—:;\"'()…]+", "", sentence.lower())   # keeps Hindi vowel signs, unlike \W


class STT(Protocol):
    def transcribe(self, pcm16_16k: bytes, hint_lang: Optional[str] = None,
                   cancel: Optional[threading.Event] = None) -> tuple[str, str]: ...


class TTS(Protocol):
    def synthesize(self, text: str) -> bytes: ...


def pop_sentences(buffer: str, final: bool = False) -> tuple[list[str], str]:
    """Split streamed text into speakable sentences; keep the unfinished tail."""
    parts = _SENTENCE_END.split(buffer)
    if final:
        return [p.strip() for p in parts if p.strip()], ""
    complete, tail = parts[:-1], parts[-1]
    # A very long clause with no full stop: speak up to the last comma to cut latency.
    if not complete and len(tail) > 120 and "," in tail:
        head, _, rest = tail.rpartition(",")
        return [head.strip() + ","], rest
    return [p.strip() for p in complete if p.strip()], tail


class CallSession:
    def __init__(
        self,
        config: AppConfig,
        store: BorrowerStore,
        borrower: dict[str, Any],
        stt: STT,
        llm: Any,
        tts: TTS,
        send_json: SendJson,
        send_audio: SendAudio,
        call_id: Optional[str] = None,
        calls_path: str = "data/calls.jsonl",
        events_path: str = "data/events.jsonl",
        endpointer: Optional[Endpointer] = None,
        guided_opening: bool = True,
        recorder: Optional[CallRecorder] = None,
    ):
        self.rec = recorder
        self._stt_cancel = threading.Event()
        self._checked_in = False   # the agent just asked "are you still there?" and the customer answered
        self.config = config
        self.store = store
        self.borrower = borrower
        self.stt, self.llm, self.tts = stt, llm, tts
        self._send_json, self._send_audio = send_json, send_audio
        self.call_id = call_id or uuid.uuid4().hex[:12]
        self.calls_path = calls_path

        self.executor = ToolExecutor(config, store, borrower["id"], self.call_id, events_path=events_path)
        self.executor.language = borrower_language(config, borrower)
        # Speech recognition started early, at the customer's first short pause: (bytes of audio, future, cancel).
        self._early: Optional[tuple[int, Any, threading.Event]] = None
        self.endpointer = endpointer or Endpointer(
            silence_ms=config.voice.silence_ms, aggressiveness=config.voice.vad_aggressiveness
        )
        self._history = self._earlier_calls()
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": build_system_prompt(config, borrower) + self._history}
        ]
        self.transcript: list[dict[str, Any]] = []

        self.started_at = utc_now_iso()
        self._t0 = time.monotonic()
        self.ended = asyncio.Event()
        self.final_record: Optional[dict[str, Any]] = None

        self._turn_task: Optional[asyncio.Task] = None
        self._turn_phase = "idle"            # idle | stt | llm | speaking
        self._stt_audio = b""
        self._playback_end = 0.0
        self._bot_turn = 0
        self._spoken_this_turn: list[str] = []
        self._utt_started_during_bot = False
        self._last_activity = time.monotonic()
        self._idle_prompts = 0
        self._watch_task: Optional[asyncio.Task] = None
        self._muted_input = False
        self._finished = False
        self._user_turns = 0
        self._long_note_turn: Optional[int] = None
        self._say_again_streak = 0                 # "sorry, could you say that again?" in a row
        self._evasive_count = 0                    # "देखेंगे", "बाद में": vague answers so far
        self._reply_pending = False                # see _on_utterance
        self._promise_turn: Optional[int] = None   # the customer turn in which the promise was saved
        self._last_user_text = ""                  # what the customer said last (a promise needs a clear yes)
        self._signals: set[str] = set()            # what was noticed in the customer's last words
        self._deal: Optional[Deal] = None          # the offer on the table: amount, date, the rest, what is read back
        self._identity_ok = not guided_opening     # the customer confirmed their own name
        self._interest_said: Optional[date] = None  # the date the interest was last stated for
        self._rung = 0                             # how far up the ladder of "no" answers the call is
        self._recent: list[tuple[int, str]] = []   # (turn, sentence) of what was said lately, for the loop guard
        self._vague = 0                            # how often they said they will pay without a date or an amount
        self._verified_turn = 0
        self._grief = self._hard = 0               # how far the talk about a death / other trouble has come
        self._said_whatif = self._said_flirt = self._said_who = self._said_why = False
        self.sees_from_start = False               # a WhatsApp video call: the opening already said the agent can see them
        self._moved_times = 0
        self._moved_on = -9                        # the turn "how much, and by when?" was last added to an answer
        self._uturns = 0                           # how often they agreed and then backed out
        self._offer_turn: Optional[int] = None     # the turn they last offered something
        self._last_safe_line = ""
        self._said_before: dict[str, int] = {}   # every sentence the agent said (normalised) -> the turn it was said in
        self._skipped_repeat = ""
        self._blocked_claim = False
        # The strict first steps run in code: identity -> consent -> birth year/pincode -> then the model.
        self._stage = "identity" if guided_opening else "model"
        self._stage_misses = 0
        self._played: list[tuple[float, str]] = []  # (time it finishes playing, sentence) for what the agent said lately
        self._cut_note = ""                        # where the customer cut the agent off, for the next turn
        self._told: list[str] = []                 # what the customer told us that matters (trouble, offers, questions)
        self._late_offer: Optional[date] = None    # a date they offered that is after the latest allowed one
        self._fact_amounts: set[int] = set()       # interest and totals the call facts gave the model: true, so sayable
        self._free_now = False                     # they said "go ahead, I'm free" (even while outside): just carry on
        self._phrase_too_slow = False              # re-wording timed out once this call: fixed lines are said as they are
        if hasattr(tts, "loudness"):
            tts.loudness = 1.0                     # every call starts at normal loudness
        self._camera = False                       # the customer switched their own camera on
        self._cues: dict[str, Any] = {}
        self._camera_said = self._others_asked = self._scene_said = False

    def _earlier_calls(self) -> str:
        """What happened on this customer's earlier calls, so every call starts with the context a real agent would
        read first: a broken promise, a lost job mentioned last week, a call-back that was asked for."""
        try:
            with open(self.calls_path, encoding="utf-8") as f:
                calls = [c for c in (json.loads(line) for line in f if line.strip())
                         if c.get("borrower_id") == self.borrower["id"]]
        except (OSError, ValueError):
            return ""
        lines = []
        for c in calls[-3:]:
            promise = c.get("promise") or {}
            said = [t["text"] for t in c.get("transcript", []) if t.get("role") == "user"][-3:]
            lines.append(f"- {str(c.get('started_at', ''))[:10]}: {c.get('status_text') or c.get('outcome')}"
                         + (f"; promised {promise.get('amount')} on {promise.get('date')}" if promise else "")
                         + (f"; summary: {c['summary']}" if c.get("summary") else "")
                         + (f"; they said: " + " | ".join(f'"{s[:100]}"' for s in said) if said else ""))
        if not lines:
            return ""
        return ("\n\nEARLIER CALLS WITH THIS CUSTOMER (use this like a real agent who read the file: refer to a broken "
                "promise or their situation kindly, never as an accusation, and do not ask again what they already told "
                "you)\n" + "\n".join(lines) + "\n")

    # -- state -----------------------------------------------------------------

    def bot_is_speaking(self) -> bool:
        return time.monotonic() < self._playback_end

    @property
    def playback_end(self) -> float:
        """time.monotonic() value at which the queued bot audio finishes playing."""
        return self._playback_end

    def elapsed(self) -> float:
        return time.monotonic() - self._t0

    def _hint_lang(self) -> Optional[str]:
        """The language the call is in now ("en", "hi" or "bn"). Speech recognition expects it, but still notices
        when the customer starts speaking one of the other two, and says so."""
        return self._lang_key()

    def _add_transcript(self, role: str, text: str) -> None:
        self.transcript.append({"role": role, "text": text, "at": utc_now_iso()})

    def _append_user(self, text: str) -> None:
        """Merge consecutive user messages (happens when the borrower keeps talking). Notes from earlier turns are
        dropped: at ~220 tokens each they overflowed the model's memory after about ten turns, so it forgot how the
        call began and had to re-read everything before each reply (1.5 s became 5 s)."""
        for message in self.messages:
            if message["role"] == "user" and "[Internal note" in message["content"]:
                message["content"] = _OLD_NOTE.sub("", message["content"]).rstrip()
        if self.messages and self.messages[-1]["role"] == "user":
            self.messages[-1]["content"] += " " + text
        else:
            self.messages.append({"role": "user", "content": text})

    # -- lifecycle ---------------------------------------------------------------

    async def start(self) -> None:
        await self._send_json({"type": "status", "state": "connected"})
        text = opening_line(self.config, {**self.borrower, "sees_you": self.sees_from_start})
        self.messages.append({"role": "assistant", "content": text})
        self._turn_task = asyncio.create_task(self._speak_scripted(text))
        self._watch_task = asyncio.create_task(self._idle_watch())
        if hasattr(self.stt, "expect_money_words"):
            self.stt.expect_money_words = False
        prefill = getattr(self.llm, "prefill", None)
        if prefill:   # read the long system prompt into the model now, while the opening plays (saves ~3 s later)
            asyncio.get_running_loop().run_in_executor(None, prefill, list(self.messages), TOOL_DEFINITIONS)

    async def _speak_scripted(self, text: str) -> None:
        self._turn_phase = "speaking"
        self._bot_turn += 1
        await self._speak(text)
        self._turn_phase = "idle"

    async def hangup(self, reason: str = "borrower_hung_up") -> dict[str, Any]:
        await self._cancel_turn()
        return await self.finish(outcome=self.executor.outcome or reason)

    async def finish(self, outcome: Optional[str] = None) -> dict[str, Any]:
        if self._finished:
            return self.final_record or {}
        self._finished = True
        if self._watch_task:
            self._watch_task.cancel()
        outcome, status_text, follow_up = self.executor.final_status(
            outcome or self.executor.outcome or "no_resolution"
        )
        record = {
            "call_id": self.call_id,
            "borrower_id": self.borrower["id"],
            "borrower_name": self.borrower["name"],
            "started_at": self.started_at,
            "ended_at": utc_now_iso(),
            "duration_s": round(self.elapsed(), 1),
            "outcome": outcome,
            "status_text": status_text,
            "next_follow_up": follow_up,
            "summary": self.executor.summary,
            "consent": self.executor.consent,
            "identity_verified": self.executor.verified,
            "promise": self.executor.promise,
            "remaining": self.executor.remaining,
            "transcript": self.transcript,
            "actions": self.executor.actions,
        }
        append_jsonl(self.calls_path, record)
        self.store.update(self.borrower["id"], status=outcome, status_text=status_text,
                          next_follow_up=follow_up, last_call_id=self.call_id)
        self.final_record = record
        self.ended.set()
        await self._send_json({
            "type": "call_ended", "outcome": outcome, "status_text": status_text, "next_follow_up": follow_up,
            "summary": self.executor.summary, "identity_verified": self.executor.verified,
            "promise": self.executor.promise, "remaining": self.executor.remaining,
            "duration_s": record["duration_s"],
        })
        return record

    # -- microphone in -------------------------------------------------------------

    def set_muted(self, muted: bool) -> None:
        self._muted_input = muted
        if muted:
            self.endpointer.reset()

    async def on_mic(self, chunk: bytes) -> None:
        if self._finished or self._muted_input:
            return
        for kind, payload in self.endpointer.feed(chunk):
            if kind == "speech_start":
                self._utt_started_during_bot = self.bot_is_speaking()
                self._last_activity = time.monotonic()
            elif kind == "pause" and payload is not None:
                self._start_early_stt(payload)
            elif kind == "utterance" and payload is not None:
                await self._on_utterance(payload,
                                         reuse_early=getattr(self.endpointer, "last_utterance_matches_pause", False))
        if (
            self.endpointer.in_speech
            and self._turn_phase in ("speaking", "llm")
            and self.endpointer.sustained_speech_ms >= self.config.voice.barge_in_ms
            and self.bot_is_speaking()
        ):
            await self._interrupt()
        if self.endpointer.in_speech:
            self._last_activity = time.monotonic()

    def _start_early_stt(self, audio: bytes) -> None:
        """The customer paused briefly. Start recognising what they said now instead of waiting for the full silence
        that ends their turn, so the transcript (and the reply) come sooner. If they carry on talking, this result is
        only shown as a draft and the whole utterance is recognised again."""
        if self._utt_started_during_bot and self.bot_is_speaking():
            return
        if self._turn_phase == "stt" or (self._early and not self._early[1].done()):
            return                                   # one recognition at a time: they share the CPU
        loop = asyncio.get_running_loop()
        cancel = threading.Event()
        future = loop.run_in_executor(None, self.stt.transcribe, audio, self._hint_lang(), cancel)
        self._early = (len(audio), future, cancel)

        def show_draft(fut: Any) -> None:
            if fut.cancelled() or fut.exception() or not self._early or self._early[1] is not fut:
                return
            text = fut.result()[0]
            if text:
                asyncio.ensure_future(self._send_json({"type": "transcript_draft", "role": "user", "text": text}))
        future.add_done_callback(show_draft)

    def _take_early(self, audio: bytes, reuse: bool) -> Any:
        """The early recognition, if it covered exactly this utterance; otherwise stop it and return None."""
        early, self._early = self._early, None
        if not early:
            return None
        length, future, cancel = early
        if reuse and length <= len(audio):
            return future
        cancel.set()
        return None

    async def _on_utterance(self, audio: bytes, reuse_early: bool = False) -> None:
        if self._utt_started_during_bot and self.bot_is_speaking():
            self._take_early(audio, False)
            return  # short noise or echo while the bot talked, not a real interruption
        self._utt_started_during_bot = False
        if _peak(audio) < _MIN_SPEECH_PEAK:
            # A breath, a click or the fan: far too quiet to be words. It must not cancel the reply that is being
            # prepared (in one call it cut off the answer to the customer's long explanation with "say that again?").
            self._take_early(audio, False)
            if self.rec:
                self.rec.event("ignored_quiet_noise", audio_s=round(len(audio) / 32000, 1))
            return
        early = self._take_early(audio, reuse_early and self._turn_phase != "stt")
        if self._turn_phase == "stt":
            audio = self._stt_audio + audio   # borrower kept talking: transcribe both parts together
        # A reply to their previous words was still being worked out and nothing was said yet: if these new words
        # turn out empty, that reply is made after all instead of being lost.
        self._reply_pending = (self._turn_phase == "llm" and not self._spoken_this_turn and bool(self.messages)
                               and self.messages[-1]["role"] == "user")
        await self._cancel_turn()
        self._turn_task = asyncio.create_task(self._handle_utterance(audio, early))

    def _note_cut_off(self) -> None:
        """The customer talked over the agent. A sentence counts as said when it was queued, so the history claimed
        they heard sentences that were never played. Take what was not heard out of the history, and tell the model on
        the next turn exactly where it was cut off."""
        now = time.monotonic()
        unheard = [s for end, s in self._played if end - now > 0.25]       # still to come, or mostly not played
        self._played = []
        if not unheard:
            return
        # The screen showed these sentences when they were queued; say plainly that they were never heard.
        asyncio.ensure_future(self._send_json({"type": "cut_off", "text": " ".join(unheard)}))
        if self.rec:
            self.rec.event("cut_off", unheard=" ".join(unheard))
        for message in reversed(self.messages):
            if message["role"] == "assistant":
                content = message.get("content") or ""
                for sentence in unheard:
                    content = content.replace(sentence, "")
                message["content"] = (re.sub(r"\s+", " ", content).strip() + " …").strip()
                break
        self._cut_note = (
            f"The customer cut you off; they did NOT hear: \"{' '.join(unheard)[:300]}\". Pick up from what they just "
            "said. If it matters (a question, their trouble, an offer, an objection), answer that first. If they only "
            "talked over an important point of yours (an amount, a date, a limit), you may say, like a real person, "
            "\"पूरी बात तो सुन लीजिए\" / \"please let me finish\" and then make that point in a few words. Never repeat "
            "everything word for word.")

    async def _interrupt(self) -> None:
        logger.info("Barge-in")
        self._note_cut_off()
        await self._cancel_turn()
        await self._send_json({"type": "clear"})
        self._playback_end = 0.0
        self._utt_started_during_bot = False

    async def _cancel_turn(self) -> None:
        task = self._turn_task
        if task and not task.done():
            self._stt_cancel.set()      # a speech-recognition run in a worker thread cannot be cancelled, only told to stop
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._turn_task = None
        self._commit_spoken_partial()
        self._turn_phase = "idle"

    def _commit_spoken_partial(self) -> None:
        # Interrupted mid-reply: make history reflect only what the borrower actually heard.
        if self._spoken_this_turn and self.messages and self.messages[-1]["role"] == "user":
            self.messages.append({"role": "assistant", "content": " ".join(self._spoken_this_turn) + " …"})
        self._spoken_this_turn = []

    # -- one turn -------------------------------------------------------------------

    async def _handle_utterance(self, audio: bytes, early: Any = None) -> None:
        loop = asyncio.get_running_loop()
        self._turn_phase = "stt"
        self._stt_audio = audio
        cancel = self._stt_cancel = threading.Event()
        clip = self.rec.utterance(audio) if self.rec else ""
        began = time.monotonic()
        try:
            result = None
            if early is not None:
                try:
                    result = await early          # usually already finished: recognised during the pause
                except Exception:
                    result = None
            if result is None:
                result = await loop.run_in_executor(None, self.stt.transcribe, audio, self._hint_lang(), cancel)
            text, lang = result
        except Exception as exc:
            logger.exception("STT failed")
            if self.rec:
                self.rec.event("stt_error", clip=clip, error=str(exc))
            await self._send_json({"type": "error", "message": f"Speech recognition failed: {exc}"})
            self._turn_phase = "idle"
            return
        stt_s = round(time.monotonic() - began, 2)
        if self.rec:
            self.rec.event("heard", clip=clip, audio_s=round(len(audio) / 32000, 1), stt_s=stt_s, text=text,
                           lang=lang, early=early is not None)
        self._stt_audio = b""
        if not text:
            self._turn_phase = "idle"
            if self._reply_pending:          # these words were noise; answer what they said before after all
                self._reply_pending = False
                if not await self._hard_stop():
                    await self._respond()
                    await self._enforce_after_turn()
                return
            # They clearly spoke but nothing usable came out. Say so now, like a person on a bad line would, instead
            # of going quiet and asking "are you there?" 20 seconds later.
            if len(audio) >= _SAY_AGAIN_MIN_BYTES and self._say_again_streak < 3 and not self.executor.ended:
                self._say_again_streak += 1
                self._last_activity = time.monotonic()
                lines = {1: guided.SAY_AGAIN, 2: guided.LOUDER}.get(self._say_again_streak, guided.BAD_LINE)
                line = adapt_gender(lines[self._lang_key()], self.config.company.agent_gender)
                self._bot_turn += 1
                self._turn_phase = "speaking"
                await self._speak(line)
                self.messages.append({"role": "assistant", "content": line})
                self._turn_phase = "idle"
            return
        self._say_again_streak = 0
        self._reply_pending = False
        self._last_user_text = text

        self._last_activity = time.monotonic()
        self._idle_prompts = 0
        self._user_turns += 1
        self._add_transcript("user", text)
        if self.rec:
            self.rec.line("CUSTOMER", text, f"{clip}, recognised in {stt_s}s")
        await self._send_json({"type": "transcript", "role": "user", "text": text, "lang": lang})
        switched = guided.detect_language_request(text)
        language_note = ""
        if switched:
            handled, language_note = await self._maybe_switch_language(switched, text)
            if handled:
                return
        elif self._lang_key() != "bn" and guided.sounds_bengali(text):
            # Bengali words written in Hindi letters ("तुमी की बंगला बोज हो"): they are speaking Bengali.
            _handled, language_note = await self._maybe_switch_language("bn", text, auto=True)
        elif self._lang_key() == "bn" and guided.sounds_hindi(text):
            _handled, language_note = await self._maybe_switch_language("hi", text, auto=True)
        elif self._lang_key() != "bn" and guided.sounds_bengali_roman(text):
            # Bengali heard as English letters ("akhon bolo ki bolbe"): they are speaking Bengali.
            _handled, language_note = await self._maybe_switch_language("bn", text, auto=True)
        elif lang in ("en", "hi", "bn") and lang != self._lang_key() and len(text.split()) >= _SWITCH_MIN_WORDS:
            # They simply started speaking another language: carry on in it, without making a fuss. Not on a lone
            # "Yes" or "OK": Hindi speakers say those all the time (one "Yes." switched a call to English).
            _handled, language_note = await self._maybe_switch_language(lang, text, auto=True)
        note = await self._screen_customer(text)
        if hasattr(self.stt, "expect_money_words"):
            self.stt.expect_money_words = self.executor.consent is True
        if language_note:
            note = " ".join(n for n in (note, language_note) if n)
        if self._checked_in:
            self._checked_in = False
            note = " ".join(n for n in (note, "You had just asked if they are still there and they answered. Carry on "
                                              "from where the conversation was. Do NOT introduce yourself again or "
                                              "ask who they are.") if n)
        if self._stage != "model":
            handled, guided_note = await self._guided_step(text)
            if handled:
                return
            note = " ".join(n for n in (note, guided_note) if n)
        elif await self._others_first(text):
            return
        elif self._consent_by_code(text):
            # The model asked "is this a good time?" and they said yes: record it in code (the model once looped on
            # the question four times without ever recording the yes).
            await self._state_overdue(text)
            return
        self._remember(text)
        if guided.says_go_ahead(text):
            self._free_now = True
        if _CANT_HEAR.search(text):
            note = " ".join(n for n in (note, self._speak_up()) if n)
        if _SEE_ME.search(text):
            note = " ".join(n for n in (note, self._see_me_note()) if n)
        if _JOKE.search(text) and not self._signals & {"abuse", "distress", "hardship"}:
            note = " ".join(n for n in (note, "The customer is joking or laughing. Laugh along lightly first, like a "
                                              "real person (\"हाहा\" / \"haha, good one\"), say one friendly word about it, "
                                              "then carry on. Never laugh at their trouble.") if n)
        if self._cut_note:
            note = " ".join(n for n in (note, self._cut_note) if n)
            self._cut_note = ""
        if self._lang_key() == "bn":
            note = " ".join(n for n in (note, _BENGALI_TURN_NOTE) if n)
        note = " ".join(n for n in (note, self._camera_note(), self._call_facts(text)) if n)
        suffix =f"\n\n[Internal note for you. The customer did not say this: {note}]" if note else ""
        if await self._reidentify(text):
            return
        if await self._enough_step(text) or await self._trouble_step(text) or await self._question_step(text):
            return
        if await self._deal_step(text):
            return
        if await self._no_ladder(text):
            return
        self._append_user(text + suffix)
        if await self._hard_stop():
            return
        await self._respond()
        await self._enforce_after_turn()

    # -- what the model must know every turn ------------------------------------------------------

    def _remember(self, text: str) -> None:
        """Keep what the customer said that a person would remember for the rest of the call: their trouble, what they
        offered, what they asked. The model is reminded of it every turn (it forgot "my job is gone", said five times)."""
        ex = self.executor
        # Amounts the customer said may be said back ("दो हज़ार से नहीं होगा"). One call blocked the agent from repeating
        # the customer's own ₹2,000 as a "made-up amount".
        self._fact_amounts |= {a for a in find_amounts(text) if a >= 100}
        if not ex.verified:
            return
        h = hear(text, ex.today(), ex.max_promise_date(), self._deal.date if self._deal else None)
        if h.late_date:
            self._late_offer = h.late_date
        if self._signals & {"hardship", "cash_shortage", "distress"} or h.anything() or h.past_date \
                or _INFO_QUESTION.search(text):
            short = text if len(text) <= 140 else text[:140] + "…"
            if short not in self._told:
                self._told = (self._told + [short])[-5:]

    def _hardship_known(self) -> bool:
        """They already told the agent about real trouble (job, health, a divorce, a death) in this call."""
        return "hardship" in self._signals or any(_HARDSHIP_WORDS.search(t) for t in self._told)

    def _see_me_note(self) -> str:
        """"Can you see me?": answer from what the camera really shows, like a person on a video call. Only neutral,
        visible details that CLIP was sure of (glasses, cap, what they wear, where they are), never their face or body;
        and honestly "not clearly" when the picture is dark, blurred or empty."""
        if not self._camera:
            return ("The customer asks if you can see them, but their camera is off. Say simply that you can't see them "
                    "because the camera is off, and that it's completely fine.")
        if self._cues.get("present") is False or not self._cues.get("clear", True):
            return ("The customer asks if you can see them. You cannot see them clearly right now (dark, blurred or out "
                    "of view). Say so honestly and lightly, that it's okay, and carry on. Do not guess anything.")
        look, details = self._cues.get("look") or {}, []
        if look.get("glasses") is True:
            details.append("they wear glasses (चश्मा)")
        if look.get("cap") is True:
            details.append("they wear a cap")
        top, colour = look.get("top"), look.get("colour")
        if top or colour:
            details.append(f"they wear a {colour + ' ' if colour else ''}{top or 'top'}"
                           + (f" ({_COLOUR_HI.get(colour, '')} कपड़े)" if colour in _COLOUR_HI else ""))
        scene = self._cues.get("scene")
        if scene in ("home", "office", "outdoors", "vehicle"):
            details.append({"home": "they seem to be at home", "office": "they seem to be at work",
                            "outdoors": "they seem to be outside", "vehicle": "they seem to be in a vehicle"}[scene])
        if not details:
            return ("The customer asks if you can see them. Yes, you can see them. Say so warmly in a few words, without "
                    "describing them, and carry on.")
        return ("The customer asks if you can see them. Yes: answer like a real person on a video call, warmly, with ONE "
                "or two of these visible details, e.g. \"हाँ, दिख रहे हैं, आपने चश्मा पहना है\": " + "; ".join(details)
                + ". Nothing else about how they look (never face, body, age or looks). Then carry on.")

    def _speak_up(self) -> str:
        """They cannot hear well: louder for the rest of the call, and the model repeats its point, short and slower."""
        if hasattr(self.tts, "loudness"):
            self.tts.loudness = min(_LOUDEST, self.tts.loudness * _LOUDER_STEP)
        if self.rec:
            self.rec.event("speak_up", loudness=round(getattr(self.tts, "loudness", 1.0), 2))
        return ("The customer could not hear you well. Your voice is now louder. Briefly say sorry for the bad line, then "
                "say your last point again in a few simple words, slowly. Do not treat this as a refusal or confusion.")

    def _call_facts(self, text: str) -> str:
        """The numbers and rules of this call in plain words, so the model reasons with facts instead of guessing. Old
        notes are removed from the history (see _append_user), so this costs the same every turn."""
        ex = self.executor
        if not ex.verified or ex.ended:
            return ""
        lang, b = self._lang_key(), ex.borrower
        amt = lambda value: spoken_amount(value, lang)                                  # noqa: E731
        when = lambda value: f"{value.isoformat()} ({spoken_date(value, lang)})"        # noqa: E731
        latest, overdue, minimum = ex.max_promise_date(), ex.overdue_amount(), ex.min_partial_amount()
        lines = [f"CALL FACTS (always correct; use only these numbers): overdue now {amt(overdue)} (EMI "
                 f"{amt(int(b['emi_amount']))} plus late fee {amt(int(b['late_fee']))}). Smallest part payment allowed: "
                 f"{amt(minimum)}. Latest payment date allowed: {when(latest)}. Today: {ex.today().isoformat()}."]
        rate = float(b.get("interest_rate") or 0)
        h = hear(text, ex.today(), latest, self._deal.date if self._deal else None)
        asked_for = h.date or h.late_date or h.rest_date or h.rest_month or self._late_offer
        if rate and asked_for:
            interest = ex.interest_until(asked_for)
            self._fact_amounts |= {interest, overdue + interest}       # figures the agent may now say (see _false_claim)
            lines.append(f"If paid on {when(asked_for)}: interest {amt(interest)}, total {amt(overdue + interest)}.")
        elif rate:
            interest = ex.interest_until(latest)
            self._fact_amounts |= {interest, overdue + interest}
            lines.append(f"Interest is {rate:g}% a year on the EMI and keeps adding up every day it is late; by "
                         f"{when(latest)} it is {amt(interest)}.")
        else:
            lines.append("No interest rate is on file: never state an interest figure; say a colleague will confirm it.")
        deal = self._deal
        if deal and (deal.amount or deal.date):
            offer = " ".join(p for p in (amt(deal.amount) if deal.amount else "", f"on {when(deal.date)}" if deal.date else "") if p)
            fit = (" (below the smallest part payment)" if deal.amount and deal.amount < minimum else "")
            lines.append(f"Their offer so far: {offer}{fit}.")
        if self._late_offer and not (deal and deal.date):
            lines.append(f"They offered {when(self._late_offer)}, which is AFTER the latest allowed date.")
        if self._told:
            lines.append("What the customer has told you (remember it and refer to it, never ask again): "
                         + " | ".join(f'"{t}"' for t in self._told) + ".")
        if _INFO_QUESTION.search(text):
            lines.append("They just asked a question. ANSWER IT FIRST, directly, with the facts above. If they ask what "
                         "happens if they pay late or not at all: say calmly that interest keeps adding up (give the "
                         "figure), the late fee stays, and paying soon keeps the account in good standing. No threats.")
        if self._hardship_known():
            asked = (deal.asked.get("minimum", 0) if deal else 0)
            if asked >= 2 or (deal and deal.amount and deal.amount < minimum):
                lines.append(f"They have real trouble and cannot reach the smallest part payment. Do NOT repeat the "
                             f"minimum again. Say you understand their situation, that you will pass their case and their "
                             f"offer to our {self.config.persuasion.escalation_team}, who can look at it, then call "
                             "escalate_to_strategy_expert and end_call with outcome escalated_strategy.")
        return " ".join(lines)

    # -- the scripted first steps -------------------------------------------------------------

    async def _phrase(self, line: str) -> str:
        """The code decides WHAT must be said (an amount read back, the next question); the model says it in its own words,
        reacting to what the customer just said, so the agent never sounds like a recording. The result is checked: same
        amounts, same dates, same language, the question kept, no claim the line did not make. Anything else falls back
        to the fixed line, so a wrong amount can never reach the customer."""
        if not getattr(self.llm, "can_phrase", False) or not line.strip() or self._phrase_too_slow:
            return line
        msgs = [dict(m) for m in self.messages]
        if not msgs or msgs[-1]["role"] != "user":
            return line                       # nothing new from the customer to react to
        lang = self._lang_key()
        script = {"en": "English", "hi": "Hindi (Devanagari script)", "bn": "Bengali (Bengali script only)"}[lang]
        msgs[-1] = {**msgs[-1], "content": msgs[-1]["content"] + (
            f"\n\n[Internal note for you. The customer did not say this: Reply in {script}. Make exactly this point, in your "
            f"own fresh words, first reacting in a few words to what they just said: \"{line}\" Keep every amount and date "
            "exactly as in it, and keep its question if it has one. Add no other amount, date, promise or fact. One or two "
            "short sentences, no tools. If they keep dodging or contradict themselves, sound firm and a little impatient; "
            "never rude, never a threat.]")}
        parts: list[str] = []

        async def collect() -> None:
            stream = self.llm.stream_chat(msgs, None)
            try:
                async for kind, value in stream:
                    if kind == "text":
                        parts.append(value)
            finally:
                await stream.aclose()          # on a timeout this stops the model at once, so the next reply is not held up

        try:
            # Never wait long for nicer words: a fixed line used to be instant, and on a busy graphics card the model
            # once took 17 s, so the customer heard nothing after giving their name and the call died.
            await asyncio.wait_for(collect(), _PHRASE_TIMEOUT_S)
        except asyncio.TimeoutError:
            self._phrase_too_slow = True          # this call's model is too slow for it: no more waiting this call
            if self.rec:
                self.rec.event("phrase_timeout", line=line)
            return line
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Could not phrase a line; the fixed line is used")
            return line
        out = "".join(parts)
        out = re.sub(r"\s+", " ", out).strip()
        ok = self._same_point(line, out)
        if self.rec:
            self.rec.event("phrased", line=line, said=out, used=ok)
        return out if ok else line

    def _same_point(self, line: str, out: str) -> bool:
        ex, lang = self.executor, self._lang_key()
        if not out or not _clean_reply(out) or len(out) > 2 * len(line) + 120:
            return False
        devanagari, bengali = bool(re.search(r"[ऀ-ॿ]", out)), bool(re.search(r"[ঀ-৿]", out))
        if (lang == "hi" and (bengali or not devanagari)) or (lang == "bn" and (devanagari or not bengali)) \
                or (lang == "en" and (devanagari or bengali)):
            return False
        today = ex.today()
        # Every amount and date of the line must be in the reply. The reply may also echo the customer's own numbers
        # ("दो हज़ार से तो बात नहीं बनेगी"), but never bring in one that neither the line nor the customer said.
        heard = next((m.get("content") or "" for m in reversed(self.messages) if m["role"] == "user"), "")
        heard = _OLD_NOTE.sub("", heard)
        for find in (find_amounts, lambda t: find_dates(t, today)):
            need, got, theirs = set(find(line)), set(find(out)), set(find(heard))
            if not need <= got or not got <= need | theirs:
                return False
        if line.rstrip().endswith("?") and "?" not in out:
            return False
        for claim in (_CLAIMS_SAVED, _CLAIMS_SENT):
            if claim.search(out) and not claim.search(line) and not ex.promise:
                return False
        company = self.config.company
        return check_bot_text(out, ex.verified, borrower_language(self.config, self.borrower), company.agent_name,
                              company.name, ex.identity_locked, self.config.calling.require_security_check).ok

    async def _say_scripted(self, text: str, exact: bool = False) -> None:
        """Speak a line the code decided on, in the model's own words unless ``exact``, and keep it in its memory."""
        self._turn_phase = "llm"
        if not exact:
            text = await self._phrase(adapt_gender(text, self.config.company.agent_gender))
        text = adapt_gender(text, self.config.company.agent_gender)
        self._turn_phase = "speaking"
        self._bot_turn += 1
        self._spoken_this_turn = []
        await self._speak(text)
        self.messages.append({"role": "assistant", "content": text})
        self._spoken_this_turn = []
        self._turn_phase = "idle"
        await self._send_json({"type": "status", "state": "listening"})

    async def _reply(self, text: str, line_key: str, next_stage: Optional[str] = None) -> None:
        """Record what the customer said, optionally move to the next step, and speak the scripted line."""
        self._append_user(text)
        if next_stage is not None:
            self._stage, self._stage_misses = next_stage, 0
        company = self.config.company
        spoken = guided.line(line_key, self._lang_key(), self.borrower, agent=company.agent_name, company=company.name)
        if line_key.endswith("_again") and self._stage_misses >= 2:
            # Asked once already and still unclear: ask them to speak up instead of the same words a third time.
            spoken = guided.LOUDER_HINT[self._lang_key()] + re.split(r"(?<=[।.!?])\s+", spoken.strip())[-1]
        await self._say_scripted(adapt_gender(spoken, company.agent_gender))

    def _miss(self, limit: int) -> bool:
        """The customer's answer was unclear. True = ask again; False = give up and let the model deal with it."""
        self._stage_misses += 1
        if self._stage_misses > limit:
            self._stage = "model"
            return False
        return True

    def _consent_by_code(self, text: str) -> bool:
        ex = self.executor
        if ex.verified or ex.consent is not None or ex.ended or guided.is_negative(text):
            return False
        last_agent = next((m.get("content") or "" for m in reversed(self.messages) if m["role"] == "assistant"), "")
        # Only for the customer themself, and only a real yes. Without the name check this once let anyone who said
        # "yes" hear about the loan, and a mere question ("why are you calling?") counted as consent.
        if not (self._identity_ok and _ASKS_CONSENT.search(last_agent) and guided.is_affirmative(text)):
            return False
        ex.dispatch("record_consent", {"consented": True})
        asyncio.ensure_future(self._send_json({"type": "tool", "name": "record_consent", "args": {"consented": True},
                                               "result": {"success": True}, "auto": True}))
        return True

    async def _reidentify(self, text: str) -> bool:
        """The opening was handed to the model before the name was confirmed, and now they say who they are: go back to
        the scripted consent question."""
        ex = self.executor
        if (self._identity_ok or self._stage != "model" or ex.verified or ex.ended or ex.consent is not None
                or self._signals & _DEAL_WAITS or not guided.says_own_name(text, self.borrower)
                or guided.speaks_for_someone_else(text)):
            return False
        self._identity_ok = True
        await self._reply(text, "ask_consent", "consent")
        return True

    async def _guided_step(self, text: str) -> tuple[bool, str]:
        """Handle one customer answer during the scripted opening.

        Returns (handled, note). handled=True means a fixed line was spoken and the model is not needed this turn.
        handled=False hands the turn to the model, with an optional note that steers it.
        """
        ex, key, borrower = self.executor, self._lang_key(), self.borrower
        if ex.verified or ex.ended:
            self._stage = "model"
            return False, ""
        signals = detect_signals(text)
        if signals - _OPENING_SIGNALS:
            return False, ""          # stop calling, distress, "are you a robot?" ...: the model and guardrails handle it
        asks_who = bool(signals & {"who_are_you", "confused"})
        if _FLIRT.search(text) and not self._said_flirt:
            self._said_flirt = True
            again = "ask_identity_again" if self._stage == "identity" else "ask_consent_again"
            mine = re.search(r"(?:मेरे|मुझ|मुझसे|मेरी)\s*(?:से|ही|बात)|\bspeaking\b", text)
            if self._stage == "identity" and mine and not guided.speaks_for_someone_else(text):
                self._identity_ok, again, self._stage, self._stage_misses = True, "ask_consent", "consent", 0
            self._append_user(text)
            company = self.config.company
            ask = guided.line(again, key, borrower, agent=company.agent_name, company=company.name)
            ask = re.sub(r"^(?:माफ़ कीजिए, आवाज़ साफ़ नहीं आई।|Sorry, I didn't catch that\.?)\s*", "", ask)
            await self._say_scripted(adapt_gender(self._line("flirt") + " " + ask, company.agent_gender), exact=True)
            return True, ""

        if self._stage == "identity":
            says_name = guided.says_own_name(text, borrower)
            if guided.speaks_for_someone_else(text):
                # Somebody else answered: say nothing about why, say goodbye, hang up.
                self._append_user(text)
                await self._force_end("wrong_person", guided.line("wrong_person", key, borrower),
                                      "Someone else answered the phone.")
                return True, ""
            if guided.is_negative(text) and not says_name:
                self._stage = "model"                 # wrong person, "he is not here", ...
                return False, ""
            if says_name or (guided.is_affirmative(text) and not asks_who) or _GARBLED_YES.search(text) \
                    or (_MINE.search(text) and not asks_who):
                self._identity_ok = True
                await self._reply(text, "ask_consent", "consent")
                return True, ""
            if asks_who:
                # "Who are you? Why are you calling?": a fair question, not a miss. Say who we are, ask again.
                await self._reply(text, "who_identity")
                return True, ""
            if _clear_sentence(text):
                # A clear sentence is not a bad line. Say who is calling, once; the model said "मैं अमित जी के खाता से बोल रही हूँ".
                if not self._said_who:
                    self._said_who = True
                    await self._reply(text, "who_identity")
                    return True, ""
                return False, guided.NOTE_CLEAR_BUT_OPEN
            if self._miss(3):
                await self._reply(text, "ask_identity_again")
                return True, ""
            return False, ""

        if self._stage == "consent":
            if guided.is_negative(text):                  # "No, I'm busy right now" (not a yes because of "right")
                self._stage = "model"
                return False, guided.NOTE_DECLINED
            if asks_who and not guided.is_affirmative(text):
                await self._reply(text, "who_consent")
                return True, ""
            if guided.is_affirmative(text) or asks_who or _GO_AHEAD.search(text) or _SHORT_GO.search(text) \
                    or _GARBLED_YES.search(text) or any(phonetic.skeleton(w).startswith("skt") for w in phonetic.words(text)):   # "हाँ बताइए, किस लिए फोन किया?" = go ahead
                if await self._others_first(text):
                    return True, ""
                await self._auto_tool("record_consent", {"consented": True})
                if not self.config.calling.require_security_check:
                    self._stage = "model"             # no security question: straight to the loan
                    await self._state_overdue(text)
                    return True, ""
                await self._reply(text, "ask_birth_year", "verify")
                return True, ""
            if _clear_sentence(text):
                # A clear sentence that is neither yes nor no: in one call "किस चीज़ के लिए कॉल कर रहे हो?" got "आवाज़ साफ़
                # नहीं आई, ज़ोर से बोलिए" three times. A person answers it and asks again.
                if not self._said_why:
                    self._said_why = True
                    await self._reply(text, "who_consent")
                    return True, ""
                return False, guided.NOTE_CLEAR_BUT_OPEN
            if self._miss(3):
                await self._reply(text, "ask_consent_again")
                return True, ""
            return False, guided.NOTE_NO_ANSWER

        if self._stage == "verify":
            found = guided.extract_verification(text)
            if found is None:
                if self._miss(2):
                    await self._reply(text, "ask_birth_year_again")
                    return True, ""
                return False, guided.NOTE_NO_ANSWER
            field, value = found
            result = await self._auto_tool("verify_identity", {"field": field, "value": value})
            if result.get("verified"):
                self._stage = "model"
                return False, guided.NOTE_VERIFIED
            self._append_user(text)
            if ex.identity_locked:
                await self._force_end("identity_failed", guided.GOODBYE_IDENTITY[key],
                                      "Could not verify the customer's identity.")
            else:
                await self._say_scripted(guided.line("ask_again_mismatch", key, borrower))
            return True, ""

        return False, ""

    # -- guardrails that do not trust the model -------------------------------------------

    def _lang_key(self) -> str:
        lang = borrower_language(self.config, self.borrower)
        return lang if lang in ("en", "bn") else "hi"

    async def _maybe_switch_language(self, wanted: str, text: str, auto: bool = False) -> tuple[bool, str]:
        """The customer asked for English, Hindi or Bengali. Switch for the rest of the call.

        Returns (handled, note). handled=True: a fixed line was spoken and the turn is over. Otherwise the model
        carries on, in the new language, with the note.
        """
        current = borrower_language(self.config, self.borrower)
        if wanted == current or (wanted == "hi" and current == "hinglish"):
            return False, ""                       # already speaking it
        can_speak = getattr(self.tts, "has_voice", lambda _lang: True)
        if wanted == "bn" and not can_speak("bn"):
            if auto:
                return False, ""                   # no Bengali voice: just carry on in the current language
            self._append_user(text)
            await self._say_scripted(guided.NO_BENGALI_VOICE[self._lang_key()])
            return True, ""
        self.borrower = {**self.borrower, "language": wanted}
        self.executor.language = wanted
        self.messages[0]["content"] = build_system_prompt(self.config, self.borrower) + self._history
        self.executor._log("language_switch", to=wanted, was=current)
        if self.rec:
            self.rec.event("language_switch", to=wanted, was=current, auto=auto)
        key = self._lang_key()
        names = {"en": "English", "hi": "Hindi", "bn": "Bengali"}
        if auto:
            return False, (f"The customer is now speaking {names[wanted]}. From now on reply only in {names[wanted]}, "
                           "without commenting on the switch, and carry on from where the conversation was.")
        stage_line = {"identity": "restate_identity", "consent": "restate_consent",
                      "verify": "restate_birth_year"}.get(self._stage)
        if stage_line:                             # still in the scripted opening: ask the pending question again
            self._append_user(text)
            await self._say_scripted(guided.LANGUAGE_ACK[key] + " " + guided.line(stage_line, key, self.borrower))
            return True, ""
        return False, (f"The customer asked to continue in {names[wanted]}. From now on speak only {names[wanted]}. "
                       "Confirm in one short sentence, then carry on from where the conversation was.")

    async def _auto_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        result = self.executor.dispatch(name, args)
        await self._send_json({"type": "tool", "name": name, "args": args, "result": result, "auto": True})
        return result

    async def _screen_customer(self, text: str) -> str:
        """Read what the customer said. Run mandatory actions in code; return a note to steer the model."""
        return await self._screen_signals(text)

    async def _state_overdue(self, text: str) -> None:
        """They agreed to talk: say what is overdue and ask for it. Scripted, so the amount is right and the question
        is always asked."""
        self._verified_turn = self._user_turns
        details = await self._auto_tool("get_loan_details", {})
        self._append_user(text)
        key = self._lang_key()
        days = (f"{details['days_past_due']} days" if key == "en" else details["days_past_due_spoken"])
        line = self._line("overdue", days=days, amount=int(details["overdue_amount"]))
        await self._say_scripted(self._scene_remark() + line)

    # -- the offer: heard, read back, agreed, saved ---------------------------------------------------

    def _line(self, key: str, **values: Any) -> str:
        return say(key, self._lang_key(), **values)

    def _deal_for(self) -> Deal:
        ex = self.executor
        if self._deal is None:
            self._deal = Deal(ex.overdue_amount(), ex.min_partial_amount(), ex.max_promise_date())
        return self._deal

    async def _deal_say(self, text: str, line: str) -> bool:
        question = _norm(re.split(r"(?<=[।.!?])\s+", line.strip())[-1])
        reading_back = bool(self._deal and self._deal.pending)     # saying the offer again to a confused customer is fine
        if not reading_back and len(question) >= _REPEAT_MIN_CHARS and any(
                0 < self._bot_turn + 1 - turn <= 5 and question in said for turn, said in self._recent):
            # The same scripted question again ("कम से कम बारह हज़ार नौ सौ पचास तो देने होंगे" three times in a row, while
            # the customer talked about losing their job). A person would answer what was said: the model does, with
            # the call facts in its note.
            if self.rec:
                self.rec.event("scripted_repeat_skipped", line=line)
            return False
        self._append_user(text)
        await self._say_scripted(line)
        return True

    def _read_back(self, deal: Deal) -> str:
        """The exact words that will be saved if they say yes."""
        amount = deal.amount or deal.overdue
        deal.pending, deal.phase = (amount, deal.date), "confirm"
        interest, extra = self.executor.interest_until(deal.date), ""
        if interest > 0 and deal.date != self._interest_said:
            self._interest_said = deal.date
            extra = self._line("interest", date=deal.date, interest=interest)
        rest, when = deal.rest_amount(amount), rest_when(deal.rest_date, deal.rest_month, self._lang_key())
        if rest and when:
            return extra + self._line("confirm_rest", amount=amount, date=deal.date, rest=rest, when=when)
        return extra + self._line("confirm", amount=amount, date=deal.date)

    async def _deal_step(self, text: str) -> bool:
        """Handle an offer, a yes or no to a read-back, or the date of the rest. True = this turn is done."""
        ex, deal = self.executor, None
        if not ex.verified or ex.ended or self._finished or self._stage != "model":
            return False
        deal = self._deal_for()
        farewell = phonetic.is_farewell(text)
        if await self._uturn(text, deal):
            return True
        if self._signals & _DEAL_WAITS:
            deal.pending = None                 # whatever was read back is off the table until it is read back again
            if deal.phase == "confirm":
                deal.phase = ""
            return False
        paying = date.fromisoformat(ex.promise["date"]) if ex.promise else deal.date
        h = hear(text, ex.today(), deal.latest, paying)

        if ex.promise:
            return await self._after_promise(text, deal, h, farewell)

        if _INFO_QUESTION.search(text) and not (deal.pending and phonetic.is_explicit_yes(text)):
            # "I'll pay all of it on 12 February, but how much interest by then, what's my total?" Their offer is kept,
            # and the model answers the question with the figures in the call facts.
            if deal.take(h):
                deal.pending, deal.phase = None, ""
            return False

        same_terms = bool(deal.pending) and ((h.amount == deal.pending[0]) or (h.date == deal.pending[1]))
        yes = phonetic.is_yes(text, same_terms) and (not farewell or phonetic.is_explicit_yes(text))
        changed = deal.take(h)
        if h.anything():
            self._offer_turn = self._user_turns
            if self.rec:
                self.rec.event("offer_understood", date=str(deal.date or ""), amount=deal.amount, partial=deal.partial,
                               rest=str(deal.rest_date or deal.rest_month or ""))

        if deal.pending:
            restated = (h.amount, h.date) == deal.pending and not phonetic.has_no(text) and not phonetic.is_question(text)
            if (yes or restated) and not changed:
                return await self._save_deal(text, deal, farewell)
            if changed or h.anything():
                return await self._ask_next(text, deal, h)
            if phonetic.is_no(text) or phonetic.has_no(text):
                deal.pending, deal.phase = None, ""
                deal.date = deal.amount = None
                deal.partial = False
                return await self._deal_say(text, self._line("again"))
            if self._signals & {"confused", "not_listening", "are_you_there"}:
                return await self._deal_say(text, self._read_back(deal))
            if farewell and deal.may_ask("before_goodbye", 1):      # leaving without a clear answer: ask just once
                amount, when = deal.pending
                return await self._deal_say(text, self._line("yes_or_no", amount=amount, date=when))
            if farewell or phonetic.is_question(text) or self._signals & {"who_are_you", "evasive", "cash_shortage"}:
                return False                    # a real question: answer it; the read-back still stands
            if deal.may_ask("yes_or_no", 2):
                amount, when = deal.pending
                return await self._deal_say(text, self._line("yes_or_no", amount=amount, date=when))
            deal.pending = None
            return False

        if (yes or phonetic.will_pay(text)) and not farewell and not (h.date or h.amount or h.partial):
            asked = next((m.get("content") or "" for m in reversed(self.messages) if m["role"] == "assistant"), "")
            if asked.rstrip().endswith("?"):
                # only the question itself: an earlier sentence may mention other dates and amounts
                question = re.split(r"(?<=[।.!?])\s+", asked.strip())[-1]
                offered = hear(question, ex.today(), deal.latest, deal.date)
                if offered.date and deal.phase != "minimum":
                    deal.date = offered.date
                    if deal.amount is None and not deal.partial and not offered.amount:
                        deal.amount = deal.overdue        # asked to pay "this payment today", and they will: all of it
                    if offered.amount and deal.minimum <= offered.amount <= deal.overdue:
                        deal.amount, deal.partial = offered.amount, offered.amount < deal.overdue
                    return await self._ask_next(text, deal, h)
        if deal.phase == "minimum" and not h.anything() and (phonetic.is_no(text) or phonetic.has_no(text)):
            deal.amount, deal.partial, deal.phase = None, True, ""     # too little is not on the table any more
        if deal.phase == "minimum" and yes and not h.amount:
            deal.amount, deal.partial = deal.minimum, True
            return await self._ask_next(text, deal, h)
        if changed or h.late_date or (h.rest_month and not deal.date) or (h.anything() and deal.phase):
            return await self._ask_next(text, deal, h)
        if h.partial and deal.date:
            return await self._ask_next(text, deal, h)
        if deal.phase in ("amount", "date", "minimum", "late") and self._signals & {"confused", "not_listening"}:
            return await self._ask_next(text, deal, h)
        return False

    async def _enough_step(self, text: str) -> bool:
        """One real customer said seven times that they would pay next month but could not name a day, quoted the RBI rules,
        and was asked "कितने रुपये, और किस तारीख तक?" every time. Twice vague, or one complaint, and the agent lets go."""
        ex = self.executor
        if (not ex.verified or ex.ended or self._finished or ex.promise or self._stage != "model" or (self._deal and self._deal.pending)
                or self._signals & {"stop_calling", "distress", "grief", "human_request", "already_paid", "abuse"}
                or ("legal" in self._signals and not _ENOUGH.search(text))):
            return False
        h = hear(text, ex.today(), ex.max_promise_date(), None)
        if (h.date and h.amount) or (h.amount and not h.tiny):
            return False                              # a real offer
        if _VAGUE.search(text) and not (h.date or h.late_date or h.rest_date) and not _INFO_QUESTION.search(text):
            self._vague += 1
        if not (_ENOUGH.search(text) and self._user_turns - self._verified_turn >= 1) and self._vague < 2:
            return False
        when = ex.today() + timedelta(days=5)
        start, _end = self.config.calling.window()
        self._append_user(text)
        await self._auto_tool("schedule_callback", {"callback_time": f"{when.isoformat()} {max(start.hour, 11):02d}:00",
                                                    "reason": "Says they will pay but cannot name a date; asked not to be pressed."})
        await self._force_end("callback_scheduled", adapt_gender(self._line("enough", date=when), self.config.company.agent_gender),
                              "Will try to pay, no date; asked not to be pressed. One reminder agreed. Not a promise.")
        return True

    async def _trouble_step(self, text: str) -> bool:
        """Grief and hardship, in code: sympathy first and alone, one human question, then a way out. The model went straight
        back to "आप कितने रुपये, और किस तारीख तक दे पाएँगे?" after hearing that the customer's wife had died."""
        ex = self.executor
        if not ex.verified or ex.ended or self._finished or ex.promise or self._stage != "model" \
                or self._signals & {"stop_calling", "distress", "human_request", "legal", "already_paid"}:
            return False
        h = hear(text, ex.today(), ex.max_promise_date(), None)
        offers = bool(h.date or h.amount or h.late_date or h.rest_month or h.full)
        if "grief" in self._signals and not self._grief:
            self._grief, self._deal = 1, None
            return await self._kindly(text, "grief1")
        if self._grief == 1 and not (offers and phonetic.will_pay(text)):
            self._grief = 2
            return await self._hand_over_kindly(text, "grief2", "A death in the customer's family; told to call later.")
        if self._grief:
            return False
        if "hardship" in self._signals and not self._hard:
            self._hard, self._deal = 1, None            # what was being haggled over is off the table while they talk
            return await self._kindly(text, "hard1")
        if self._hard and not offers and not (self._deal and (self._deal.pending or self._deal.phase)) and not _WHAT_IF.search(text) and not _INFO_QUESTION.search(text) \
                and not phonetic.will_pay(text) and not _CLOTHES.search(text):
            self._hard += 1
            if self._hard == 2:
                return await self._kindly(text, "hard2")
            return await self._hand_over_kindly(text, "hard3", "Hardship: no payment is possible now.")
        deal = self._deal
        if self._hard and deal and h.amount and h.amount < deal.minimum and deal.asked.get("minimum", 0) >= 1:
            # They named the same too small amount again. Not a promise, and not a reason to repeat the minimum.
            return await self._hand_over_kindly(text, "hard3", f"Hardship: the customer offered {h.amount}, below the minimum.")
        return False

    async def _kindly(self, text: str, key: str) -> bool:
        self._append_user(text)
        await self._say_scripted(adapt_gender(self._line(key), self.config.company.agent_gender), exact=True)
        return True

    async def _hand_over_kindly(self, text: str, key: str, why: str) -> bool:
        self._append_user(text)
        await self._auto_tool("request_human_agent", {"reason": why})
        await self._force_end("escalated", adapt_gender(self._line(key), self.config.company.agent_gender), why)
        return True

    async def _question_step(self, text: str) -> bool:
        """Questions the model made answers up for: what happens if I don't pay, what am I wearing."""
        ex = self.executor
        if not ex.verified or ex.ended or self._finished or self._stage != "model":
            return False
        if _WHAT_IF.search(text) and not self._said_whatif and not self._signals & {"stop_calling", "distress"}:
            self._said_whatif = True
            until = ex.max_promise_date()
            interest = ex.interest_until(until)
            extra = self._line("whatif_interest", date=until, interest=interest) if interest else ""
            self._append_user(text)
            await self._say_scripted(adapt_gender(self._line("whatif", extra=extra), self.config.company.agent_gender), exact=True)
            return True
        if _CLOTHES.search(text):
            self._append_user(text)
            await self._say_scripted(adapt_gender(self._what_i_see(), self.config.company.agent_gender), exact=True)
            return True
        return False

    def _what_i_see(self) -> str:
        if not self._camera:
            return self._line("see_off")
        if self._cues.get("present") is False or not self._cues.get("clear", True):
            return self._line("see_unclear")
        colour = (self._cues.get("look") or {}).get("colour")
        if not colour:
            return self._line("see_plain")
        return self._line("see_colour", colour=_COLOUR_HI.get(colour, colour) if self._lang_key() == "hi" else colour)

    async def _no_ladder(self, text: str) -> bool:
        """A bare no, again and again. The model answered every one of them with the same two sentences; here each step is a
        different question, and the last one is a handover to the expert."""
        ex = self.executor
        heard = phonetic.words(text)
        plain_no = phonetic.is_no(text) and len(heard) <= 5 and not phonetic.is_question(text)
        if (not plain_no or not ex.verified or ex.promise or ex.ended or self._finished or self._stage != "model"
                or self._signals - {"refusal", "not_listening", "confused", "cash_shortage"} or (self._deal and self._deal.pending)
                or self._hardship_known()):
            # Once they told their trouble ("जॉब चला गया, शादी टूट गई"), fixed lines like "कोई परेशानी चल रही है क्या?"
            # sound like nobody listened: the model answers, with what they said in its call facts.
            return False
        return await self._next_rung(text)

    async def _next_rung(self, text: str) -> bool:
        ex, deal = self.executor, self._deal_for()
        self._rung += 1
        if self._rung > 4:
            self._append_user(text)
            result = await self._auto_tool("escalate_to_strategy_expert", {"reason": "The customer said no to every option."})
            if not result.get("success"):
                return False
            await self._force_end("escalated_strategy", goodbye_escalate(self._lang_key(), self.config.persuasion.escalation_team),
                                  "The customer said no to every option, so the case was handed to the expert.")
            return True
        if self._rung == 3:
            deal.phase, deal.partial = "minimum", True
        return await self._deal_say(text, self._line(f"no{self._rung}", latest=deal.latest, minimum=deal.minimum))

    async def _uturn(self, text: str, deal: Deal) -> bool:
        """They said they would pay and now say they will not. The first time the agent says so, plainly, like a person; a
        saved promise is taken out of the books. Trouble (no money, illness) is not a U-turn and is met with kindness."""
        ex = self.executor
        committed = bool(ex.promise or deal.pending or deal.date or deal.amount)
        backs_out = "refusal" in self._signals or bool(_TAKES_BACK.search(text))
        soft = self._signals & {"hardship", "distress", "already_paid", "stop_calling", "human_request", "legal", "abuse"}
        cannot = re.search(r"पा(?:ऊँ|ऊं|उं)ग|पाएँग|सैलरी नह|\bcan(?:'t|not)\b", text, re.IGNORECASE)
        newer = hear(text, ex.today(), deal.latest, deal.date)
        if not committed or not backs_out or soft or cannot or newer.date or newer.amount:
            return False                          # "not today, on the 9th" is a new offer, not a refusal
        if ex.promise:
            ex.withdraw_promise()
            self._promise_turn = None
            await self._send_json({"type": "tool", "name": "promise_withdrawn", "args": {}, "result": {"success": True}})
        deal.pending, deal.phase = None, ""
        deal.date = deal.amount = None
        deal.partial = False
        self._uturns += 1
        if self._uturns > 1:
            return False                          # said once; from here on the refusal rules decide
        return await self._deal_say(text, self._line("uturn"))

    async def _ask_next(self, text: str, deal: Deal, h: Any) -> bool:
        step = deal.next_step(late=bool(h.late_date or ((h.rest_date or h.rest_month) and not deal.date)))
        deal.pending, deal.phase = None, step
        if step == "confirm":
            return await self._deal_say(text, self._read_back(deal))
        if not deal.may_ask(step):
            deal.phase = ""
            return False if self._hardship_known() else await self._next_rung(text)   # never round and round
        if h.tiny and (step == "minimum" or deal.amount is None):
            deal.amount, deal.partial, deal.phase = None, True, "minimum"
            line = self._line("too_little", overdue=deal.overdue, minimum=deal.minimum)
        elif step == "minimum":
            line = self._line("minimum", minimum=deal.minimum)
        elif step == "amount":
            line = self._line("amount", date=deal.date)
        elif step == "late":
            if deal.asked.get("late", 0) > 1:
                amount = deal.amount if deal.amount and deal.amount >= deal.minimum else deal.minimum
                deal.amount, deal.partial = amount, amount < deal.overdue
                line = self._line("late2", latest=deal.latest, amount=amount)
            else:
                line = self._line("late", latest=deal.latest)
        else:
            if deal.amount is None:
                return False
            line = self._line("date", amount=deal.amount)
        if await self._deal_say(text, line):
            return True
        # The same question again: the next, different step. (Not to somebody in trouble: the model answers them.)
        return False if self._hardship_known() else await self._next_rung(text)

    async def _save_deal(self, text: str, deal: Deal, farewell: bool) -> bool:
        """They said yes to exactly what was read back. Save it, then settle the rest or finish the call."""
        amount, when = deal.pending or (0, None)
        deal.pending = None
        result = await self._auto_tool("record_promise_to_pay", {"amount": amount, "promise_date": when.isoformat(),
                                                                 "method": "other", "customer_confirmed": True})
        if self.rec:
            self.rec.event("tool", name="record_promise_to_pay", args={"amount": amount, "date": when.isoformat()},
                           success=result.get("success"), message=str(result.get("message", ""))[:200], auto=True)
        if not result.get("success"):
            logger.warning("A confirmed offer could not be saved: %s", result.get("message"))
            return await self._deal_say(text, self._line("again"))
        self._promise_turn = self._user_turns
        await self._auto_tool("send_payment_link", {"channel": "sms"})
        rest = deal.rest_amount(amount)
        if rest and not (deal.rest_date or deal.rest_month) and not farewell:
            deal.phase = "rest"
            return await self._deal_say(text, self._line("rest", amount=amount, date=when, rest=rest))
        self._append_user(text)
        await self._close_with_promise("The customer agreed to the promise that was read back.")
        return True

    async def _after_promise(self, text: str, deal: Deal, h: Any, farewell: bool) -> bool:
        """The promise is saved. Take down the rest if they give it, and finish: nothing is left to argue about."""
        if h.rest_date or h.rest_month or h.date or h.late_date:
            paying = date.fromisoformat(self.executor.promise["date"])
            when = h.rest_date or h.late_date or (h.date if h.date and h.date != paying else None)
            if when or h.rest_month:
                deal.rest_date, deal.rest_month = when, None if when else h.rest_month
        known = deal.rest_date or deal.rest_month
        question = phonetic.is_question(text)
        if deal.phase == "rest" and not known and not farewell and not question:
            if self._signals & {"confused", "not_listening", "are_you_there"} and deal.may_ask("rest", 1):
                p = self.executor.promise
                return await self._deal_say(text, self._line("rest", amount=int(p["amount"]),
                                                             date=date.fromisoformat(p["date"]),
                                                             rest=deal.rest_amount(p["amount"])))
        elif question and not farewell and deal.may_ask("question", 2):
            return False                        # a real question: the model answers it, then they can finish
        self._append_user(text)
        await self._close_with_promise("The customer agreed to a promise and the call was finished.")
        return True

    async def _close_with_promise(self, summary: str) -> None:
        """Save the rest, say everything back once, say goodbye, hang up."""
        ex, deal = self.executor, self._deal_for()
        amount, when = int(ex.promise["amount"]), date.fromisoformat(ex.promise["date"])
        rest = deal.rest_amount(amount)
        if rest:
            ex.record_remaining(deal.rest_date, deal.rest_month)
            if self.rec:
                self.rec.event("remaining_saved", remaining=ex.remaining)
        said = rest_when(deal.rest_date, deal.rest_month, self._lang_key())
        if rest and said:
            # Only a month: the first of it, and it is said to be about that much.
            later = deal.rest_date or deal.rest_month
            interest = ex.interest_on_rest(amount, when, later) if later else 0
            about = "" if deal.rest_date else {"en": "about ", "bn": "প্রায় "}.get(self._lang_key(), "लगभग ")
            line = (self._line("close_rest_interest", amount=amount, date=when, rest=rest, when=said, interest=interest,
                               total=rest + interest, about=about) if interest > 0
                    else self._line("close_rest", amount=amount, date=when, rest=rest, when=said))
        elif rest:
            line = self._line("close_rest_open", amount=amount, date=when, rest=rest)
        else:
            line = self._line("close", amount=amount, date=when)
        if self.rec:
            self.rec.event("auto_hang_up", reason="promise saved and repeated", outcome="promise_to_pay")
        await self._force_end("promise_to_pay", line, summary)

    def _negotiating(self) -> bool:
        """The customer offered a date or an amount in the last few turns: they are working with us, so this is
        not the moment to hand the case over."""
        return self._offer_turn is not None and self._user_turns - self._offer_turn <= 3

    async def _screen_signals(self, text: str) -> str:
        ex, cfg = self.executor, self.config.persuasion
        signals = detect_signals(text)
        # "Goodbye" goes by sound and context: "बेबे" / "ताटा" are goodbyes, a stray "बाय" in a sentence is "भाई".
        if phonetic.is_confused(text):
            signals = signals | {"confused"}
        if phonetic.asks_company(text):
            signals = signals | {"who_are_you"}
        signals = (signals | {"goodbye"}) if phonetic.is_farewell(text) else (signals - {"goodbye"})
        if "refusal" in signals and _HYPOTHETICAL.search(text) and _INFO_QUESTION.search(text):
            signals = signals - {"refusal"}      # "अगर मैं नहीं दूंगा तो क्या होगा?" is a question, not a refusal
        self._signals = signals
        if not signals:
            if (ex.verified and not ex.promise and not ex.escalated_strategy and self._long_note_turn is None
                    and self.elapsed() > cfg.escalate_after_seconds and not self._negotiating()):
                self._long_note_turn = self._user_turns
                return long_call_note(cfg.escalation_team)
            return ""
        ex._log("guardrail_signal", signals=sorted(signals), heard=text[:200])
        if "stop_calling" in signals and not ex.dnc_requested:
            await self._auto_tool("mark_do_not_call", {"reason": "The customer asked to stop calling."})
        if "distress" in signals:
            await self._auto_tool("request_human_agent", {"reason": "The customer may be in distress."})
        if "abuse" in signals:
            ex.abuse_count += 1
        notes = [note_for(signals - {"refusal", "abuse", "evasive", "who_are_you"})]
        if "who_are_you" in signals:
            company = self.config.company
            notes.append(f"The customer asks who is calling. Answer it directly first: you are {company.agent_name}, "
                         f"the virtual assistant of {company.name}, calling about their loan. Then carry on.")
        if "evasive" in signals and ex.verified and not ex.promise and not (signals & {"cash_shortage", "refusal"}):
            self._evasive_count += 1
            notes.append(adapt_gender(evasive_note(self._evasive_count, self._lang_key()),
                                      self.config.company.agent_gender))
        if "abuse" in signals and ex.abuse_count < _MAX_ABUSE:
            notes.append(adapt_gender(abuse_note(ex.abuse_count, self._lang_key()), self.config.company.agent_gender))
        if "refusal" in signals and ex.verified and "stop_calling" not in signals:
            ex.refusal_count += 1
            notes.append(refusal_note(ex.refusal_count, cfg.max_refusals, cfg.escalation_team))
        return " ".join(n for n in notes if n)

    async def _hard_stop(self) -> bool:
        """Endings that must happen no matter what the model would have said."""
        ex, cfg = self.executor, self.config.persuasion
        if ex.ended or self._finished:
            return False
        key = self._lang_key()
        if "human_request" in self._signals and not ex.dnc_requested:
            # "Let me talk to your manager": hand over at once, the way a person would.
            await self._auto_tool("request_human_agent", {"reason": "The customer asked for a manager or a human."})
            await self._force_end("escalated", GOODBYE_HUMAN[key], "The customer asked for a manager.")
            return True
        if "goodbye" in self._signals and not ex.dnc_requested:
            # They are ending the call. Say a short goodbye and let them go; never keep talking at them.
            if ex.promise:
                await self._close_with_promise("The customer ended the call after promising.")
            else:
                await self._force_end("no_resolution", GOODBYE_CUSTOMER[key], "The customer ended the call.")
            return True
        if ex.dnc_requested:
            await self._force_end("do_not_call", GOODBYE_DNC[key], "The customer asked to stop calls.")
            return True
        if ex.abuse_count >= _MAX_ABUSE:
            await self._force_end("refused", GOODBYE_ABUSE[key], "Ended politely after repeated abuse.")
            return True
        if ex.verified and not ex.promise and ex.refusal_count >= cfg.max_refusals:
            result = await self._auto_tool(
                "escalate_to_strategy_expert",
                {"reason": f"Customer refused {ex.refusal_count} times despite several gentle attempts."},
            )
            if result.get("success"):
                await self._force_end("escalated_strategy", goodbye_escalate(key, cfg.escalation_team),
                                      "Customer kept refusing, so the case was handed to the expert.")
                return True
        if self._user_turns >= _MAX_USER_TURNS:
            await self._force_end("no_resolution", GOODBYE_LIMIT[key], "Conversation length limit reached.")
            return True
        return False

    async def _keep_it_moving(self) -> None:
        """The model answered without asking for anything ("जी, राहुल शर्मा जी।"), so the customer has nothing to reply to
        and the call goes in circles. Ask for the amount and date."""
        ex, deal = self.executor, self._deal
        last = self.messages[-1] if self.messages else {}
        reply = (last.get("content") or "") if last.get("role") == "assistant" else ""
        if (not ex.verified or ex.promise or ex.callback or ex.escalated_strategy or self._signals & _DEAL_WAITS
                or (deal and deal.pending) or self._grief or self._hard or self._bot_turn - self._moved_on < 3 or self._moved_times >= 2
                or not reply.strip() or "?" in reply or _SAYS_GOODBYE.search(reply)
                or any(a["kind"] in ("dispute", "escalated", "do_not_call") for a in ex.actions)):
            return
        self._moved_times += 1
        self._moved_on = self._bot_turn               # not after every single answer: it sounded like a machine
        line = adapt_gender(self._line("when"), self.config.company.agent_gender)
        self._turn_phase = "speaking"
        await self._speak(line)
        last["content"] = f"{reply} {line}"
        self._turn_phase = "idle"

    async def _enforce_after_turn(self) -> None:
        """Backstops after the model has replied."""
        ex, cfg = self.executor, self.config.persuasion
        if ex.ended or self._finished:
            return
        if ex.promise and self._promise_turn is None:
            self._promise_turn = self._user_turns
        await self._keep_it_moving()
        last_agent = next((m.get("content") or "" for m in reversed(self.messages) if m["role"] == "assistant"), "")
        if self._bot_turn > 1 and _SAYS_GOODBYE.search(last_agent):
            # The agent already said goodbye but did not hang up: a real person puts the phone down now.
            outcome = "promise_to_pay" if ex.promise else ("callback_scheduled" if ex.callback else "no_resolution")
            result = ex.dispatch("end_call", {"outcome": outcome, "summary": "The agent said goodbye."})
            await self._send_json({"type": "tool", "name": "end_call", "args": {"outcome": outcome},
                                   "result": result, "auto": True})
            if self.rec:
                self.rec.event("auto_hang_up", reason="agent said goodbye", outcome=outcome)
            await self._drain_and_end()
            return
        if ex.escalated_strategy:   # the model handed over but forgot to close the call
            result = ex.dispatch("end_call", {"outcome": "escalated_strategy", "summary": "Handed to the expert."})
            await self._send_json({"type": "tool", "name": "end_call", "args": {"outcome": "escalated_strategy"},
                                   "result": result, "auto": True})
            await self._drain_and_end()
            return
        if (self._long_note_turn is not None and self._user_turns > self._long_note_turn and not ex.promise
                and not self._negotiating()):
            await self._auto_tool("escalate_to_strategy_expert",
                                  {"reason": "Long conversation with no commitment after a last offer."})
            await self._force_end("escalated_strategy", goodbye_escalate(self._lang_key(), cfg.escalation_team),
                                  "No commitment after a long, friendly conversation. Handed to the expert.")

    async def _force_end(self, outcome: str, line: str, summary: str) -> None:
        """Speak a closing line (in the model's words, checked like every phrased line) and end the call."""
        line = adapt_gender(await self._phrase(adapt_gender(line, self.config.company.agent_gender)),
                            self.config.company.agent_gender)
        self._turn_phase = "speaking"
        self._bot_turn += 1
        await self._speak(line)
        self.messages.append({"role": "assistant", "content": line})
        result = self.executor.dispatch("end_call", {"outcome": outcome, "summary": summary})
        await self._send_json({"type": "tool", "name": "end_call", "args": {"outcome": outcome, "summary": summary},
                               "result": result, "auto": True})
        self._turn_phase = "idle"
        await self._drain_and_end()

    async def _say(self, sentence: str) -> str:
        """Speak one sentence after the output guardrail has screened it. Returns what was actually said."""
        sentence = _clean_reply(sentence)
        if not sentence:
            return ""
        # The model sometimes copies a date from its notes as it is written there: "2026-12-01" was read out digit by digit.
        sentence = _ISO_DATE.sub(lambda m: spoken_date(date.fromisoformat(m.group(1)), self._lang_key()), sentence)
        key = _norm(sentence)
        if self._just_said(sentence):
            self._skipped_repeat = self._skipped_repeat or sentence
            if self.rec:
                self.rec.event("loop_stopped", sentence=sentence)
            return ""
        if (len(key) >= _REPEAT_MIN_CHARS and self._said_before.get(key, self._bot_turn) != self._bot_turn
                and not sentence.rstrip().endswith("?")):   # a question may be asked again; only statements may not
            # Said word for word in an earlier turn. A real person doesn't repeat themselves like a recording.
            self._skipped_repeat = self._skipped_repeat or sentence
            if self.rec:
                self.rec.event("repeat_skipped", sentence=sentence)
            return ""
        false = self._false_claim(sentence)
        if false:
            self._blocked_claim = True
            if self.rec:
                self.rec.event("false_claim_blocked", reason=false, blocked=sentence)
            return ""
        company = self.config.company
        res = check_bot_text(sentence, self.executor.verified, borrower_language(self.config, self.borrower),
                             company.agent_name, company.name, self.executor.identity_locked,
                             self.config.calling.require_security_check)
        if res.ok:
            await self._speak(sentence)
            return sentence
        self.executor._log("guardrail_blocked", reason=res.reason, blocked=sentence[:200])
        if self.rec:
            self.rec.event("guardrail_blocked", reason=res.reason, blocked=sentence)
        await self._send_json({"type": "guardrail", "reason": res.reason})
        safe = adapt_gender(res.text, company.agent_gender)
        if not safe or safe == self._last_safe_line:
            return ""
        self._last_safe_line = safe
        await self._speak(safe)
        return safe

    def _just_said(self, sentence: str) -> bool:
        """Nearly the same sentence in one of the last five turns: "क्या कल तक हो पाएगा?" / "क्या आप कल तक हो पाएगा?"."""
        key = _norm(sentence)
        return any(0 < self._bot_turn - turn <= 5 and difflib.SequenceMatcher(None, key, said).ratio() >= 0.8
                   for turn, said in self._recent)

    async def _respond(self) -> None:
        self._turn_phase = "llm"
        self._bot_turn += 1
        self._spoken_this_turn = []
        spoke_anything = False
        await self._send_json({"type": "status", "state": "thinking"})
        began, first_word = time.monotonic(), None
        try:
            for round_no in range(_MAX_TOOL_ROUNDS):
                forced_speech = self.executor.ended and not spoke_anything
                tools = None if forced_speech else TOOL_DEFINITIONS
                tool_calls, buffer = [], ""
                said: list[str] = []     # what the customer actually heard, after guardrails
                if self._lang_key() == "bn" and not spoke_anything and hasattr(self.llm, "reply_prefix"):
                    # Start the reply in Bengali script so the model carries on in Bengali (the call so far, and the
                    # customer's words as recognised, are in Hindi letters, and it kept answering in Hindi).
                    self.llm.reply_prefix = _BENGALI_OPENERS[self._bot_turn % len(_BENGALI_OPENERS)]
                async for kind, value in self.llm.stream_chat(self.messages, tools):
                    if kind == "text":
                        buffer += value
                        sentences, buffer = pop_sentences(buffer)
                        for sentence in sentences:
                            self._turn_phase = "speaking"
                            spoken = await self._say(sentence)
                            if spoken:
                                said.append(spoken)
                                spoke_anything = True
                                if first_word is None:
                                    first_word = round(time.monotonic() - began, 2)
                    elif kind == "tool_calls":
                        tool_calls = value
                if self.rec:
                    self.rec.event("model_round", round=round_no, said=said, tools=[c.get("function", {}).get("name")
                                   for c in tool_calls], raw=getattr(self.llm, "last_raw", None),
                                   finish=getattr(self.llm, "last_finish", None))
                for sentence in pop_sentences(buffer, final=True)[0]:
                    self._turn_phase = "speaking"
                    spoken = await self._say(sentence)
                    if spoken:
                        said.append(spoken)
                        spoke_anything = True

                assistant: dict[str, Any] = {"role": "assistant", "content": " ".join(said)}
                if tool_calls:
                    assistant["tool_calls"] = tool_calls
                if said or tool_calls:
                    self.messages.append(assistant)
                    self._spoken_this_turn = []   # committed as a full message

                if not tool_calls:
                    break
                await self._run_tools(tool_calls)
                if self.executor.ended and spoke_anything:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Turn failed")
            await self._send_json({"type": "error", "message": f"The language model failed: {exc}"})
            self._turn_phase = "idle"
            return

        if self.rec:
            self.rec.event("reply", first_word_s=first_word, total_s=round(time.monotonic() - began, 2),
                           spoke=spoke_anything)
        if (not spoke_anything and not self.executor.ended and self._skipped_repeat and self.executor.verified
                and not self.executor.promise and not (self._deal and self._deal.pending)):
            # Everything was a repeat: the model is going in circles, so the next step of the ladder is asked instead.
            self._skipped_repeat = ""
            spoke_anything = await self._next_rung("")
            if self.executor.ended:
                return
        if not spoke_anything and not self.executor.ended and self._skipped_repeat:
            # Everything was a repeat: saying it again beats silence or "please say that again".
            self._turn_phase = "speaking"
            line, self._skipped_repeat = self._skipped_repeat, ""
            await self._speak(line)
            self.messages.append({"role": "assistant", "content": line})
            spoke_anything = True
        self._skipped_repeat = ""
        if not spoke_anything and self._blocked_claim and self.executor.verified and not self.executor.ended:
            # All it said was a false claim ("I've noted it") or made-up money. If the customer's offer is complete and
            # allowed, read it back (in one call the customer said "₹2,000 on 14 December" clearly and heard "sorry, I
            # didn't understand, how much and when?"). Otherwise ask for what is really missing.
            deal = self._deal
            if deal and deal.amount and deal.date and deal.minimum <= deal.amount <= deal.overdue and not deal.pending:
                line = self._read_back(deal)
            else:
                line = self._line("again")
                if self._just_said(re.split(r"(?<=[।.!?])\s+", line)[-1]):
                    line = self._line("when")
            await self._say_scripted(line)
            spoke_anything = True
        self._blocked_claim = False
        if not spoke_anything and not self.executor.ended:
            await self._say_fallback()
        self._turn_phase = "idle"
        await self._send_json({"type": "status", "state": "listening"})
        if self.executor.ended:
            await self._drain_and_end()

    async def _say_fallback(self) -> None:
        """The model produced nothing the customer could hear (empty, cut off, or all filtered out). Never leave the
        customer in silence: say a short line and keep the turn open."""
        line = adapt_gender(guided.SAY_AGAIN[self._lang_key()], self.config.company.agent_gender)
        logger.warning("The model said nothing this turn; speaking a fallback line")
        if self.rec:
            self.rec.event("silent_turn_fallback")
        self._turn_phase = "speaking"
        await self._speak(line)
        self.messages.append({"role": "assistant", "content": line})

    def _check_promise(self, args: dict[str, Any]) -> Optional[dict[str, Any]]:
        """A promise is recorded only after a clear yes, and only with what the customer actually offered. In one call
        the model saved its own minimum (₹4,475) when the customer had said ₹5,000, right after the customer asked
        "are you stupid? are you even listening?". Returns a refusal for the model, or None if it may go ahead."""
        # The read-back and the saving are done by the code (_deal_step), never by the model.
        return {"success": False, "message": "NOT saved. You cannot save a promise: the system reads the amount and date "
                "back to the customer and saves it when they say yes. Ask them how much they can pay and on which date. "
                "Do not say you have noted or saved anything."}

    def _false_claim(self, sentence: str) -> str:
        """Why this sentence of the model must not be spoken ("" = it may)."""
        ex = self.executor
        if not ex.verified:
            return ""
        if not ex.promise and _CLAIMS_SAVED.search(sentence):
            return "claims something was saved"
        if _CLAIMS_ESCALATED.search(sentence) and not any(a["kind"] in ("escalated", "escalated_strategy") for a in ex.actions):
            return "claims the case was passed on"
        if _LOOKS_CLAIM.search(sentence):
            return "describes how the customer looks"      # only _what_i_see may, from the camera
        if _CLAIMS_SENT.search(sentence) and not any(a["kind"] == "payment_link_sent" for a in ex.actions):
            return "claims a link was sent"
        b, deal = ex.borrower, self._deal_for()
        known = {ex.overdue_amount(), ex.min_partial_amount(), int(b["emi_amount"]), int(b["late_fee"]),
                 int(b["total_outstanding"]), deal.amount, deal.rest_amount(), *self._fact_amounts}
        made_up = [a for a in find_amounts(sentence) if a >= 100 and a not in known]
        return f"made-up amount {made_up[0]}" if made_up else ""

    async def _run_tools(self, tool_calls: list[dict[str, Any]]) -> None:
        for call in tool_calls:
            fn = call.get("function", {})
            name = fn.get("name", "")
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            result = self._check_promise(args) if name == "record_promise_to_pay" else None
            if name == "record_consent" and args.get("consented") and not self._identity_ok:
                result = {"success": False, "message": "Not recorded: they have not confirmed their name yet. Ask if "
                                                       "you are speaking with the customer. Say nothing about a loan."}
            if result is None:
                result = self.executor.dispatch(name, args)
            logger.info("tool %s(%s) -> %s", name, args, result.get("success"))
            self.messages.append({"role": "tool", "tool_name": name, "content": json.dumps(result, ensure_ascii=False)})
            await self._send_json({"type": "tool", "name": name, "args": args, "result": result})
            if self.rec:
                self.rec.event("tool", name=name, args=args, success=result.get("success"),
                               message=str(result.get("message", ""))[:200])

    async def _speak(self, sentence: str) -> None:
        sentence = sentence.strip()
        if not sentence:
            return
        loop = asyncio.get_running_loop()
        pcm = await loop.run_in_executor(None, self.tts.synthesize, sentence)
        self._spoken_this_turn.append(sentence)
        self._said_before.setdefault(_norm(sentence), self._bot_turn)
        self._recent = (self._recent + [(self._bot_turn, _norm(sentence))])[-30:]
        self._add_transcript("bot", sentence)
        if self.rec:
            self.rec.line("AGENT", sentence)
        await self._send_json({"type": "transcript", "role": "bot", "text": sentence, "turn": self._bot_turn})
        if pcm:
            before, length = self._playback_end, len(pcm) / 2 / SPEAKER_RATE
            self._playback_end = max(time.monotonic(), before) + length
            await self._send_audio(pcm)           # on a video call this waits a moment for the face
            self._playback_end = max(time.monotonic(), before) + length
            now = time.monotonic()
            self._played = [(end, s) for end, s in self._played if end > now] + [(self._playback_end, sentence)]
            await self._send_json({"type": "status", "state": "speaking"})
        self._last_activity = time.monotonic()

    async def _drain_and_end(self) -> None:
        """Let the goodbye finish playing before the call is closed."""
        while self.bot_is_speaking():
            await asyncio.sleep(0.1)
        await asyncio.sleep(0.4)
        await self.finish()

    # -- the customer's camera: opt-in, English video calls only ------------------------------------------
    # The agent reacts to what anyone on a video call would notice. It never uses the picture to judge honesty or means,
    # to press harder, or as an answer: a nod is not a yes, promises need spoken words. Nothing seen is logged or saved.

    def on_camera(self, on: bool) -> None:
        self._camera, self._cues = bool(on), {}
        if self.rec:
            self.rec.event("customer_camera", on=self._camera)
        if on and not self._camera_said and not self._finished and not self.sees_from_start:
            self._camera_said = True
            lines = _CAMERA_ON_RECORDED if self.config.calling.record_customer_camera else _CAMERA_ON
            asyncio.ensure_future(self._say_when_idle(lines.get(self._lang_key(), lines["en"])))

    def on_video_cues(self, cues: dict[str, Any]) -> None:
        if self._camera:
            self._cues = dict(cues)

    async def _say_when_idle(self, line: str) -> None:
        for _ in range(100):
            if self._finished or self.executor.ended or not self._camera:
                return
            if self._turn_phase == "idle" and not self.bot_is_speaking() and not self.endpointer.in_speech:
                self._turn_task = asyncio.current_task()
                await self._say_scripted(line)
                self._last_activity = time.monotonic()
                return
            await asyncio.sleep(0.2)

    def _camera_note(self) -> str:
        """What the model may know about the picture, as advice on manner. Never the raw observation to repeat."""
        if not self._camera:
            return ""
        if self._cues.get("present") is False:
            return ("They are on video but out of view right now. Carry on normally; if it fits, ask briefly whether "
                    "this is still a good time.")
        scene = self._cues.get("scene")
        if scene in ("outdoors", "vehicle") and self._free_now:
            return ("They are outside but said they are free to talk now. Carry on normally; do not bring up where they "
                    "are or offer a call-back again.")
        if scene in ("outdoors", "vehicle") and not self.executor.promise:
            return ("On video they seem to be outside, not at home" + (" (on the road)" if scene == "vehicle" else "")
                    + ". Be understanding, like a real person: if it fits, say it seems they are not at home right now, ask "
                    "when they will be free, and offer to call back then (schedule_callback). Do not press for payment "
                    "while they are on the move. Do not describe their surroundings in detail.")
        mood = self._cues.get("mood")
        if mood == "upset":
            return ("On video they seem upset. Slow down, be gentle, and ask once, kindly, if everything is all right "
                    "before anything about money. Do not press for payment in this reply, and do not describe their face.")
        if mood == "tense":
            return ("On video they seem tense. Acknowledge that this may be frustrating, keep it short and calm. Do not "
                    "describe their face.")
        if mood == "happy":
            return "On video they seem relaxed. Be warm and friendly. Do not describe their face."
        if self._cues.get("looking") is False:
            return ("On video they seem busy with something else. Keep this reply very short, and you may ask if they "
                    "would rather talk later.")
        return ""

    def _scene_remark(self) -> str:
        """Said once, with the first words about why the agent is calling, like a person who can see you would."""
        key = self._lang_key()
        remark = _SCENE_REMARK.get(key, {}).get(self._cues.get("scene", "")) if self._camera and not self._scene_said else None
        if not remark:
            return ""
        self._scene_said = True
        sunday = self.config.calling.now().weekday() == 6
        return remark + (_DAY_OFF[key] if sunday and self._cues.get("scene") == "home" else "")

    async def _others_first(self, text: str) -> bool:
        """Somebody else is in the picture: ask whether it is private before the loan is mentioned."""
        ex = self.executor
        driving = self._cues.get("scene") == "vehicle"
        if (not self._camera or self._others_asked or not (self._cues.get("others") or driving)
                or not self._identity_ok or ex.consent is not None or ex.ended or not guided.is_affirmative(text)):
            return False
        self._others_asked = True
        self._append_user(text)
        await self._say_scripted((_IN_VEHICLE if driving else _OTHERS_THERE)[self._lang_key()])
        return True

    # -- silence handling ---------------------------------------------------------------

    async def _idle_watch(self) -> None:
        """If the borrower goes quiet, check they are there, then give up politely."""
        try:
            while not self._finished:
                await asyncio.sleep(1.0)
                busy = self._turn_phase != "idle" or self.bot_is_speaking() or self.endpointer.in_speech
                # From the end of what was said, not from when it was handed to the speakers: after a 14 s line the agent
                # asked "are you there?" one second later.
                quiet = time.monotonic() - max(self._last_activity, self._playback_end)
                ex = self.executor
                if not busy and ex.promise and not ex.ended and quiet >= _WRAP_UP_SILENCE_S:
                    # Promise saved and the line has gone quiet: say goodbye and hang up, like a person would.
                    await self._close_with_promise("Promise saved; the line went quiet.")
                    return
                if busy or quiet < _IDLE_PROMPT_AFTER_S:
                    continue
                watching = (self._camera and self._cues.get("present") is True and self._lang_key() != "bn" and ex.verified
                            and not ex.promise)
                if watching and self._idle_prompts >= 2:
                    result = await self._auto_tool("escalate_to_strategy_expert",
                                                   {"reason": "The customer was on video, stayed silent and gave no answer."})
                    if result.get("success"):
                        await self._force_end("escalated_strategy", goodbye_escalate(self._lang_key(), self.config.persuasion.escalation_team),
                                              "The customer stayed silent on video, so the case was handed to the expert.")
                        return
                if self._idle_prompts >= 2:      # nobody there: say goodbye and hang up, do not just go dead
                    if self.rec:
                        self.rec.event("auto_hang_up", reason="no answer", outcome="no_resolution")
                    await self._force_end("no_resolution", GOODBYE_CUSTOMER[self._lang_key()], "The line went quiet.")
                    return
                self._idle_prompts += 1
                self._checked_in = True
                if self.rec:
                    self.rec.event("idle_prompt", number=self._idle_prompts, phase=self._turn_phase)
                self._last_activity = time.monotonic()
                line = guided.STILL_THERE[self._lang_key()]
                if watching:
                    line = adapt_gender(_SILENT[self._lang_key()], self.config.company.agent_gender)
                if self._camera and self._cues.get("present") is False and self._lang_key() != "bn":
                    line = adapt_gender(_CANT_SEE_YOU[self._lang_key()], self.config.company.agent_gender)
                self._bot_turn += 1
                self._turn_phase = "speaking"
                await self._speak(line)
                self.messages.append({"role": "assistant", "content": line})
                self._turn_phase = "idle"
        except asyncio.CancelledError:
            pass
