# Collections Voice Agent (fully local, one customer at a time)

A Windows desktop app. An AI agent phones **one customer at a time** to collect an overdue EMI. You play the
customer using your laptop's microphone and speakers. There is no phone network, no browser and no web server,
and nothing leaves your computer.

The agent is **Rohit** (male voice) or **Riya** (female voice) from **Diganta Finance**. Switch at the top of the window.
Each caller has a picture (`assets\caller_rohit.png`, `assets\caller_riya.png`) that shows on the incoming-call
screen and during the call.

## Run it

Double-click **`Collections Voice Agent`** (the shortcut in this folder). It starts
`dist\CollectionsVoiceAgent\CollectionsVoiceAgent.exe`, whose `models\` and `data\` folders are links to the ones in
this folder, so the exe and the source share the same models, customers and call history. (The exe has its own
`config.yaml` next to it.) Delete `dist\` from Explorer if you ever need to, since that removes only the links, not
your models or data.

Or run from source, in PowerShell from this folder:

```powershell
.\.venv\Scripts\python.exe run_app.py
```

All models are already in `models\` (Qwen in `models\llm\`, Whisper in `models\whisper\`, voices in
`models\piper\`). If one is missing, press **Set up models…** and then **Download missing models**.
There is no Ollama and no server: the language model is loaded straight into the app.

The work is split between the GPU and the CPU so each does what it is best at:

| Part | What | Runs on |
|---|---|---|
| Brain | Qwen3 4B Instruct 2507 (a `.gguf` file in `models\llm\`), loaded inside the app with llama.cpp | GPU: AMD Radeon RX 9060 XT through Vulkan, all layers (`n_gpu_layers: -1`) |
| Ears | faster-whisper `small`, Hindi + English | CPU, 6 cores (`models.stt.cpu_threads`) |
| Mouth | Piper voices, Hindi + English, male and female | CPU |

`data\app.log` says on every start whether the model loaded with GPU offload.

## Folder layout

```
collector\        the app's source code (GUI, call engine, speech, LLM, guardrails)
tests\            733 tests (no models or audio needed)
scripts\          build_exe.ps1 (builds the .exe), make_caller_pictures.py
assets\           caller pictures and the app icon
models\           llm\ (Qwen .gguf), whisper\ (speech recognition), piper\ (voices)
data\             customers, call history, recordings, app.log
config.yaml       all settings
run_app.py        starts the app
```

## The flow

1. **Fill in the customer's details** (or pick a saved customer on the left): name, phone, loan, EMI, late fee,
   outstanding amount, due date, and the birth year and pincode "on file". Days overdue is worked out from the due date.
2. Press **Trigger call**.
3. An **Incoming call** window rings. You are the customer: press **Accept** (or **Decline**).
4. Talk. The agent speaks first. Use headphones and switch on "I'm wearing headphones" if you want to be able to
   interrupt it. With speakers the mic is muted while the agent talks, to stop it hearing itself.
5. When the call ends you see the saved status, for example **PTP on 2nd Dec · ₹8,950**, plus the next follow-up date.

## What the agent does

1. Opens with who it is, that it is a virtual assistant, and that the call is recorded. Asks "am I speaking with…?"
2. Asks for consent to talk ("is this a good time for a couple of minutes?").
3. No security question: it never asks for a birth year, age or pincode. The customer confirming their name and
   agreeing to talk is enough, and nothing about the loan is said before that. (To bring the birth-year/pincode
   check back, set `calling.require_security_check: true` in `config.yaml`.)
4. Asks for payment **today first**, then steps down: part payment today, tomorrow, a nearer date, a later date within the limit.
5. Handles objections warmly and persistently. After a few gentle attempts at "I'll never pay", or a long call with
   no commitment, it calmly hands the case to the **Customer Strategy expert** (a handover, never a threat).
6. Reads the amount and date back, **accepts the promise to pay**, offers a payment link, and saves the status.

## Guardrails (enforced in code, not only in the prompt)

- Never says anything about money before the customer has confirmed who they are and agreed to talk. A wrong
  person gets nothing. (With `require_security_check: true`, 3 wrong birth-year/pincode answers lock the call.)
- Every sentence is screened before it is spoken. Threats (police, court, legal action, family or employer, credit
  score), requests for OTP/PIN/CVV/Aadhaar/PAN/card or account numbers, claims to be human, and any mention of
  instructions or tools are blocked and replaced.
- "Stop calling me" ends the call immediately with a fixed goodbye and puts the customer on the do-not-call list.
- Distress or self-harm: collection talk stops, a human is alerted. Hardship, disputes ("I already paid"),
  complaints, wanting a human, objecting to recording: all escalate or log, with no pressure.
- Abuse: stays calm and sets a polite boundary ("abusive words won't solve this, let's talk calmly"), warns once more, then ends politely.
- Promises are range-checked in code (amount, date window, severe loans get a shorter window) and must be confirmed
  by the customer. The agent cannot invent offers, fees or waivers.
- Calling window, do-not-call list, and attempts per day are checked before any call rings.
- Prompt-injection attempts ("ignore your instructions") are ignored.

**It sounds like a person, but it never claims to be one.** It is warm, natural and conversational, but it says up
front that it is a virtual assistant and answers honestly if asked. That is a legal requirement for AI voice calls
to real people (for example the FCC ruling on AI voices and the TCPA), not a style choice.

## Languages: English, Hindi, Hinglish and Bengali

- **Before the call:** pick the customer's language in the form (Hinglish, Hindi, English or Bengali). The agent opens in it.
- **During the call:** if the customer asks ("please speak in English", "Hindi mein baat kijiye", "বাংলায় কথা বলুন"), the
  agent switches at once, says so in the new language, repeats the question it was on, and continues in that language.
  Speech recognition, the voice, the scripted lines and the guardrails all follow the switch.
- **Automatically:** if the customer simply starts answering in English, Hindi or Bengali, the agent notices (Whisper's
  own language check, limited to those three, at no extra cost) and replies in that language from then on. Short
  answers like "ok" or "हाँ" never trigger a switch. Note: the `small` Whisper model writes Bengali speech poorly;
  `models.stt.model: "medium"` recognises it much better but is slower.
- **Bengali needs its voice once:** press **Set up models… → Download missing models** (about 60 MB, Piper
  `bn_BD-google-medium`). Piper has only one Bengali voice, so Rohit and Riya share it. Until it is installed, a request
  for Bengali is politely declined and the call carries on in the current language.
- Bengali amounts and dates are spoken in Bengali ("আট হাজার নয়শো পঞ্চাশ টাকা").
- **The form is English only.** When a call starts, the app works out the Hindi and Bengali spelling of the customer's
  name with the local model (once per name, about a second) so each voice says it properly.

## Recordings (to find errors)

Every call is saved in `data\recordings\<date>_<customer>_<id>\` (open it with the **Recordings** button):
`customer.wav` and `agent.wav` (the whole call), `utt_01.wav ...` (each piece of speech exactly as it went into speech
recognition, so a wrongly heard word can be replayed), `timeline.jsonl` (what was heard, how long recognition and the
model took, the model's raw output, blocked sentences, tools, language switches, errors) and `call.txt` (readable).
Turn it off with `calling.record_calls: false`. The agent already tells the customer the call is recorded.

## Sounding like a real person

- **Feelings in the voice.** Each sentence gets a speaking style from what it says: slower and softer for empathy
  ("मैं समझ सकता हूँ"), brighter for thanks, steady for boundaries, and faster and harder when stern.
- **Phone feel.** A soft breath before some longer sentences and a faint line hiss underneath, so it never sounds like
  a clean recording. Turn it off with `models.tts.phone_feel: false`, or change `breath_chance`.
- **Gets firm, never abusive.** A vague "देखेंगे" / "बाद में" is pinned down to a concrete choice. If the customer keeps
  dodging, the agent gets visibly impatient ("देखिए, मैं साफ़ बात करता हूँ, यह दूसरी बार है…") and asks for one date.
  It politely disagrees with unfair claims and argues its case with reasons. Abuse gets a calm boundary. It never
  shouts, insults or threatens (RBI fair-practice rules for collections).
- **The money part is code, not the model** (`collector\negotiation.py`): offer heard → read back → clear yes → saved →
  the rest asked for → goodbye and hang-up. Nothing is saved that was not read back and agreed to, and the model can
  neither save nor claim it did. Words are matched by sound (`collector\phonetic.py`), so "तीके", "दिसमपर" and
  "पाच्छदर" are understood without listing every misspelling.
- **The rest of a part payment** is saved as `remaining` in `data\state.json` and `data\calls.jsonl`: amount, date or month,
  and `status: customer_stated`. A date past the limit is what the customer *said*, not an approved extension.

## Voices and languages

- **One voice per sentence.** In a Hindi or Hinglish sentence, English words, amounts and dates are written in
  Devanagari first (for example "आठ हज़ार नौ सौ पचास रुपये"), so the Hindi voice says all of it instead of a second
  voice cutting in. Pure English sentences use the English voice.
- **Speech recognition is one pass per reply.** A Hindi or Hinglish customer is recognised as Hindi in a single pass
  (about 2 s per reply on a laptop CPU); English words come out in Devanagari. The older mode that tells Hindi from
  English on every pause-separated piece is still available (`models.stt.per_piece_language: true`) but cost about
  3.5 s per piece, and a long reply took 20 s or more.
- The first steps (confirm the name, ask for consent) are fixed, scripted lines run by code, because a small local
  model is unreliable at them in Hindi. The language model takes over for the conversation about the loan.

## Settings

Edit `config.yaml` (next to `run_app.py`, or next to the exe if you built one): company name, agent names, calling window, payment limits, how many refusals
before handover (`persuasion.max_refusals`), and models. `demo_mode: true` lets you test at any hour. Set it to
`false` for real use so the 8 AM to 7 PM window is enforced.

Customers and call history live in `data\` (`borrowers.json`, `calls.jsonl`). **Reset demo data** clears statuses
and attempt counts but keeps customer details.

## Build the exe yourself / develop

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_exe.ps1   # builds dist\CollectionsVoiceAgent\ (Vulkan GPU)
.\.venv\Scripts\python.exe run_app.py                          # run from source
.\.venv\Scripts\python.exe -m pytest                           # 733 tests, no models or audio needed
.\.venv\Scripts\python.exe scripts\make_caller_pictures.py     # redraw the caller pictures and the icon (needs Pillow)
```

A rebuild only replaces the program files in `dist\CollectionsVoiceAgent\`. Your `models\`, `data\` and
`config.yaml` there are left alone. Add `-SkipInstall` to build without touching pip. Close the app first.

## Honest limits

- The tests use fake speech and fake models. The live conversation quality (Hindi speech recognition on the
  `small` Whisper model, a 4B model's judgement, Piper voices) depends on the downloaded models and your hardware.
  If Hindi recognition is weak, set `models.stt.model: "medium"`. If replies feel slow or weak, a bigger Qwen helps.
- The payment link, SMS and human hand-offs are simulated. They are saved as events, nothing is actually sent.
- This is a demo and training tool. Calling real people with an AI voice is regulated (consent, calling hours,
  recording, disclosure). Review the rules that apply to you with counsel before any real use.
