# Collections AI Agent

A Windows desktop app in which an AI agent talks to **one customer at a time** about an overdue EMI: by **voice**, or on a
**video call** with a talking face that can also **see the customer's camera**. It speaks **English, Hindi, Hinglish and
Bengali**. The language model, the speech recognition and the voices all run on your own PC.

![The app](docs/images/app.png)

| Voice call | Video call |
|---|---|
| ![Voice call](docs/images/voice_call.png) | ![Video call](docs/images/video_call.png) |

<p align="center"><img src="docs/images/incoming_call.png" width="240" alt="Incoming call"></p>

<sub>The customers in the pictures are made up (`data/borrowers.example.json`). The agent's lines come from the model; the
customer's lines were typed in. The video picture is laid out from a still of the generated face. The agents' faces are not
photographs of anyone, and are marked "AI".</sub>

**Contents:** [What it does](#what-it-does) · [How it works](#how-it-works) · [Install](#install) · [Run](#run) ·
[Work on the code: pull, edit, push](#work-on-the-code-pull-edit-push) · [Folder layout](#folder-layout) ·
[Details](#the-flow) · [Honest limits](#honest-limits)

## What it does

| | |
|---|---|
| **Voice** | Hears the customer, thinks and answers in speech, follows a language switch, can be interrupted (headphones) |
| **Video** | A talking face, lip-synced to the agent's speech (Rohit or Riya) |
| **Vision** | With the customer's camera on, reacts to what it sees (present or away, mood, surroundings) |
| **Negotiation** | Today first, then part payment, then a date within the limit. Amounts and dates are checked by code |
| **Empathy** | Hardship, bereavement, distress and "stop calling" are recognised, and the pressure stops |
| **Guardrails** | Every sentence is screened before it is spoken. Never threatens, never claims to be human |
| **Records** | Each call saved with transcript and timings, the promise to pay and the next follow-up date |
| **Demo calls** | On the PC, from a phone browser, or through WhatsApp to people who agreed to it (the last two are off by default) |

## How it works

One turn of a call:

```mermaid
flowchart LR
    A[Customer speaks] --> B[Voice activity detection]
    B --> C[Whisper<br/>speech to text]
    C --> D{"Signals in code:<br/>grief, abuse, stop,<br/>already paid"}
    D -->|special case| E[Fixed, safe step]
    D -->|"amount, date, yes or no"| F[Negotiation in code]
    D -->|conversation| G[Qwen3 4B<br/>llama.cpp]
    E --> H[Guardrails<br/>check every sentence]
    F --> H
    G --> H
    H --> I[Piper<br/>text to speech]
    I --> J[Speaker]
    I --> K[Talking face<br/>on video calls]
    L[Customer's camera] -.->|cues| D
```

One call:

```mermaid
flowchart TD
    S[Trigger call] --> P{"Allowed now?<br/>hours, attempts,<br/>do-not-call"}
    P -->|no| X[No call]
    P -->|yes| R[Rings] --> O[Says it is a virtual assistant<br/>and that the call is recorded]
    O --> Q{Right person?}
    Q -->|no| W[Says nothing about the loan, ends]
    Q -->|yes| C{Good time to talk?}
    C -->|no| B[Callback noted]
    C -->|yes| D[States what is due, asks for today]
    D --> N[Negotiates amount and date]
    N -->|agreed| V[Reads it back, customer confirms] --> T["Promise saved, link sent (simulated)"]
    N -->|"hardship, dispute, wants a person"| H[Handed to a person]
    N -->|stop calling| Z[Do-not-call list]
```

## Install

You need **Windows 10 or 11**, **Python 3.12**, and [**Git for Windows**](https://git-scm.com/download/win) (it includes Git
LFS). To build the language-model library you also need the Visual Studio Build Tools with C++, and for the graphics card the
[Vulkan SDK](https://vulkan.lunarg.com/). It was built and run on an AMD RX 9060 XT (16 GB) with a Ryzen 5 5500.

**Every model file with its link, size, checksum and the folder it goes in:**
[install_guide/INSTALL_MODELS.txt](install_guide/INSTALL_MODELS.txt). The short way for voice calls is below.

**1. Get the code**

```powershell
git clone https://github.com/digantadatta/collections-ai-agent.git
cd collections-ai-agent
```

**2. Make the Python environment and install the packages** (lines 2 and 3 build the language-model library for the graphics
card and take several minutes)

```powershell
py -3.12 -m venv .venv
$env:CMAKE_ARGS = "-DGGML_VULKAN=on"
.\.venv\Scripts\python.exe -m pip install --no-binary llama-cpp-python "llama-cpp-python==0.3.37"
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

No suitable graphics card? Leave out the `$env:CMAKE_ARGS` line and set `n_gpu_layers: 0` in `config.yaml`. It is much slower.

**3. Get the language model** (Qwen3 4B, 2.5 GB, stored in this repository on the `llm-weights` branch)

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\get_llm.ps1
```

**4. Get the speech models** (Whisper and the Piper voices, about 2.5 GB, from Hugging Face). This downloads only what is
missing, so it also fetches the language model if step 3 was not possible.

```powershell
.\.venv\Scripts\python.exe -m collector.setup_models
```

**5. Check it.** 733 tests should pass. They need no models, microphone or graphics card.

```powershell
.\.venv\Scripts\python.exe -m pytest
```

### Not in the repository

| Missing | Without it | How to get it |
|---|---|---|
| `native\_pywhispercpp*.pyd` (Whisper on the graphics card) | Speech recognition runs on the CPU, slower | Build it: `native\README.txt` |
| `video\venv`, `models\video` (talking face, about 10 GB) | Voice calls only; the Video call switch stays off | `install_guide\INSTALL_MODELS.txt`, parts 6 and 7 |
| `voice\venv`, `voice\refs`, `models\voice` (extra Indian voices) | The Piper voices are used | `install_guide\INSTALL_MODELS.txt`, part 8. The clips in `voice\refs` are not published |
| `data\` (customers, recordings, logs) | Starts with five made-up customers | Never committed: it would be people's private data |

## Run

```powershell
.\.venv\Scripts\python.exe run_app.py
```

1. Pick a customer on the left, or fill in a new one.
2. Choose the agent (Rohit or Riya), the language, and voice or video.
3. Press **Trigger call**, then **Accept** in the window that rings: you play the customer. Headphones work best.
4. When it ends, the result shows on screen and the recording is under **Recordings**.

If the top says *Setup needed*, press **Set up models…**. Problems are written to `data\app.log`.

## Work on the code: pull, edit, push

`main` should always work. Make each change on a branch of its own and merge it with a pull request.

```mermaid
flowchart LR
    A[Pull main] --> B[New branch] --> C[Edit] --> D[Run the tests] --> E[Commit] --> F[Push the branch]
    F --> G[Pull request] --> H[Review] --> I[Merge to main] --> A
```

**Once, after cloning:** tell Git who you are. GitHub's private address keeps your email out of public commits: find yours at
[github.com/settings/emails](https://github.com/settings/emails).

```powershell
git config user.name "Your Name"
git config user.email "ID+username@users.noreply.github.com"
```

**1. Pull the newest code**

```powershell
git switch main
git pull --ff-only
```

**2. Start a branch** (a short name for the change)

```powershell
git switch -c fix-date-reading
```

**3. Edit, and try it.** Add a test for what you change. Where things are: [Folder layout](#folder-layout).

```powershell
.\.venv\Scripts\python.exe run_app.py
.\.venv\Scripts\python.exe -m pytest
```

**4. Commit** (look at what is included first)

```powershell
git status
git add -A
git commit -m "Read dates such as next Monday correctly"
```

**5. Push the branch.** The first push opens a browser window to sign in to GitHub.

```powershell
git push -u origin fix-date-reading
```

**6. Open a pull request.** GitHub shows **Compare & pull request** on the repository page. After review, press **Merge**.

**7. Clean up and carry on**

```powershell
git switch main
git pull --ff-only
git branch -d fix-date-reading
```

**main moved on while you were working?** Bring it into your branch, test, and push again:

```powershell
git fetch origin
git merge origin/main
.\.venv\Scripts\python.exe -m pytest
git push
```

If Git reports a conflict, open the named files, keep the right lines between `<<<<<<<` and `>>>>>>>`, remove the markers, then
`git add -A` and `git commit`.

**Never commit** anything from `data\` or `models\`, recordings, real customers' names or numbers, passwords or keys.
`.gitignore` keeps `data\` and `models\` out; do not force them in with `git add -f`. Never force-push to `main`.

## Folder layout

```
collector\        the app's source code
  gui.py            the window                      engine.py        one call: sound in, sound out
  session.py        the conversation, turn by turn  prompt.py        what the model is told
  negotiation.py    amounts and dates, in code      guardrails.py    what may never be said, signals
  phonetic.py       words by sound                  tools.py         promise to pay, link, hand-over
  stt*.py  tts.py   speech in, speech out           llm.py           Qwen through llama.cpp
  video_call.py     talking face                    video_look.py    how the picture looks
  phone_link.py     join from a phone               whatsapp_link.py WhatsApp demo calls
tests\            733 tests
scripts\          get_llm.ps1 (language model), build_exe.ps1 (the .exe), picture makers
video\engine\     the talking-face helper (its own Python)
voice\engine\     the extra-voices helper (its own Python)
native\           how to build Whisper for the graphics card
assets\           pictures and icon
docs\images\      the pictures above
install_guide\    INSTALL_MODELS.txt: every model file, its link and where it goes
config.yaml       all settings
run_app.py        starts the app
models\  data\    made on your PC, never committed
```

The work is split so each part runs where it is fastest:

| Part | What | Runs on |
|---|---|---|
| Brain | Qwen3 4B Instruct 2507 (`models\llm\`), loaded inside the app with llama.cpp | Graphics card (Vulkan), or CPU |
| Ears | Whisper large-v3-turbo through whisper.cpp; faster-whisper `small` as backup and language check | Graphics card; CPU |
| Mouth | Piper voices, male and female | CPU |
| Face | Ditto talking head | Graphics card (PyTorch) |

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
`call.m4a`, or `call.mp4` on a video call (the whole call, both voices, in one compressed file), `timeline.jsonl` (what was heard, how long recognition and the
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
