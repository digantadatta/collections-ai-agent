"""Typed configuration loaded from config.yaml."""

from __future__ import annotations

import re
from datetime import datetime, time
from pathlib import Path
from typing import Literal, Optional
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

_TIME_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


class ConfigError(Exception):
    """Raised when config.yaml is missing or invalid."""


class CompanyConfig(BaseModel):
    name: str
    agent_gender: Literal["male", "female"] = "male"   # male = Rohit, female = Riya
    agent_names: dict[str, str] = Field(default_factory=lambda: {"male": "Rohit", "female": "Riya"})
    support_phone: str = ""
    currency: str = "INR"
    default_language: Literal["auto", "en", "hi", "hinglish", "bn"] = "auto"
    # How the name is pronounced in Hindi speech, so the Hindi voice can say it. Optional.
    name_hi: str = ""
    agent_names_hi: dict[str, str] = Field(default_factory=lambda: {"male": "रोहित", "female": "रिया"})
    # The same for Bengali speech.
    name_bn: str = ""
    agent_names_bn: dict[str, str] = Field(default_factory=lambda: {"male": "রোহিত", "female": "রিয়া"})

    @property
    def agent_name(self) -> str:
        return self.agent_names.get(self.agent_gender) or ("Rohit" if self.agent_gender == "male" else "Riya")


class CallingConfig(BaseModel):
    demo_mode: bool = True
    timezone: str = "Asia/Kolkata"
    window_start: str = "08:00"
    window_end: str = "19:00"
    max_attempts_per_day: int = 3
    max_identity_attempts: int = 3
    # False: the customer confirming their name and agreeing to talk is enough. True: also ask for the
    # birth year or pincode on file before anything about the loan is said.
    require_security_check: bool = False
    max_call_seconds: int = 600
    # Save every call (audio of both sides, each heard utterance, a timeline) to data/recordings/ so errors can be
    # found afterwards. The agent already tells the customer that the call is recorded.
    record_calls: bool = True
    # Also put the customer's camera (when they switch it on) in a corner of the recorded video, to check what the agent
    # saw and how it reacted. The agent then tells the customer that the camera IS recorded. Off = never recorded.
    record_customer_camera: bool = False

    @field_validator("window_start", "window_end")
    @classmethod
    def _check_time(cls, value: str) -> str:
        if not _TIME_RE.match(value):
            raise ValueError(f"'{value}' is not HH:MM (24h)")
        return value

    @field_validator("timezone")
    @classmethod
    def _check_tz(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except ZoneInfoNotFoundError as exc:
            raise ValueError(f"'{value}' is not a known IANA timezone") from exc
        return value

    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def now(self) -> datetime:
        return datetime.now(self.tz())

    def window(self) -> tuple[time, time]:
        return time.fromisoformat(self.window_start), time.fromisoformat(self.window_end)


class PaymentConfig(BaseModel):
    max_promise_days: int = 15
    severe_dpd: int = 30
    max_promise_days_severe: int = 7
    min_partial_percent: int = Field(50, ge=1, le=100)
    payment_link_base: str = "https://pay.example.com/"


class PersuasionConfig(BaseModel):
    max_refusals: int = Field(3, ge=1, le=10)
    escalate_after_seconds: int = Field(240, ge=30)
    escalation_team: str = "Customer Strategy expert"


class LLMConfig(BaseModel):
    gguf_path: str = "models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf"   # the model file, loaded directly (no Ollama)
    model: str = "Qwen3 4B Instruct"                                # display name only
    temperature: float = 0.3
    num_ctx: int = 4096
    max_tokens: int = Field(220, ge=32)      # a spoken turn is short
    n_threads: int = 0                       # 0 = pick automatically
    n_gpu_layers: int = -1             # -1 = all layers on the GPU; 0 = CPU only
    # The model for video calls. The talking face needs ~4 GB of the graphics card, and with it the bigger model no longer
    # fits (it spills into system memory: 15-40 s per reply). "" = the same model as voice calls.
    video_gguf_path: str = ""
    video_num_ctx: int = 0             # 0 = num_ctx


class VideoConfig(BaseModel):
    enabled: bool = True
    bad_connection: bool = True         # now and then a short soft or frozen moment, like a mobile connection
    camera_cues: bool = True            # let the agent react to the customer's camera, when the customer switches it on
    phone_port: int = 8443              # "Join from phone": the HTTPS port on this PC (the next free one if it is taken)
    phone_barge_in: bool = True         # the phone cancels its own echo, so the customer can interrupt the agent from it
    phone_grace_s: float = 15.0         # a phone that drops off the Wi-Fi this long ends the call
    # Also serve the phone link on the internet through Tailscale Funnel (https://<pc>.<tailnet>.ts.net/join/<code>),
    # while "Join from phone" is on. Anyone with the link can open it and ask for a call, so the code gets 128 bits.
    phone_public: bool = False
    phone_call_cooldown_s: float = 30.0  # "Call me now" from the phone: at most one call this often
    phone_autostart: bool = False        # switch "Join from phone" on by itself when the app opens


class STTConfig(BaseModel):
    engine: str = "cpu"                 # "gpu": whisper.cpp on the graphics card, "cpu" below as its fallback
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = 0                # 0 = 4. More did not make it faster in tests
    per_piece_language: bool = False    # True: tell Hindi from English on every pause-separated piece. Slow
    bengali_model: str = ""             # e.g. "medium": a bigger Whisper only for Bengali. "" = off (it was 3x slower)


# Piper's Bengali voice has 16 speakers ("name#N"). Measured median pitch: #0 is the lowest (~127 Hz, closest to Rohit's
# Hindi voice at ~98 Hz) and #15 (~232 Hz) is the closest to Riya's Hindi voice (~209 Hz). Before, both used #0, so Riya
# turned into a low voice the moment the call went Bengali.
DEFAULT_VOICES: dict[str, dict[str, str]] = {
    "male": {"en": "en_US-ryan-medium", "hi": "hi_IN-pratham-medium", "bn": "bn_BD-google-medium#0"},
    "female": {"en": "en_US-amy-medium", "hi": "hi_IN-priyamvada-medium", "bn": "bn_BD-google-medium#15"},
}


class TTSConfig(BaseModel):
    models_dir: str = "models/piper"
    voices: dict[str, dict[str, str]] = Field(default_factory=lambda: {k: dict(v) for k, v in DEFAULT_VOICES.items()})
    # "native": Piper's Bengali voice, gender-matched speaker (real Bengali that Bengali speakers understand).
    # "agent": the agent's Hindi voice reads the Bengali in Hindi letters. Same timbre, but on real calls Bengali speakers
    # could not understand it, so it is no longer the default.
    bengali_voice: str = "native"
    # Pace per language (Piper length_scale multiplier, smaller = faster), so the agent talks at one speed in every
    # language. Measured: the Bengali voice took 8.5 s for what the Hindi voice said in 6.4 s.
    pace: dict[str, float] = Field(default_factory=lambda: {"en": 1.0, "hi": 1.0, "bn": 0.84})
    phone_feel: bool = True           # soft breaths and a faint line hiss, so it sounds like a person on a phone
    breath_chance: float = Field(0.35, ge=0.0, le=1.0)   # how often a longer sentence starts with a breath
    # "piper": the Piper voices above. "indic": the voice helper (voice\engine): AI4Bharat Indic-TTS speakers of each
    # language (Indian English, Hindi, Kolkata Bengali) turned into the agent's one voice by the OpenVoice V2 converter.
    # Piper is always loaded too and says any sentence the helper is missing, slow or stopped for.
    engine: Literal["piper", "indic"] = "piper"
    indic_device: Literal["auto", "gpu", "cpu"] = "auto"   # gpu: about 0.1 s per second of speech; cpu: about 0.5 s
    indic_models_dir: str = "models/voice"
    # Indic-TTS speaker per agent and language ("model:speaker"). The agent's own voice comes from voice\refs\<gender>.
    indic_speakers: dict[str, dict[str, str]] = Field(default_factory=lambda: {
        "male": {"en": "enhi:male", "hi": "enhi:hindimale", "bn": "bn:male"},
        "female": {"en": "enhi:female", "hi": "enhi:hindifemale", "bn": "bn:female"}})
    # Pace per language for these speakers (smaller = faster), measured on the same sentences in all three languages.
    indic_pace: dict[str, float] = Field(default_factory=lambda: {"en": 0.95, "hi": 1.0, "bn": 0.9})
    indic_timeout_s: float = Field(2.5, ge=0.3, le=20.0)        # later than this, Piper says the sentence
    indic_start_s: float = Field(60.0, ge=0.0, le=600.0)        # how long loading waits for the helper to be ready
    # Resolved from `voices` and the agent gender when the config loads. Do not set these by hand.
    voice_en: str = ""
    voice_hi: str = ""
    voice_bn: str = ""
    agent: str = "male"

    def use_gender(self, gender: str) -> None:
        self.agent = gender
        chosen = self.voices.get(gender) or DEFAULT_VOICES[gender]
        self.voice_en = chosen.get("en", DEFAULT_VOICES[gender]["en"])
        self.voice_hi = chosen.get("hi", DEFAULT_VOICES[gender]["hi"])
        self.voice_bn = chosen.get("bn", DEFAULT_VOICES[gender]["bn"])

    def all_voices(self) -> list[str]:
        names = []
        for gender in ("male", "female"):
            chosen = self.voices.get(gender) or DEFAULT_VOICES[gender]
            names += [chosen["en"], chosen["hi"], chosen.get("bn", DEFAULT_VOICES[gender]["bn"])]
        return list(dict.fromkeys(names))


class ModelsConfig(BaseModel):
    llm: LLMConfig = Field(default_factory=LLMConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)


class VoiceConfig(BaseModel):
    vad_aggressiveness: int = Field(2, ge=0, le=3)
    silence_ms: int = Field(700, ge=200, le=3000)
    barge_in_ms: int = Field(400, ge=100, le=2000)


class AppConfig(BaseModel):
    company: CompanyConfig
    calling: CallingConfig = Field(default_factory=CallingConfig)
    payment: PaymentConfig = Field(default_factory=PaymentConfig)
    persuasion: PersuasionConfig = Field(default_factory=PersuasionConfig)
    models: ModelsConfig = Field(default_factory=ModelsConfig)
    voice: VoiceConfig = Field(default_factory=VoiceConfig)

    @model_validator(mode="after")
    def _resolve_voices(self) -> "AppConfig":
        self.models.tts.use_gender(self.company.agent_gender)
        return self

    def set_agent_gender(self, gender: str) -> None:
        """Switch between Rohit (male) and Riya (female): name, voices and Hindi grammar follow."""
        self.company.agent_gender = "female" if gender == "female" else "male"
        self.models.tts.use_gender(self.company.agent_gender)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {config_path}: {exc}") from exc
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"Invalid configuration in {config_path}:"]
        for err in exc.errors():
            lines.append(f"  - {'.'.join(str(p) for p in err['loc'])}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc


def calling_allowed(config: AppConfig, now: Optional[datetime] = None) -> tuple[bool, str]:
    """Is it allowed to call right now? Demo mode always allows."""
    if config.calling.demo_mode:
        return True, "demo mode: calling window not enforced"
    now = now or config.calling.now()
    start, end = config.calling.window()
    if start <= now.time().replace(tzinfo=None) <= end:
        return True, "inside calling window"
    return False, (
        f"outside calling window {config.calling.window_start}-{config.calling.window_end} "
        f"({config.calling.timezone})"
    )
