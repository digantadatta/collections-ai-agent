"""The voice helper's networks, in plain PyTorch.

FastPitch + HiFi-GAN: AI4Bharat Indic-TTS (https://github.com/AI4Bharat/Indic-TTS), trained with Coqui TTS. Only the
inference path is re-written here (same layer names, so the released weights load as they are); Coqui itself is not
needed to run them. Weights are stripped to plain tensors by setup (see voice/engine/README.md).

Tone colour converter: OpenVoice V2 (https://github.com/myshell-ai/OpenVoice), the unchanged network in ./openvoice.
"""
from __future__ import annotations

import json
import math
import re
import sys
import unicodedata
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------------------------------------------------------------
# FastPitch (Coqui ForwardTTS with fftransformer encoder/decoder, pitch predictor, speaker embedding)


class FFTransformer(nn.Module):
    def __init__(self, ch: int, heads: int, ffn: int, k: int = 3):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(ch, heads)
        self.conv1 = nn.Conv1d(ch, ffn, k, padding=(k - 1) // 2)
        self.conv2 = nn.Conv1d(ffn, ch, k, padding=(k - 1) // 2)
        self.norm1 = nn.LayerNorm(ch)
        self.norm2 = nn.LayerNorm(ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, C, T]
        src = x.permute(2, 0, 1)
        src2 = self.self_attn(src, src, src, need_weights=False)[0]
        src = self.norm1(src + src2 + src2)                    # as trained: residual added twice (dropout is off)
        src = src.permute(1, 2, 0)
        src = src + self.conv2(F.relu(self.conv1(src)))
        return self.norm2(src.transpose(1, 2)).transpose(1, 2)


class FFTBlock(nn.Module):
    def __init__(self, ch: int, heads: int, ffn: int, layers: int):
        super().__init__()
        self.fft_layers = nn.ModuleList([FFTransformer(ch, heads, ffn) for _ in range(layers)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.fft_layers:
            x = layer(x)
        return x


class ChannelNorm(nn.Module):
    def __init__(self, ch: int, eps: float = 1e-4):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, ch, 1))
        self.beta = nn.Parameter(torch.zeros(1, ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(1, keepdim=True)
        var = ((x - mean) ** 2).mean(1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.gamma + self.beta


class Predictor(nn.Module):
    """Duration / pitch predictor: 2 x (conv -> relu -> norm) -> 1x1 conv."""

    def __init__(self, cin: int, hidden: int, k: int = 3):
        super().__init__()
        self.conv_1 = nn.Conv1d(cin, hidden, k, padding=k // 2)
        self.norm_1 = ChannelNorm(hidden)
        self.conv_2 = nn.Conv1d(hidden, hidden, k, padding=k // 2)
        self.norm_2 = ChannelNorm(hidden)
        self.proj = nn.Conv1d(hidden, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm_1(torch.relu(self.conv_1(x)))
        x = self.norm_2(torch.relu(self.conv_2(x)))
        return self.proj(x)


class _Wrap(nn.Module):
    def __init__(self, **children):
        super().__init__()
        for k, v in children.items():
            setattr(self, k, v)


class FastPitch(nn.Module):
    def __init__(self, meta: dict):
        super().__init__()
        ch, heads, ffn, layers = meta["hidden"], meta["heads"], meta["ffn"], meta["layers"]
        self.emb = nn.Embedding(len(meta["vocab"]), ch)
        self.emb_g = nn.Embedding(len(meta["speakers"]), ch)
        self.encoder = _Wrap(encoder=FFTBlock(ch, heads, ffn, layers))
        dec = _Wrap(transformer_block=FFTBlock(ch, heads, ffn, layers), postnet=nn.Conv1d(ch, 80, 1))
        self.decoder = _Wrap(decoder=dec)
        self.duration_predictor = Predictor(ch, meta["dur_hidden"])
        self.pitch_predictor = Predictor(ch, meta["pitch_hidden"])
        self.pitch_emb = nn.Conv1d(1, ch, 3, padding=1)
        self.register_buffer("pe", torch.zeros(1, ch, 5000))
        self.ch = ch

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        if prefix + "pos_encoder.pe" in state:
            state[prefix + "pe"] = state.pop(prefix + "pos_encoder.pe")
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, speaker: int, length_scale: float = 1.0) -> torch.Tensor:
        """ids [1, T] -> mel [1, 80, frames]. One sentence at a time (no padding masks needed)."""
        g = self.emb_g(torch.tensor([speaker], device=ids.device)).unsqueeze(-1)
        o_en = self.encoder.encoder(self.emb(ids).transpose(1, 2)) + g
        dur = (torch.exp(self.duration_predictor(o_en)[:, 0]) - 1) * length_scale
        dur = torch.round(dur.clamp(min=1.0)).long()[0]                       # [T]
        o_en = o_en + self.pitch_emb(self.pitch_predictor(o_en))
        x = torch.repeat_interleave(o_en, dur, dim=2)                          # expand by durations
        x = x * math.sqrt(self.ch) + self.pe[:, :, : x.size(2)]
        dec = self.decoder.decoder
        return dec.postnet(dec.transformer_block(x))


# ---------------------------------------------------------------------------------------------------------------------
# HiFi-GAN generator (weight norm already removed by setup)


class ResBlock(nn.Module):
    def __init__(self, ch: int, k: int, dil: list[int]):
        super().__init__()
        pad = lambda d: (k * d - d) // 2  # noqa: E731
        self.convs1 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=d, padding=pad(d)) for d in dil])
        self.convs2 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=1, padding=pad(1)) for _ in dil])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2 in zip(self.convs1, self.convs2):
            x = x + c2(F.leaky_relu(c1(F.leaky_relu(x, 0.1)), 0.1))
        return x


class HifiGan(nn.Module):
    def __init__(self, p: dict):
        super().__init__()
        init = p["upsample_initial_channel"]
        self.conv_pre = nn.Conv1d(80, init, 7, 1, padding=3)
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        for i, (u, k) in enumerate(zip(p["upsample_factors"], p["upsample_kernel_sizes"])):
            self.ups.append(nn.ConvTranspose1d(init // 2 ** i, init // 2 ** (i + 1), k, u, padding=(k - u) // 2))
            for rk, rd in zip(p["resblock_kernel_sizes"], p["resblock_dilation_sizes"]):
                self.resblocks.append(ResBlock(init // 2 ** (i + 1), rk, rd))
        self.conv_post = nn.Conv1d(init // 2 ** len(self.ups), 1, 7, 1, padding=3)
        self.n_k = len(p["resblock_kernel_sizes"])

    def _load_from_state_dict(self, state, prefix, *args, **kwargs):
        for key in [k for k in state if k.startswith(prefix + "model_g.")]:
            state[prefix + key[len(prefix) + 8:]] = state.pop(key)
        super()._load_from_state_dict(state, prefix, *args, **kwargs)

    @torch.inference_mode()
    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        o = self.conv_pre(F.pad(mel, (5, 5), "replicate"))
        for i, up in enumerate(self.ups):
            o = up(F.leaky_relu(o, 0.1))
            z = self.resblocks[i * self.n_k](o)
            for j in range(1, self.n_k):
                z = z + self.resblocks[i * self.n_k + j](o)
            o = z / self.n_k
        return torch.tanh(self.conv_post(F.leaky_relu(o)))[0, 0]


# ---------------------------------------------------------------------------------------------------------------------
# Text -> ids, as Coqui's multilingual_cleaners + character tokenizer did in training


_WS = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).lower()
    text = text.replace(";", ",").replace("-", " ").replace(":", ",")
    text = re.sub(r"[<>()\[\]\"]+", "", text)
    return _WS.sub(" ", text).strip()


class IndicVoice:
    """One Indic-TTS language model: text -> 22.05 kHz float audio."""

    def __init__(self, folder: Path, device: str = "cpu"):
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.ids = {c: i for i, c in enumerate(self.meta["vocab"])}
        self.speakers: dict[str, int] = self.meta["speakers"]
        self.rate = int(self.meta["sample_rate"])
        self.device = device
        self.fastpitch = FastPitch(self.meta)
        self.fastpitch.load_state_dict(torch.load(folder / "fastpitch.pt", map_location="cpu", weights_only=True))
        self.hifigan = HifiGan(self.meta["hifigan"])
        self.hifigan.load_state_dict(torch.load(folder / "hifigan.pt", map_location="cpu", weights_only=True))
        self.fastpitch.eval().to(device)
        self.hifigan.eval().to(device)

    def text_to_ids(self, text: str) -> list[int]:
        return [self.ids[c] for c in clean_text(text) if c in self.ids]

    def synthesize(self, text: str, speaker: str, length_scale: float = 1.0) -> torch.Tensor:
        ids = self.text_to_ids(text)
        if not ids:
            return torch.zeros(0)
        mel = self.fastpitch(torch.tensor([ids], device=self.device), self.speakers[speaker], length_scale)
        return self.hifigan(mel)


# ---------------------------------------------------------------------------------------------------------------------
# OpenVoice V2 tone colour converter


def spectrogram(y: torch.Tensor, n_fft: int = 1024, hop: int = 256, win: int = 1024) -> torch.Tensor:
    """Linear magnitude spectrogram exactly as OpenVoice's mel_processing.spectrogram_torch (center=False)."""
    y = F.pad(y.unsqueeze(1), ((n_fft - hop) // 2, (n_fft - hop) // 2), mode="reflect").squeeze(1)
    window = torch.hann_window(win, device=y.device, dtype=y.dtype)
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=win, window=window, center=False, pad_mode="reflect",
                      normalized=False, onesided=True, return_complex=True)
    return torch.sqrt(spec.real.pow(2) + spec.imag.pow(2) + 1e-6)


class ToneConverter:
    def __init__(self, folder: Path, device: str = "cpu"):
        from openvoice.models import SynthesizerTrn

        hps = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        self.rate = hps["data"]["sampling_rate"]
        self.model = SynthesizerTrn(0, hps["data"]["filter_length"] // 2 + 1, n_speakers=0, **hps["model"])
        state = torch.load(folder / "checkpoint.pth", map_location="cpu", weights_only=True)
        self.model.load_state_dict(state.get("model", state), strict=False)
        self.model.eval()
        for m in self.model.dec.ups:
            torch.nn.utils.remove_weight_norm(m)
        for r in self.model.dec.resblocks:
            r.remove_weight_norm()
        self.model.to(device)
        self.device = device

    @torch.inference_mode()
    def embedding(self, clips: list[torch.Tensor]) -> torch.Tensor:
        """Tone colour of a voice: the mean over a few clips of it, [1, 256, 1]."""
        gs = [self.model.ref_enc(spectrogram(c.to(self.device).unsqueeze(0)).transpose(1, 2)).unsqueeze(-1)
              for c in clips if c.numel() > 4096]
        return torch.stack(gs).mean(0)

    @torch.inference_mode()
    def convert(self, audio: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor, tau: float = 0.3) -> torch.Tensor:
        spec = spectrogram(audio.to(self.device).unsqueeze(0))
        lengths = torch.tensor([spec.size(-1)], device=self.device)
        return self.model.voice_conversion(spec, lengths, sid_src=src, sid_tgt=tgt, tau=tau)[0][0, 0]
