"""Turn an AI4Bharat Indic-TTS release zip into the small files the voice helper loads.

    python prepare_models.py <bn.zip or en+hi.zip> <models/voice/indic/<name>>

The release checkpoints (about 1.5 GB per language) also hold the training state: optimizer, discriminators, aligner.
Only the FastPitch and HiFi-GAN generator weights are kept (about 270 MB), weight norm is folded in, and everything is
saved as plain tensors, so the helper loads them with torch.load(weights_only=True) and needs no Coqui TTS.
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import torch


def _load(blob: bytes) -> dict:
    try:
        return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - Coqui checkpoints also pickle their config; the zip is from AI4Bharat's release
        return torch.load(io.BytesIO(blob), map_location="cpu", weights_only=False)


def _fold_weight_norm(state: dict) -> dict:
    out = {}
    for key, value in state.items():
        if key.endswith(".weight_g"):
            base = key[: -len(".weight_g")]
            out[base + ".weight"] = torch._weight_norm(state[base + ".weight_v"], value, 0)
        elif not key.endswith(".weight_v"):
            out[key] = value
    return out


def prepare(zip_path: Path, out: Path) -> None:
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        top = names[0].split("/")[0]
        read = lambda rel: z.read(f"{top}/{rel}")  # noqa: E731
        cfg = json.loads(read("fastpitch/config.json"))
        vcfg = json.loads(read("hifigan/config.json"))
        speakers = _load(read("fastpitch/speakers.pth"))
        fp = _load(read("fastpitch/best_model.pth"))["model"]
        hg = _load(read("hifigan/best_model.pth"))["model"]
    fastpitch = {k: v.float().contiguous() for k, v in fp.items() if not k.startswith("aligner.")}
    hifigan = {k[len("model_g."):]: v.float().contiguous()
               for k, v in _fold_weight_norm({k: v for k, v in hg.items() if k.startswith("model_g.")}).items()}
    chars = cfg["characters"]
    vocab = [chars["pad"], *chars["punctuations"], *chars["characters"], chars["blank"]]   # Coqui's VitsCharacters
    ma = cfg["model_args"]
    gen = vcfg["generator_model_params"]
    meta = {
        "source": f"AI4Bharat Indic-TTS, v1-checkpoints-release {zip_path.name}",
        "vocab": vocab,
        "speakers": {str(k): int(v) for k, v in speakers.items()},
        "sample_rate": cfg["audio"]["sample_rate"],
        "hidden": ma["hidden_channels"], "heads": ma["encoder_params"]["num_heads"],
        "ffn": ma["encoder_params"]["hidden_channels_ffn"], "layers": ma["encoder_params"]["num_layers"],
        "pitch_hidden": ma["pitch_predictor_hidden_channels"], "dur_hidden": ma["duration_predictor_hidden_channels"],
        "hifigan": gen,
    }
    if fastpitch["emb.weight"].shape[0] != len(vocab):
        raise ValueError(f"vocabulary size {len(vocab)} does not match the model ({fastpitch['emb.weight'].shape[0]})")
    out.mkdir(parents=True, exist_ok=True)
    torch.save(fastpitch, out / "fastpitch.pt")
    torch.save(hifigan, out / "hifigan.pt")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
    print("ok", sys.argv[2])
