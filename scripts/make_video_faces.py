"""Generates the faces for the video call: people who do not exist. No photo and no named person goes in.

    video\\venv\\Scripts\\python.exe scripts\\make_video_faces.py OUT_FOLDER [how many per agent] [rohit|riya]

Needs Stable Diffusion XL in models\\sdxl (sd_xl_base_1.0.safetensors plus its small config and tokenizer files).
"""
import os
import sys
import time
from pathlib import Path

os.environ["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"      # attention is 20x slower on this card without it

import torch  # noqa: E402
from diffusers import DPMSolverMultistepScheduler, StableDiffusionXLPipeline  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1])
COUNT = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ONLY = sys.argv[3] if len(sys.argv) > 3 else ""
OUT.mkdir(parents=True, exist_ok=True)

LOOK = ("color webcam photo, head and shoulders, {who}, looking straight into the camera, {clothes}, kind attentive "
        "calm expression, closed mouth, blurred modern finance office with colleagues and monitors behind, soft natural light, photorealistic")
WHO = {
    "riya": ("38 year old Indian businesswoman, senior finance officer, hair tied back", "navy blazer, white shirt"),
    "rohit": ("40 year old Indian businessman, senior finance officer, short hair, light stubble", "charcoal suit, white shirt, navy tie"),
}
AVOID = ("black and white, monochrome, extreme close-up, bindi, forehead mark, child, teenager, cute, glamour, angry, stern, frown, smile, teeth, open mouth, tilted head, turned head, "
         "side view, full body, desk, hands, glasses, hat, text, watermark, painting, cartoon, 3d render, plastic skin, deformed")

pipe = StableDiffusionXLPipeline.from_single_file(
    str(ROOT / "models/sdxl/sd_xl_base_1.0.safetensors"), config=str(ROOT / "models/sdxl"), torch_dtype=torch.float16,
    local_files_only=True, add_watermarker=False)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config, use_karras_sigmas=True)
vae = pipe.vae
pipe.unet.to("cuda"), pipe.text_encoder.to("cuda"), pipe.text_encoder_2.to("cuda")
vae.to("cpu", torch.float32)                       # its last step stalls the card; the processor needs 2 to 3 minutes a face
pipe.set_progress_bar_config(disable=True)
todo = []
for name, (who, clothes) in WHO.items():
    if ONLY and name != ONLY:
        continue
    for k in range(COUNT):
        t = time.time()
        g = torch.Generator("cpu").manual_seed(1000 + k)
        todo.append((f"{name}_{k}.png", pipe(LOOK.format(who=who, clothes=clothes), negative_prompt=AVOID, num_inference_steps=32,
                                              guidance_scale=5.5, width=832, height=1024, generator=g,
                                              output_type="latent").images.float().cpu()))
        print(f"drawn in {time.time() - t:.0f}s", flush=True)
pipe.unet.to("cpu")                                # the card is free again from here on
torch.cuda.empty_cache()
for file, latent in sorted(todo, key=lambda x: x[0][-5]):
    t = time.time()
    with torch.no_grad():
        img = vae.decode(latent / vae.config.scaling_factor, return_dict=False)[0]
    pipe.image_processor.postprocess(img, output_type="pil")[0].save(OUT / file)
    print(f"{file} {time.time() - t:.0f}s", flush=True)
os._exit(0)
