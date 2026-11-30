"""Draws the two caller pictures (Rohit and Riya) and the app icon into assets/.

Needs Pillow (dev only, the app itself does not):   python scripts/make_caller_pictures.py
Outputs
  assets/caller_rohit.png, assets/caller_riya.png    full pictures with a name card (768 x 768)
  assets/avatar_rohit.png, assets/avatar_riya.png    round avatars shown in the app (transparent, 132 x 132)
  assets/app.ico                                     icon of the .exe and the window
"""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
S, K = 1024, 3                      # design space 1024 px, drawn 3x bigger and scaled down for smooth edges
FONT_BOLD = "C:/Windows/Fonts/segoeuib.ttf"
FONT_REG = "C:/Windows/Fonts/segoeui.ttf"

PEOPLE = {
    "rohit": dict(
        name="Rohit", sub="Diganta Finance  ·  virtual assistant",
        bg=("#dfe9ff", "#8fb0ff"), skin="#d9a273", skin_dark="#bf8458", hair="#1b1a1f",
        jacket="#1d2740", jacket_dark="#141c30", shirt="#f4f6fb", accent="#2f5bea", lip="#a8553f",
        long_hair=False,
    ),
    "riya": dict(
        name="Riya", sub="Diganta Finance  ·  virtual assistant",
        bg=("#f1e6ff", "#bfa2f2"), skin="#e2ae85", skin_dark="#c98f65", hair="#1a1417",
        jacket="#0f766e", jacket_dark="#0a544e", shirt="#f8f4ef", accent="#7c4dde", lip="#b5475b",
        long_hair=True,
    ),
}
HEADSET = "#2a2e38"


def _k(*vals):
    return [v * K for v in vals]


def _mix(a: str, b: str, t: float) -> tuple[int, int, int]:
    ca = tuple(int(a[i:i + 2], 16) for i in (1, 3, 5))
    cb = tuple(int(b[i:i + 2], 16) for i in (1, 3, 5))
    return tuple(round(x + (y - x) * t) for x, y in zip(ca, cb))


def _bezier(p0, p1, p2, steps=40):
    pts = []
    for i in range(steps + 1):
        t = i / steps
        pts.append((((1 - t) ** 2) * p0[0] + 2 * (1 - t) * t * p1[0] + t * t * p2[0],
                    ((1 - t) ** 2) * p0[1] + 2 * (1 - t) * t * p1[1] + t * t * p2[1]))
    return pts


def _soft(im: Image.Image, draw_fn, blur: float) -> Image.Image:
    """Composite a blurred shape (shadows, blush) onto im."""
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(layer))
    blurred = layer.convert("RGBa").filter(ImageFilter.GaussianBlur(blur * K)).convert("RGBA")
    return Image.alpha_composite(im, blurred)


def draw_person(key: str, card: bool) -> Image.Image:
    p = PEOPLE[key]
    W = S * K
    im = Image.new("RGBA", (W, W))
    d = ImageDraw.Draw(im)
    for y in range(W):                                           # background gradient
        d.line([(0, y), (W, y)], fill=_mix(p["bg"][0], p["bg"][1], y / W))
    im = _soft(im, lambda dd: dd.ellipse(_k(160, 90, 864, 800), fill=(255, 255, 255, 120)), 40)
    d = ImageDraw.Draw(im)

    skin, skin_dark, hair = p["skin"], p["skin_dark"], p["hair"]

    if p["long_hair"]:                                           # hair falling behind the shoulders
        d.ellipse(_k(298, 208, 726, 720), fill=hair)
        d.rounded_rectangle(_k(290, 400, 734, 900), radius=130 * K, fill=hair)

    # shoulders, jacket, shirt
    d.ellipse(_k(96, 730, 928, 1300), fill=p["jacket"])
    neck = _mix(skin, skin_dark, 0.55)
    d.rounded_rectangle(_k(450, 590, 574, 800), radius=40 * K, fill=neck)                  # neck
    if p["long_hair"]:
        d.polygon(_k(420, 742, 604, 742, 512, 905), fill=p["shirt"])                       # open neckline
        d.pieslice(_k(412, 690, 612, 860), 0, 180, fill=neck)
        d.polygon(_k(426, 748, 598, 748, 512, 900), fill=skin)
        d.polygon(_k(402, 742, 440, 742, 512, 925, 470, 1100, 330, 1100), fill=p["jacket_dark"])
        d.polygon(_k(622, 742, 584, 742, 512, 925, 554, 1100, 694, 1100), fill=p["jacket_dark"])
    else:
        d.polygon(_k(436, 738, 588, 738, 512, 940), fill=p["shirt"])
        d.polygon(_k(404, 736, 442, 736, 512, 950, 462, 1100, 318, 1100), fill=p["jacket_dark"])   # lapels
        d.polygon(_k(620, 736, 582, 736, 512, 950, 562, 1100, 706, 1100), fill=p["jacket_dark"])
        d.polygon(_k(494, 770, 530, 770, 540, 805, 484, 805), fill=p["accent"])             # tie knot
        d.polygon(_k(486, 805, 538, 805, 556, 960, 512, 1000, 468, 960), fill=p["accent"])
    im = _soft(im, lambda dd: dd.ellipse(_k(458, 650, 566, 716), fill=(0, 0, 0, 80)), 10)  # chin shadow
    d = ImageDraw.Draw(im)

    if p["long_hair"]:                                           # locks in front of the shoulders
        d.polygon(_k(336, 420, 392, 420, 380, 760, 340, 900, 288, 820, 296, 600), fill=hair)
        d.polygon(_k(688, 420, 632, 420, 644, 760, 684, 900, 736, 820, 728, 600), fill=hair)
    else:                                                        # ears
        d.ellipse(_k(318, 428, 376, 546), fill=skin)
        d.ellipse(_k(648, 428, 706, 546), fill=skin)

    d.ellipse(_k(338, 236, 686, 668), fill=skin)                 # face

    # hair on top: a cap with a rounded hairline
    d.chord(_k(324, 206, 700, 566), 180, 360, fill=hair)
    d.ellipse(_k(372, 318, 652, 520), fill=skin)
    if p["long_hair"]:
        d.polygon(_k(340, 390, 396, 316, 512, 262, 460, 330, 392, 420, 362, 470), fill=hair)
        d.polygon(_k(684, 390, 628, 316, 512, 262, 566, 330, 632, 420, 662, 470), fill=hair)
    else:
        d.polygon(_k(346, 432, 340, 392, 372, 326, 470, 278, 640, 300, 684, 392, 680, 432, 660, 402, 628, 352, 540, 334, 450, 346, 390, 392, 372, 432),
                  fill=hair)

    # blush
    im = _soft(im, lambda dd: (dd.ellipse(_k(372, 530, 442, 574), fill=(230, 110, 100, 90)),
                               dd.ellipse(_k(582, 530, 652, 574), fill=(230, 110, 100, 90))), 10)
    d = ImageDraw.Draw(im)

    # eyes, brows, nose, mouth
    for cx in (446, 578):
        d.ellipse(_k(cx - 29, 462, cx + 29, 500), fill="#fbfbfb")
        d.ellipse(_k(cx - 15, 462, cx + 15, 498), fill="#2a1d18")
        d.ellipse(_k(cx - 5, 468, cx + 5, 478), fill="#ffffff")
        d.arc(_k(cx - 30, 458, cx + 30, 504), 195, 345, fill=hair, width=5 * K)                   # upper lid line
        d.arc(_k(cx - 36, 420, cx + 36, 470), 205, 335, fill=hair, width=8 * K)                   # brow
    d.line(_k(512, 490, 504, 548), fill=skin_dark, width=7 * K)
    d.arc(_k(484, 536, 540, 576), 20, 160, fill=skin_dark, width=8 * K)
    d.chord(_k(458, 586, 566, 646), 5, 175, fill="#ffffff", outline=p["lip"], width=8 * K)

    if p["long_hair"]:
        for cx in (338, 686):                                    # gold earrings
            d.ellipse(_k(cx - 13, 548, cx + 13, 574), fill="#e6b84a")

    # headset: band over the head, ear cups, microphone boom
    d.arc(_k(316, 186, 708, 640), 182, 358, fill=HEADSET, width=22 * K)
    for x0, x1 in ((290, 340), (684, 734)):
        d.rounded_rectangle(_k(x0, 440, x1, 566), radius=24 * K, fill=HEADSET)
        d.rounded_rectangle(_k(x0 + 8, 456, x1 - 8, 550), radius=16 * K, fill=p["accent"])
    boom = _bezier((312, 560), (322, 700), (462, 650))
    d.line([(x * K, y * K) for x, y in boom], fill=HEADSET, width=10 * K, joint="curve")
    d.ellipse(_k(442, 636, 490, 668), fill=HEADSET)

    im = im.resize((S, S), Image.LANCZOS)
    if card:                                                     # name card at the bottom
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((196, 846, 828, 990), radius=40, fill=(255, 255, 255, 240))
        d.ellipse((246, 880, 272, 906), fill="#2fbf71")
        d.text((288, 893), p["name"], font=ImageFont.truetype(FONT_BOLD, 54), fill="#1a2233", anchor="lm")
        d.text((512, 951), p["sub"], font=ImageFont.truetype(FONT_REG, 30), fill="#5b6577", anchor="mm")
    return im


def circle(img: Image.Image, size: int, crop=(130, 90, 894, 854)) -> Image.Image:
    img = img.crop(crop).resize((size * 4, size * 4), Image.LANCZOS)
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, img.size[0] - 1, img.size[1] - 1), fill=255)
    img.putalpha(mask)
    return img.resize((size, size), Image.LANCZOS)


def app_icon() -> Image.Image:
    n = 1024
    im = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((0, 0, n - 1, n - 1), radius=230, fill="#2f5bea")
    d.arc((190, 170, 834, 790), 180, 360, fill="white", width=70)
    for x0, x1 in ((140, 270), (754, 884)):
        d.rounded_rectangle((x0, 440, x1, 700), radius=60, fill="white")
    d.line(_bezier((200, 690), (210, 860), (560, 830)), fill="white", width=40, joint="curve")
    d.ellipse((540, 800, 650, 870), fill="white")
    return im


def main() -> int:
    OUT.mkdir(exist_ok=True)
    for key in PEOPLE:
        draw_person(key, card=True).resize((768, 768), Image.LANCZOS).save(OUT / f"caller_{key}.png", optimize=True)
        circle(draw_person(key, card=False), 132).save(OUT / f"avatar_{key}.png", optimize=True)
    app_icon().save(OUT / "app.ico", sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
    print("wrote", ", ".join(sorted(p.name for p in OUT.iterdir())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
