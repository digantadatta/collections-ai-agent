"""Coarse cues from the customer's own camera, so the agent can react the way a person on a video call would.

What it looks at: is someone there, are they looking at the screen, how many people, and a few expressions compared with
how this person looked when the camera came on. What it never does: identify anyone, guess age, gender, religion, health
or honesty, or look at the room. A nod is not a yes: promises need spoken words.
"""
from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

import numpy as np

HOLD_S = 1.2            # a cue must last this long before it counts; a passing expression is not a mood
BASELINE_S = 4.0        # the first seconds with a face are this person's normal
MAX_GAP_S = 2.0


class CueLogic:
    """Turns one frame's measurements into steady cues. Kept apart from MediaPipe so that it can be tested."""

    def __init__(self) -> None:
        self._base: list[dict[str, float]] = []
        self._normal: dict[str, float] = {}
        self._first_face: float | None = None
        self._since: dict[str, float] = {}
        self._recent: collections.deque = collections.deque(maxlen=15)

    def _held(self, name: str, now: float, on: bool) -> bool:
        if not on:
            self._since.pop(name, None)
            return False
        return now - self._since.setdefault(name, now) >= HOLD_S

    def update(self, now: float, faces: int, m: dict[str, float] | None) -> dict:
        present = faces > 0 and m is not None
        out = {"present": True, "others": self._held("others", now, faces > 1), "looking": True, "mood": "neutral", "scene": "unknown"}
        if not present:
            self._since = {k: v for k, v in self._since.items() if k == "gone"}
            out["present"] = not self._held("gone", now, True)
            return out
        self._held("gone", now, False)
        self._recent.append(m)
        if self._first_face is None:
            self._first_face = now
        if now - self._first_face < BASELINE_S:
            self._base.append(m)
            return out
        if not self._normal:
            keys = m.keys()
            self._normal = {k: float(np.median([b.get(k, 0.0) for b in self._base])) if self._base else 0.0 for k in keys}
        # the last three seconds, so that talking (which moves the whole face) does not read as an expression
        avg = {k: float(np.mean([r[k] for r in self._recent])) for k in m}
        d = {k: avg[k] - self._normal.get(k, 0.0) for k in avg}
        out["looking"] = not self._held("away", now, abs(d["yaw"]) > 25 or d["pitch"] > 20 or avg["eyes_closed"] > 0.75)
        happy = self._held("happy", now, d["smile"] > 0.30)
        upset = self._held("upset", now, not happy and (d["frown"] > 0.18 or (d["brow_inner_up"] > 0.30 and d["smile"] < 0.05)))
        angry = self._held("angry", now, not happy and d["brow_down"] > 0.28)
        out["mood"] = "happy" if happy else "upset" if upset else "tense" if angry else "neutral"
        return out


class CueReader:
    def __init__(self, task: Path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self._det = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=task.read_bytes()), num_faces=3, output_face_blendshapes=True,
            output_facial_transformation_matrixes=True))
        self._logic = CueLogic()
        self.face: tuple[float, float, float, float] | None = None      # where the biggest face is, 0..1

    def read(self, rgb: np.ndarray, now: float) -> dict:
        res = self._det.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        m, self.face = None, None
        if res.face_blendshapes:
            boxes = [(min(p.x for p in f), min(p.y for p in f), max(p.x for p in f), max(p.y for p in f)) for f in res.face_landmarks]
            big = max(range(len(boxes)), key=lambda k: boxes[k][2] - boxes[k][0])
            self.face = boxes[big]
            s = {c.category_name: c.score for c in res.face_blendshapes[big]}
            r = np.array(res.facial_transformation_matrixes[big])[:3, :3]
            pair = lambda k: (s.get(k + "Left", 0.0) + s.get(k + "Right", 0.0)) / 2  # noqa: E731
            m = {"smile": pair("mouthSmile"), "frown": pair("mouthFrown"), "brow_down": pair("browDown"),
                 "brow_inner_up": s.get("browInnerUp", 0.0), "eyes_closed": pair("eyeBlink"),
                 "yaw": float(np.degrees(np.arctan2(r[0, 2], r[2, 2]))),
                 "pitch": float(np.degrees(np.arctan2(-r[1, 2], np.hypot(r[0, 2], r[2, 2]))))}
        return self._logic.update(now, len(res.face_landmarks), m)


# -- where they are, very roughly -------------------------------------------------------------------------------------------

# The only things it can ever say. Nothing here is about belongings, wealth, religion, health or other people.
SCENES = {
    "home": ["a person indoors in a room at home", "a person sitting in a bedroom", "a person sitting in a living room"],
    "office": ["a person in an office with desks", "a person working at an office"],
    "vehicle": ["a person inside a car", "a person driving a vehicle", "a person inside a bus or train"],
    "outdoors": ["a person outdoors on a street", "a person outside in a park or open air"],
}
SCENE_SURE = 0.80
SCENE_SEEN = 3              # this many looks in a row must agree


class SceneLogic:
    """Several looks must agree before a scene counts; anything less sure is 'unknown'."""

    def __init__(self) -> None:
        self._last, self._count, self.scene = "", 0, "unknown"

    def update(self, scores: dict[str, float]) -> str:
        best = max(scores, key=lambda k: scores[k])
        name = best if scores[best] >= SCENE_SURE else "unknown"
        self._count = self._count + 1 if name == self._last else 1
        self._last = name
        if self._count >= SCENE_SEEN:
            self.scene = name
        return self.scene


# What a person on a video call would notice and might mention when asked "can you see me?". Only neutral, visible things:
# never the face itself, body, age or looks. Each group is a zero-shot choice on the same CLIP picture vector as the scene,
# and a detail is used only when CLIP is sure of it (LOOK_SURE), so the agent never invents one.
LOOKS: dict[str, dict[str, list[str]]] = {
    "glasses": {"yes": ["a person wearing glasses", "a person wearing spectacles"],
                "no": ["a person not wearing glasses", "a face without glasses"]},
    "cap": {"yes": ["a person wearing a cap", "a person wearing a hat"], "no": ["a person with nothing on their head"]},
    "top": {"t-shirt": ["a person wearing a t-shirt"], "shirt": ["a person wearing a collared shirt"],
            "kurta": ["a person wearing a kurta"], "saree": ["a woman wearing a saree"],
            "jacket": ["a person wearing a jacket", "a person wearing a hoodie"]},
    "colour": {c: [f"a person wearing {c} clothes"] for c in
               ("white", "black", "blue", "red", "green", "yellow", "grey", "pink", "orange", "brown")},
}
LOOK_SURE = {"glasses": 0.8, "cap": 0.85, "top": 0.55, "colour": 0.5}


class SceneReader:
    """CLIP ViT-B/32 (MIT), quantised, on the processor."""

    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self._vision = ort.InferenceSession(str(folder / "vision_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        text = ort.InferenceSession(str(folder / "text_model_quantized.onnx"), opts, providers=["CPUExecutionProvider"])
        tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._names, vectors = [], []
        for name, phrases in SCENES.items():
            for phrase in phrases:
                ids = np.array([tok.encode("a webcam photo of " + phrase).ids], np.int64)
                feed = {i.name: ids if i.name == "input_ids" else np.ones_like(ids) for i in text.get_inputs()}
                v = text.run(["text_embeds"], feed)[0][0]
                self._names.append(name)
                vectors.append(v / np.linalg.norm(v))
        self._text = np.stack(vectors)
        self._logic = SceneLogic()
        self._looks: dict[str, tuple[list[str], np.ndarray]] = {}
        for group, labels in LOOKS.items():
            names, vecs = [], []
            for label, phrases in labels.items():
                for phrase in phrases:
                    ids = np.array([tok.encode("a webcam photo of " + phrase).ids], np.int64)
                    feed = {i.name: ids if i.name == "input_ids" else np.ones_like(ids) for i in text.get_inputs()}
                    v = text.run(["text_embeds"], feed)[0][0]
                    names.append(label)
                    vecs.append(v / np.linalg.norm(v))
            self._looks[group] = (names, np.stack(vecs))

    def _embed(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        h, w = rgb.shape[:2]
        scale = 224 / min(h, w)
        img = cv2.resize(rgb, (max(224, round(w * scale)), max(224, round(h * scale))), interpolation=cv2.INTER_AREA)
        y, x = (img.shape[0] - 224) // 2, (img.shape[1] - 224) // 2
        img = img[y:y + 224, x:x + 224].astype(np.float32) / 255
        img = (img - (0.48145466, 0.4578275, 0.40821073)) / (0.26862954, 0.26130258, 0.27577711)
        v = self._vision.run(["image_embeds"], {"pixel_values": img.transpose(2, 0, 1)[None].astype(np.float32)})[0][0]
        return v / np.linalg.norm(v)

    @staticmethod
    def _choose(names: list[str], vectors: np.ndarray, v: np.ndarray) -> dict[str, float]:
        logits = 100 * vectors @ v
        prob = np.exp(logits - logits.max())
        prob /= prob.sum()
        out: dict[str, float] = {}
        for name, q in zip(names, prob):
            out[name] = out.get(name, 0.0) + float(q)
        return out

    def scores(self, rgb: np.ndarray) -> dict[str, float]:
        return {k: 0.0 for k in SCENES} | self._choose(self._names, self._text, self._embed(rgb))

    def read(self, rgb: np.ndarray) -> str:
        return self._logic.update(self.scores(rgb))

    def read_with_look(self, rgb: np.ndarray) -> tuple[str, dict[str, Any]]:
        """The scene, and what is surely visible of the person (one picture vector for both)."""
        v = self._embed(rgb)
        scene = self._logic.update({k: 0.0 for k in SCENES} | self._choose(self._names, self._text, v))
        look: dict[str, Any] = {}
        for group, (names, vectors) in self._looks.items():
            probs = self._choose(names, vectors, v)
            best = max(probs, key=probs.get)
            if probs[best] >= LOOK_SURE[group]:
                look[group] = {"yes": True, "no": False}.get(best, best)
        return scene, look


def around_face(rgb: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """The part of a screen picture that belongs to one face: what is further away (chats, other windows) is cut off."""
    h, w = rgb.shape[:2]
    cx, cy, size = (box[0] + box[2]) / 2 * w, (box[1] + box[3]) / 2 * h, max((box[2] - box[0]) * w, (box[3] - box[1]) * h)
    x0, x1 = int(max(0, cx - 2.2 * size)), int(min(w, cx + 2.2 * size))
    y0, y1 = int(max(0, cy - 1.8 * size)), int(min(h, cy + 2.2 * size))
    return rgb[y0:y1, x0:x1]
