"""Ditto (Apache-2.0, Ant Group) on an AMD card: photo + speech -> talking face frames, 12.5 per second.

The motion is worked out at 25 per second, as Ditto was trained, and drawn at half that: the pace of a weak mobile video call,
which the card (21 alone) keeps up with while the language model and the speech recognition use it too.

Uses Ditto's own networks. What is different from upstream:
  * runs on PyTorch/ROCm instead of TensorRT, several frames per batch, half precision
  * no InsightFace (non-commercial licence): the face is found with MediaPipe and refined with LivePortrait's 203 points
  * the settings file is a pickle, so it is read with an unpickler that can only build numpy arrays
"""
from __future__ import annotations

import copy
import pickle
import sys
import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch

from fast import speed_up
from onnx_torch import OnnxTorch

MOTION_FPS, FPS = 25, 12.5
SIZE = (480, 600)              # the picture that is sent to the app, a little larger than it is shown
AUDIO_BATCH = 8                # pieces of 0.2 s: 1.6 s of speech at a time
BATCH = 2                      # one fixed size: every other size would have to be compiled first (minutes)
# On top of Ditto's own emotion, which is subtle: brows (minus = drawn together) and mouth corners, per mood.
MOODS = {"stern": (-14.0, -0.28), "firm": (-8.0, -0.18), "empathy": (6.0, -0.08), "warm": (3.0, 0.35),
         "sad": (9.0, -0.3), "amused": (5.0, 0.85), "relieved": (3.0, 0.5), "surprised": (14.0, 0.05), "worried": (7.0, -0.2)}


def mood_shape(mood: str) -> np.ndarray:
    """A small offset of LivePortrait's expression points: 1 and 2 are the brows, 14 and 20 the mouth corners."""
    brow, smile = MOODS.get(mood, (0.0, 0.0))
    d = np.zeros((21, 3), np.float32)
    if brow > 0:
        d[1, 1] += brow * 0.001
        d[2, 1] -= brow * 0.001
    else:
        d[1, 0] -= brow * 0.001
        d[2, 0] += brow * 0.001
        d[1, 1] += brow * 0.0003
        d[2, 1] -= brow * 0.0003
    d[20, 1] -= smile * 0.01
    d[14, 1] -= smile * 0.02
    d[17, 1] += smile * 0.0065
    d[17, 2] += smile * 0.003
    return d.reshape(1, 63)


EMOTIONS = {"angry": 0, "disgust": 1, "fear": 2, "happy": 3, "neutral": 4, "sad": 5, "surprise": 6, "contempt": 7}


class _ArraysOnly(pickle.Unpickler):
    OK = {("numpy._core.multiarray", "_reconstruct"), ("numpy.core.multiarray", "_reconstruct"),
          ("numpy", "ndarray"), ("numpy", "dtype")}

    def find_class(self, module, name):
        if (module, name) not in self.OK:
            raise pickle.UnpicklingError(f"refused: {module}.{name}")
        return super().find_class(module, name)


class Ditto:
    def __init__(self, code: Path, models: Path, device: str = "cuda", steps: int = 6):
        sys.path.insert(0, str(code))
        import onnxruntime as ort
        from core.atomic_components.audio2motion import Audio2Motion, _cvt_LP_motion_info
        from core.atomic_components.condition_handler import ConditionHandler
        from core.atomic_components.motion_stitch import MotionStitch
        from core.models import modules as m

        self.dev, self.steps = device, steps
        with (models / "ditto_cfg/v0.4_hubert_cfg_pytorch.pkl").open("rb") as f:
            self.cfg = _ArraysOnly(f).load()
        p = models / "ditto_pytorch"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 6
        cpu = dict(sess_options=opts, providers=["CPUExecutionProvider"])
        self.hubert = OnnxTorch(str(p / "aux_models/hubert_streaming_fix_kv.onnx"), device)   # on the processor it took half of real time
        self.lmk203 = ort.InferenceSession(str(p / "aux_models/landmark203.onnx"), **cpu)
        self.task = p / "aux_models/face_landmarker.task"

        def net(cls, name):
            n = cls()
            n.load_model(str(p / "models" / name))
            return n.to(device).eval()

        self.appearance = net(m.AppearanceFeatureExtractor, "appearance_extractor.pth")
        self.motion = net(m.MotionExtractor, "motion_extractor.pth")
        self.stitch = net(m.StitchingNetwork, "stitch_network.pth").to("cpu")
        self.warp = net(m.WarpingNetwork, "warp_network.pth")
        self.decoder = net(m.SPADEDecoder, "decoder.pth")
        speed_up(self.warp), speed_up(self.decoder)
        a2m = self.cfg["audio2motion_cfg"]
        self.a2m = Audio2Motion({"model_path": str(p / a2m["model_path"]), "device": device,
                                 "motion_feat_dim": a2m["motion_feat_dim"], "audio_feat_dim": a2m["audio_feat_dim"],
                                 "seq_frames": a2m["seq_frames"]})
        self.cond = ConditionHandler(**{k: a2m[k] for k in ("use_emo", "use_sc", "use_eye_open", "use_eye_ball", "seq_frames")})
        self._stitch_cls = MotionStitch
        self._to_array = _cvt_LP_motion_info

    # -- the photo ------------------------------------------------------------------------------------------------

    def _mesh(self, rgb: np.ndarray) -> np.ndarray | None:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        with vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_buffer=self.task.read_bytes()), num_faces=1)) as det:
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
        if not res.face_landmarks:
            return None
        return np.array([[q.x, q.y, q.z] for q in res.face_landmarks[0]], np.float32)

    def _points203(self, rgb: np.ndarray, pts: np.ndarray, eyes: np.ndarray, lip: np.ndarray) -> np.ndarray:
        """Crop around `pts` upright, as LivePortrait does, and find its 203 points."""
        uy = lip - eyes
        uy = uy / np.linalg.norm(uy)
        ux = np.array([uy[1], -uy[0]])
        rot = np.stack([ux, uy])
        local = (pts - pts.mean(0)) @ rot.T
        lo, hi = local.min(0), local.max(0)
        size = float((hi - lo).max()) * 1.5
        centre = pts.mean(0) + rot.T @ ((lo + hi) / 2) + uy * (-0.1 * size)
        s = 224 / size
        M = np.zeros((2, 3), np.float32)
        M[:, :2] = rot * s
        M[:, 2] = 112 - M[:, :2] @ centre
        crop = cv2.warpAffine(rgb, M, (224, 224), flags=cv2.INTER_LINEAR)
        inp = (crop.astype(np.float32) / 255).transpose(2, 0, 1)[None]
        out = self.lmk203.run(None, {self.lmk203.get_inputs()[0].name: inp})
        flat = next(o for o in out[::-1] if o.reshape(-1).size == 406)
        inv = cv2.invertAffineTransform(M)
        return flat.reshape(-1, 2) * 224 @ inv[:, :2].T + inv[:, 2]

    @torch.no_grad()
    def set_face(self, rgb: np.ndarray) -> None:
        from core.utils.crop import crop_image
        from core.utils.eye_info import EyeAttrUtilsByMP
        from core.utils.get_mask import get_mask

        h, w = rgb.shape[:2]
        mesh = self._mesh(rgb)
        if mesh is None:
            raise ValueError("no face found in the picture")
        pts = mesh[:, :2] * (w, h)
        eyes = (pts[[33, 133, 362, 263]]).mean(0)
        lmk = self._points203(rgb, pts, eyes, pts[[61, 291]].mean(0))
        for _ in range(2):                                   # refine on its own points
            eyes = (lmk[[0, 6, 12, 18]].mean(0) + lmk[[24, 30, 36, 42]].mean(0)) / 2
            lmk = self._points203(rgb, lmk, eyes, (lmk[48] + lmk[66]) / 2)
        d = self.cfg["default_kwargs"]
        c = crop_image(rgb, lmk, dsize=512, scale=d["crop_scale"], vx_ratio=d["crop_vx_ratio"],
                       vy_ratio=d["crop_vy_ratio"], flag_do_rot=True, pt_crop_flag=False)
        self.crop, self.M = c["img_crop"], c["M_c2o"]
        small = cv2.resize(self.crop, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        t = torch.from_numpy(small.transpose(2, 0, 1)[None]).to(self.dev)
        self.f_s = self.appearance(t).float()
        out = self.motion(t)
        if not isinstance(out, dict):
            out = dict(zip(("pitch", "yaw", "roll", "t", "exp", "scale", "kp"), out))
        info = {k: v.float().cpu().numpy() for k, v in out.items()}
        info["exp"], info["kp"] = info["exp"].reshape(1, -1), info["kp"].reshape(1, -1)
        self.x_s_info = info
        eye = EyeAttrUtilsByMP(self._mesh(self.crop)[None])
        self.source = {"x_s_info_lst": [info], "sc": info["kp"].flatten(), "is_image_flag": True,
                       "eye_open_lst": [eye.LR_open().reshape(-1, 2)], "eye_ball_lst": [eye.LR_ball_move().reshape(-1, 6)]}
        # A phone-shaped picture around the face: the customer sees 384x480, so there is no point drawing megapixels.
        centre = self.M[:2] @ np.array([256, 256, 1.0])
        tall = min(h, w * SIZE[1] / SIZE[0], float(np.linalg.norm(self.M[:2, 0])) * 512 * 1.25)
        scale = SIZE[1] / tall
        x0 = float(np.clip(centre[0] - SIZE[0] / scale / 2, 0, w - SIZE[0] / scale))
        y0 = float(np.clip(centre[1] - SIZE[1] / scale * 0.48, 0, h - tall))
        view = np.array([[scale, 0, -x0 * scale], [0, scale, -y0 * scale], [0, 0, 1]], np.float64)
        rgb = cv2.warpAffine(rgb, view[:2], SIZE, flags=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_REPLICATE)
        self.M = (view @ np.vstack([self.M[:2], [0, 0, 1]])).astype(np.float32)
        w, h = SIZE
        # the part of the picture the face is drawn into, worked out once
        mask = cv2.warpAffine(get_mask(512, 512, 0.9, 0.9)[:, :, 0].astype(np.float32), self.M[:2], (w, h)).clip(0, 1)
        ys, xs = np.where(mask > 0)
        self.box = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
        y0, y1, x0, x1 = self.box
        self.mask = mask[y0:y1, x0:x1, None]
        self.base = rgb
        self.base_part = rgb[y0:y1, x0:x1].astype(np.float32) * (1 - self.mask)
        self.M_part = self.M[:2].copy()
        self.M_part[:, 2] -= (x0, y0)
        self.reset()

    def reset(self) -> None:
        d = self.cfg["default_kwargs"]
        self.cond.setup(self.source, 4, eye_f0_mode=d["eye_f0_mode"], ch_info=copy.deepcopy(d["ch_info"]))
        self.a2m.setup(self.cond.x_s_info_0, overlap_v2=d["overlap_v2"], fix_kp_cond=d["fix_kp_cond"],
                       fix_kp_cond_dim=d["fix_kp_cond_dim"], sampling_timesteps=self.steps, online_mode=False,
                       v_min_max_for_clip=d["v_min_max_for_clip"], smo_k_d=d["smo_k_d"])
        # Upstream builds this with its own loader; give it our stitching network instead.
        s = self._stitch_cls.__new__(self._stitch_cls)
        s.stitch_net = self._run_stitch
        s.setup(N_d=-1, use_d_keys=d["use_d_keys"], relative_d=d["relative_d"], drive_eye=d["drive_eye"],
                delta_eye_arr=d["delta_eye_arr"], delta_eye_open_n=d["delta_eye_open_n"], fade_out_keys=d["fade_out_keys"],
                fade_type=d["fade_type"], flag_stitching=d["flag_stitching"], is_image_flag=True, x_s_info=self.x_s_info,
                d0=None, ch_info=copy.deepcopy(d["ch_info"]), overall_ctrl_info=d["overall_ctrl_info"])
        self.stitcher = s
        self._shape = np.zeros((1, 63), np.float32)

    @torch.no_grad()
    def _run_stitch(self, x_s: np.ndarray, x_d: np.ndarray) -> np.ndarray:
        out = self.stitch(torch.from_numpy(x_s.astype(np.float32)), torch.from_numpy(x_d.astype(np.float32)))
        return out.numpy()

    # -- speech to motion -------------------------------------------------------------------------------------------

    def audio_features(self, wav16: np.ndarray) -> np.ndarray:
        n = int(np.ceil(wav16.size / 640))
        pad = np.concatenate([np.zeros(6480 - 4480, np.float32), wav16, np.zeros(6480, np.float32)])
        wav = torch.from_numpy(pad).to(self.dev)
        chunks = torch.stack([wav[i * 640: i * 640 + 6480] for i in range(0, n, 5)])
        out = []
        for k in range(0, len(chunks), AUDIO_BATCH):
            part = chunks[k: k + AUDIO_BATCH]
            full = torch.cat([part, part[-1:].expand(AUDIO_BATCH - len(part), -1)])
            enc = self.hubert(full)[: len(part)]
            out.append(enc[:, -14:-4].reshape(len(part) * 5, 2, 1024).mean(1))
        return torch.cat(out)[:n].float().cpu().numpy()

    def motions(self, feat: np.ndarray, emotion: int | list[int]) -> Iterator[dict]:
        """Motion for each frame, in clips of 80 (3.2 s), yielded as soon as each clip is final."""
        n, seq, step = len(feat), self.a2m.seq_frames, self.a2m.valid_clip_len
        seqs, sent, start = None, 0, 0
        while sent < n:
            part = feat[start: start + seq]
            if len(part) < seq:
                part = np.concatenate([part, np.repeat(part[-1:] if len(part) else feat[-1:], seq - len(part), 0)])
            c = self.cond(part, start, emo=emotion if isinstance(emotion, int) else emotion)
            seqs = self.a2m(c[None].astype(np.float32), seqs)
            start += step
            ready = n if seqs.shape[1] >= n else seqs.shape[1] - self.a2m.overlap_v2
            for d in self.a2m.cvt_fmt(seqs[:, sent:ready]):
                yield d
            sent = ready

    # -- motion to picture ------------------------------------------------------------------------------------------

    @torch.no_grad()
    def render(self, kps: list[np.ndarray], x_s: np.ndarray) -> np.ndarray:
        b = len(kps)
        ks = torch.from_numpy(x_s.astype(np.float32)).to(self.dev).expand(b, -1, -1)
        kd = torch.from_numpy(np.concatenate(kps).astype(np.float32)).to(self.dev)
        with torch.autocast("cuda", dtype=torch.float16):
            img = self.decoder(self.warp(self.f_s.expand(b, -1, -1, -1, -1), ks, kd))
        return (img.float().clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()

    def compose(self, face: np.ndarray) -> np.ndarray:
        y0, y1, x0, x1 = self.box
        warped = cv2.warpAffine(face, self.M_part, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
        out = self.base.copy()
        out[y0:y1, x0:x1] = (warped * self.mask + self.base_part).clip(0, 255).astype(np.uint8)
        return out

    def poses(self, wav16: np.ndarray, emotion, mood: str = "talk") -> Iterator[np.ndarray]:
        """The face's key points, drawn-frame by drawn-frame (interpolated from the 25 a second the motion has)."""
        feat = self.audio_features(wav16)
        n = int(np.ceil(wav16.size * FPS / 16000))
        have, j = [], 0
        target = mood_shape(mood)
        for d in self.motions(feat, emotion):
            self._shape += (target - self._shape) * 0.18          # an expression takes about half a second to come and go
            _x_s, x_d = self.stitcher(self.x_s_info, d, delta_exp=self._shape.copy())
            have.append(x_d)
            while j < n and j * MOTION_FPS / FPS <= len(have) - 1:
                pos = j * MOTION_FPS / FPS
                k = int(pos)
                nxt = have[min(k + 1, len(have) - 1)]
                yield have[k] * (1 - (pos - k)) + nxt * (pos - k)
                j += 1
        while j < n and have:
            yield have[-1]
            j += 1

    def speak(self, wav16: np.ndarray, emotion: int | list[int] = 4, log: dict | None = None, mood: str = "talk") -> Iterator[np.ndarray]:
        """Faces as the network draws them. compose() puts one into the picture; it only needs the processor, so it can run
        beside the next drawing."""
        started, shown = time.perf_counter(), 0
        x_s = self.stitcher.x_s
        pending: list[np.ndarray] = []

        def draw(batch: list[np.ndarray]) -> Iterator[np.ndarray]:
            full = batch + [batch[-1]] * (BATCH - len(batch))
            yield from self.render(full, x_s)[: len(batch)]

        for pose in self.poses(wav16, emotion, mood):
            pending.append(pose)
            if len(pending) == BATCH:
                for f in draw(pending):
                    if log is not None and not shown:
                        log["first_frame"] = time.perf_counter() - started
                    shown += 1
                    yield f
                pending = []
        if pending:
            for f in draw(pending):
                shown += 1
                yield f
        if log is not None:
            log.update(total=time.perf_counter() - started, frames=shown)
