# Third-party software, models and data

Nothing below is included in this repository except where it says so. Models are downloaded separately.

| What | Used for | Licence |
|---|---|---|
| [Qwen3-4B-Instruct](https://huggingface.co/Qwen) (GGUF) through [llama.cpp](https://github.com/ggml-org/llama.cpp) | The agent's language model | Apache-2.0, MIT |
| [whisper.cpp](https://github.com/ggml-org/whisper.cpp) through [pywhispercpp](https://github.com/absadiki/pywhispercpp) 1.5.1, model large-v3-turbo | Speech recognition on the GPU | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper), model small | Speech recognition on the CPU, language check | MIT |
| [Piper](https://github.com/OHF-Voice/piper1-gpl) | Text to speech | GPL-3.0 |
| Piper voice `en_GB-vctk-medium`, speakers p248 and p376 | Indian English voices | [VCTK corpus](https://datashare.ed.ac.uk/handle/10283/3443), University of Edinburgh, CC BY 4.0 |
| Piper voices `hi_IN-pratham`, `hi_IN-priyamvada` | Hindi and Bengali speech | see each voice's model card |
| [Ditto](https://github.com/antgroup/ditto-talkinghead), Ant Group (changed here: runs on PyTorch/ROCm, see `video/engine`) | Talking face | Apache-2.0 |
| [LivePortrait](https://github.com/KwaiVGI/LivePortrait) networks and landmark model, inside Ditto | Face animation | MIT |
| [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Landmarker | Finding the face, camera cues | Apache-2.0 |
| [Stable Diffusion XL base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) | Generated the two agents' faces | CreativeML Open RAIL++-M |
| [customtkinter](https://github.com/TomSchimansky/CustomTkinter), Pillow, PyAV (FFmpeg, x264), sounddevice, webrtcvad, NumPy, pydantic | The app | MIT, HPND, BSD, (L)GPL for FFmpeg and x264 |

Ditto's InsightFace models are **not** used: their licence does not allow commercial use. The face is found with MediaPipe instead.

The agents' faces (`assets/video_rohit.png`, `assets/video_riya.png`) were generated. They are not photographs of anyone.
