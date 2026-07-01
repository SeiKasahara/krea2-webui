# Krea 2 (K2) — Local fp8 fork

> **Community fork.** This repository adds an **fp8 + phased-offload runtime** and a
> **self-contained Web UI** so Krea 2 runs locally on a single **16 GB** consumer GPU.
> It is built on top of Krea AI's official [Krea 2](https://www.krea.ai) inference code —
> all model credit belongs to Krea AI. The original project documentation is preserved
> below the fork notes.

---

<p align="center">
<a href="https://docs.krea.ai/api-reference/introduction">API Docs</a> •
<a href="https://huggingface.co/krea/krea-2-raw">Hugging Face (RAW)</a> •
<a href="https://huggingface.co/krea/krea-2-turbo">Hugging Face (TURBO)</a> •
<a href="https://www.krea.ai/blog/krea-2-technical-report">Technical Blog</a>
</p>

<img src="assets/big.png" alt="k2 banner">

<img src="assets/k2.png" alt="k2 banner">

## What this fork adds

The stock `inference.py` needs **~35 GB of VRAM** (26 GB bf16 DiT + Qwen3-VL-4B encoder + VAE)
and will OOM on a laptop GPU. This fork adds fp8 weight-only quantization for the DiT
(~13 GB resident) plus phased CPU↔GPU offload (encode → free encoder → load DiT → denoise →
free DiT → decode), so Krea 2 runs comfortably on **16 GB**.

- **`webui.py` + `webui/index.html`** — a dependency-free local Web UI (Python stdlib
  `http.server`, no web framework) at `http://127.0.0.1:7860`, featuring:
  - **Multiple checkpoints** in one click — two community fp8 finetunes (Community1 / Community2)
    plus the official Turbo / RAW, each with recommended step/CFG/mu presets.
  - A conversational **prompt assistant** that reuses the Qwen3-VL text encoder as a chat +
    vision model (understands an attached reference image) — **no extra VRAM**.
  - A built-in **ESRGAN upscaler** (2× / 4× / 8×, tiled so large images never OOM).
  - Re-roll, random seed, resolution presets, aspect swap, and live progress.
  - A bilingual (中文 / English) interface.
- **`inference_fp8.py`** — the fp8 command-line generator (same flags as the original CLI).
- **`run.bat`** — a double-click launcher for Windows that sets the model paths and starts the UI.

## Requirements

- **GPU:** 16 GB VRAM recommended. Tested on an **RTX 4090 Laptop (16 GB)**; ~32 GB system RAM.
- **Python 3.12+** with [`uv`](https://github.com/astral-sh/uv).
- **Practical resolution ceiling ≈ 1536²** on 16 GB — 1024²–1280² is the sweet spot.
- **Windows note:** `torch.compile` has no Triton on Windows, so the `@torch.compile` ops must
  run eagerly (`TORCHDYNAMO_DISABLE=1`). `webui.py` and `run.bat` set this for you.

## Models

Place the following files in `models/` (or point the matching environment variable at them).
Only the checkpoints you want to use are required.

| Component | File in `models/` | Env override |
|-----------|-------------------|--------------|
| DiT · RAW (official) | `raw.safetensors` | `OSS_RAW` |
| DiT · Turbo (official) | `turbo.safetensors` | `OSS_TURBO` |
| DiT · Community 1 (community fp8) | `community1.safetensors` | `OSS_COMMUNITY1` |
| DiT · Community 2 (community fp8) | `community2.safetensors` | `OSS_COMMUNITY2` |
| Text encoder (Qwen3-VL-4B, fp8) | `qwen3VLInstruct4bHeretic_v10.safetensors` | `KREA_ENCODER` |
| VAE (Krea 2 Real) | `krea2RealVae_v10.safetensors` | `KREA_VAE` |
| Upscaler (NMKD 8×) | `8x_NMKD-Superscale_150000_G.pth` | `KREA_UPSCALER` |

Turbo / RAW come from the official Hugging Face links above. The Community 1 / Community 2 /
encoder / VAE / NMKD files are third-party community models — download them separately and drop
them in `models/` under the file names shown above. `models/`, `outputs/`, and `.venv/` are gitignored.

## Quick start (Web UI)

```bash
uv sync                    # install dependencies
uv run webui.py            # then open http://127.0.0.1:7860
```

On Windows you can simply **double-click `run.bat`** (it wires up the model paths and launches
the server). The pipeline (text encoder + VAE) loads in a background thread, so the page opens
immediately and shows a loading state until the models are ready.

## Command line (fp8)

```bash
# Turbo — few-step, CFG disabled
uv run inference_fp8.py "a fox walking in the snow" \
    --checkpoint oss_turbo --steps 8 --cfg 0 --mu 1.15 --width 1024 --height 1024

# RAW — full sampler with classifier-free guidance
uv run inference_fp8.py "a fox walking in the snow" \
    --checkpoint oss_raw --steps 52 --cfg 3.5
```

`inference_fp8.py` accepts the same options as the original CLI (documented under
[Options](#options) below), plus the community `community1` / `community2` checkpoint choices.

## Responsible use & content safety

This is a local research/hobby tool. By using it you agree to the
[Krea 2 Community License](https://krea.ai/krea-2-licensing) and its Acceptable Use Policy.

- **You are solely responsible for what you generate.** Do not use the model or its outputs for
  unlawful, harmful, deceptive, infringing, or non-consensual purposes.
- **No content filter is bundled.** This local UI ships without moderation. If you deploy it as a
  hosted or public-facing service, you **must** add reasonable content filtering per §4.2 of the
  license — for example an NSFW image classifier (e.g. `Falconsai/nsfw_image_detection`, NudeNet,
  or the CompVis safety checker) or a moderation API (e.g. Hive, Azure AI Content Safety).
- **Disclose AI-generated content** where required by applicable law or platform policy.
- Third-party community checkpoints are downloaded and used at your own discretion and under
  their own terms; they are not provided by or affiliated with this project.
- See the [Safety Guide](docs/safety.md) for more.

## UI

You may use redcraft as community model

<img src="assets/UI.png" alt="UI">

---

# Krea 2 (K2) — original project documentation

Krea 2 - an image generation model from [Krea AI](https://www.krea.ai).

This is the official repository for the open version of Krea 2, an image model trained from scratch focused on creative and stylistic exploration. The repository contains inference code and instructions to run the model.

Krea 2 is the most aesthetic open-source image model available. On quality, Krea 2 is the #1 text-to-image model from an independent lab on Artificial Analysis [\[1\]](https://artificialanalysis.ai/image/leaderboard/text-to-image).

Krea 2 ships as two models. Krea 2 RAW is the base model. It's a pretrained checkpoint with no distillation, so it's diverse and highly malleable, and it's what you should use for fine-tuning, post-training, and LoRA training. Krea 2 Turbo is an 8-step distilled checkpoint built for fast, high-quality text-to-image.

The two models are designed to work together. You train LoRAs on RAW and apply them on Turbo, and the LoRAs trained on RAW will work well on Turbo. **We highly recommend using RAW for training LoRAs and applying them on Turbo for inference.**

## Setup

```bash
uv sync
```

Both [Raw](https://huggingface.co/krea/Krea-2-Raw) and [Turbo](https://huggingface.co/krea/Krea-2-Turbo) safetensor files are available on Hugging Face. After downloading the checkpoints, set the `OSS_RAW` and `OSS_TURBO` environment variables to the paths of the downloaded files.

```bash
export OSS_RAW=...
export OSS_TURBO=...
```

## Usage

The following commands run inference using the two available checkpoints with recommended settings.

> The examples below use the stock `inference.py` (full-precision, ~35 GB VRAM). On a 16 GB GPU,
> substitute `inference_fp8.py` — the flags are identical.

### Raw (`oss_raw`)

The base undistilled model. Use the full sampler with classifier-free guidance:
The model has been trained to generate upto 1k resolution.

```bash
uv run inference.py "a fox walking in the snow" \
    --checkpoint oss_raw --steps 52 --cfg 3.5
```

### Turbo (`oss_turbo`)

Distilled for few-step sampling — run with 8 steps and CFG disabled.
The model can generate images from 1k ~ 2k resolution.

```bash
uv run inference.py "a fox walking in the snow" \
    --checkpoint oss_turbo --steps 8 --cfg 0.0 --mu 1.15 --width 2048 --height 2048
```

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `prompt` (positional) | — | Text prompt to generate from. |
| `--steps` | `28` | Number of denoising steps. |
| `--cfg` | `4.5` | Classifier-free guidance scale (`0` disables CFG). |
| `--y1` | `0.5` | Timestep-shift `mu` at min resolution. |
| `--y2` | `1.15` | Timestep-shift `mu` at max resolution. |
| `--mu` | `None` | Pin a constant timestep-shift `mu`, overriding the resolution-derived value. Recommended `1.15` for `oss_turbo`. |
| `--width` / `--height` | `1024` ~ `2048` | Output resolution; padded up to a multiple of 16 if needed. |
| `--num-images` | `1` | Number of images to generate from the prompt. |
| `--seed` | `0` | Base seed; image *i* uses `seed + i`. |
| `--checkpoint` | `oss_raw` | Checkpoint to load (`oss_raw`, `oss_turbo`). Defaults to `$K2_CHECKPOINT`. |
| `--output` | `sample` | Output filename prefix. |


## Documentation

- [Prompting Guide](docs/prompting.md)
- [Safety Guide](docs/safety.md)

## Inference

You can run our open source models on the following platforms.

- [ComfyUI](https://github.com/comfy-org/comfyui)
- [Fal](https://fal.ai/models/fal-ai/krea-2/turbo)
- [SGLang](https://docs.sglang.io/cookbook/diffusion/Krea/Krea-2)


## Finetuning Krea 2

For finetuning Krea 2, we highly recommend that you **train a LoRA on the Raw model and apply it to the Turbo model** for inference.
We recommend using the following providers and open source tools for finetuning Krea 2.

- [Huggingface Diffusers](https://github.com/huggingface/diffusers)
- [Ostris AI toolkit](https://github.com/ostris/ai-toolkit)
- [Fal](https://fal.ai)
  - [Training](https://fal.ai/models/fal-ai/krea-2-trainer)
  - [Inference](https://fal.ai/models/fal-ai/krea-2/turbo/lora)
- [Kohya (musubi tuner)]( https://github.com/kohya-ss/musubi-tuner)

## FAQ

**Which model I should use?**

Use the **Turbo** model for fast inference with high quality results. The **Raw** model is an undistilled checkpoint without any step / cfg guidance distillation and posttraining. It is a highly finetunable base model that can be used to train LoRAs for the Turbo model as well as posttraining research. In short, **TRAIN on Raw and RUN on Turbo**.

**What license is this model released under?**

Both model weights are under our [community license](https://www.krea.ai/krea-2-licensing) with permissive use. To purchase a commercial license, please contact us at [opensource@krea.ai](mailto:opensource@krea.ai).

## Citation
```
@misc{krea-2-2026,
    author={Sangwu Lee, Erwann Millon, Le Zhuo, Matthew Newton, Andrei Filatov, Abhinay Devarinti, Dazhi Zhong, Avram Djordjevic, Gabriel Menezes, Will Beddow, Titus Ebbecke, Mihai Petrescu, Owen Fahey, Gian Saß, Felix Gil, Victor Perez},
    title={{Krea 2}},
    year={2026},
    howpublished={\url{https://www.krea.ai/blog/krea-2-technical-report}},
}
```
