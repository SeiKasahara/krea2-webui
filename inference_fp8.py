import os

# Reduce allocator fragmentation; must be set before torch initializes CUDA.
# expandable_segments is unsupported on Windows (it only warns), so skip it there.
if os.name != "nt":
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# torch.compile's inductor backend needs triton, which is unavailable on Windows. The model
# decorates a few small ops (RMSNorm, rope, the output head) with @torch.compile; disabling
# dynamo makes them run eagerly instead of crashing with TritonMissing. Negligible perf cost.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import click
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from PIL import Image
from safetensors import safe_open

from autoencoder import QwenAutoencoder
from encoder import Qwen3VLConditioner
from inference import checkpoints as _oss_checkpoints, qwen3_vl_4b, single_mmdit_large_wide
from mmdit import SingleStreamDiT
from sampling import prepare, roundup, timesteps

checkpoints = dict(_oss_checkpoints)
# Optional community fp8 finetunes (names withheld). Place the files in models/ as
# community1/community2.safetensors, or point OSS_COMMUNITY1 / OSS_COMMUNITY2 at them.
_COMMUNITY1_DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "community1.safetensors",
)
_community1 = os.environ.get("OSS_COMMUNITY1") or _COMMUNITY1_DEFAULT
checkpoints["community1"] = _community1 if os.path.exists(_community1) else None

_COMMUNITY2_DEFAULT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models",
    "community2.safetensors",
)
_community2 = os.environ.get("OSS_COMMUNITY2") or _COMMUNITY2_DEFAULT
checkpoints["community2"] = _community2 if os.path.exists(_community2) else None

FP8 = torch.float8_e4m3fn
FP8_MAX = torch.finfo(FP8).max  # 448.0

# The autoencoder is fixed (Qwen-Image VAE, f8, 16c); kept as constants so we can build the
# noise latent before the AE is loaded.
COMPRESSION = 8
CHANNELS = 16


class FP8Linear(nn.Module):
    """nn.Linear replacement with fp8 weights and a per-output-channel bf16 scale.

    Weight is dequantized to the activation dtype on each forward (memory-light, not using
    fp8 tensor cores). Buffers are filled in-place during streaming load.
    """

    def __init__(self, in_features: int, out_features: int, has_bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = has_bias
        # Registered as buffers (not plain attrs) so `module.to(device)` moves them and
        # preserves their dtype — required for the webui's per-phase GPU<->CPU shuffling.
        # Only ever move with `.to(device=...)`; never `.to(dtype=...)` (would wreck fp8).
        self.register_buffer("qweight", None)  # float8_e4m3fn [out, in]
        self.register_buffer("scale", None)  # bf16 [out, 1]
        self.register_buffer("bias", None)  # bf16 [out] or None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
        return F.linear(x, weight, self.bias)


def quantize_to_fp8(weight: torch.Tensor):
    """Per-output-channel symmetric fp8 quantization. `weight` is [out, in] on the GPU."""
    w = weight.float()
    amax = w.abs().amax(dim=1, keepdim=True).clamp_(min=1e-8)
    scale = amax / FP8_MAX
    q = (w / scale).clamp_(-FP8_MAX, FP8_MAX).to(FP8)
    return q, scale.to(torch.bfloat16)


def _fp8ify(model: nn.Module, min_dim: int = 256) -> None:
    """Swap large nn.Linear modules for empty FP8Linear shells (filled during load).

    Keeping the threshold at 256 leaves the input patch-embed (`first`, in=64), the output
    head (`last.linear`, out=64) and the 12->1 layer projector in bf16 — the quality-sensitive
    edges of the network — while quantizing the heavy interior (~95% of weights).
    """
    targets = [
        name
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear) and min(m.in_features, m.out_features) >= min_dim
    ]
    for name in targets:
        parent_path, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        lin = getattr(parent, leaf)
        setattr(parent, leaf, FP8Linear(lin.in_features, lin.out_features, lin.bias is not None))


def _set_tensor(module: nn.Module, leaf: str, tensor: torch.Tensor) -> None:
    """Place a real tensor into a module built on the meta device."""
    if leaf in module._parameters:
        module._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
    elif leaf in module._buffers:
        module._buffers[leaf] = tensor
    else:
        setattr(module, leaf, tensor)


def _replace_module(model: nn.Module, path: str, new_module: nn.Module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    parent = model.get_submodule(parent_path) if parent_path else model
    setattr(parent, leaf, new_module)


def _stream_quantize(model: nn.Module, f, device: str) -> None:
    """Fill the pre-marked FP8Linear shells from a streamed checkpoint.

    Handles both source formats transparently, per tensor:
      * bf16 weights (oss_raw / oss_turbo) -> quantized to fp8 per output channel on the fly.
      * raw float8_e4m3fn weights (a plain ComfyUI fp8 cast with no per-tensor scale)
        -> loaded directly with unit scale, avoiding a needless second rounding.
    Keys may carry a `model.diffusion_model.` prefix (stripped here).
    """
    keys = list(f.keys())
    prefix = (
        "model.diffusion_model."
        if any(k.startswith("model.diffusion_model.") for k in keys)
        else ""
    )
    for key in keys:
        module_path, _, leaf = key[len(prefix):].rpartition(".")
        module = model.get_submodule(module_path) if module_path else model
        t = f.get_tensor(key)
        if isinstance(module, FP8Linear):
            if leaf == "weight":
                if t.dtype == FP8:  # already fp8 (unit scale) -> load as-is
                    module.qweight = t.to(device)
                    module.scale = torch.ones(
                        module.out_features, 1, dtype=torch.bfloat16, device=device
                    )
                else:  # bf16 -> quantize per output channel
                    module.qweight, module.scale = quantize_to_fp8(t.to(device))
            else:  # bias
                module.bias = t.to(device=device, dtype=torch.bfloat16)
        else:
            _set_tensor(module, leaf, t.to(device=device, dtype=torch.bfloat16))
        del t


def _load_prequantized_fp8(model: nn.Module, f, keys, device: str) -> None:
    """Load an already-fp8 checkpoint in ComfyUI `scaled_fp8` format.

    Big linears are stored as float8_e4m3fn `weight` + a per-tensor scalar `weight_scale`;
    small layers / norms / biases stay bf16. Keys may carry a `model.diffusion_model.` prefix,
    and `*.comfy_quant` tensors are quant-format markers we ignore. We load the file's fp8
    weights directly (no re-quantization), so it's faster and avoids a second rounding.
    """
    prefix = (
        "model.diffusion_model."
        if any(k.startswith("model.diffusion_model.") for k in keys)
        else ""
    )
    keyset = set(keys)
    for key in keys:
        module_path, _, leaf = key[len(prefix):].rpartition(".")
        if leaf in ("comfy_quant", "weight_scale"):
            continue  # markers / consumed alongside their weight below
        module = model.get_submodule(module_path) if module_path else model
        t = f.get_tensor(key)
        if leaf == "weight" and (key + "_scale") in keyset:
            fp8 = FP8Linear(module.in_features, module.out_features, module.bias is not None)
            fp8.qweight = t.to(device)  # already float8_e4m3fn
            fp8.scale = f.get_tensor(key + "_scale").to(device)  # per-tensor scalar (f32)
            _replace_module(model, module_path, fp8)
        else:
            _set_tensor(module, leaf, t.to(device=device, dtype=torch.bfloat16))
        del t


def load_dit_fp8(ckpt_path: str, config, device: str = "cuda") -> nn.Module:
    """Build the MMDiT on meta and load weights to fp8, auto-detecting the checkpoint format.

    Two formats are supported transparently:
      * bf16 checkpoints (oss_raw / oss_turbo) -> streamed and quantized to fp8 on the fly.
      * ComfyUI scaled_fp8 checkpoints (already fp8 + per-tensor scale) -> loaded directly.
    """
    if ckpt_path is None:
        raise click.ClickException(
            "checkpoint path is unset — set the matching env var or drop the file in models/."
        )

    with torch.device("meta"):
        model = SingleStreamDiT(config)

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        if any(k.endswith(".weight_scale") for k in keys):
            _load_prequantized_fp8(model, f, keys, device)  # ComfyUI scaled_fp8
        else:
            _fp8ify(model)  # mark which linears to quantize
            _stream_quantize(model, f, device)  # bf16 -> fp8 while streaming

    return model.eval().requires_grad_(False)


@torch.no_grad()
def generate(
    prompt, steps, cfg, y1, y2, width, height, num_images, seed, checkpoint, mu
):
    device, dtype = "cuda", torch.bfloat16
    patch = single_mmdit_large_wide.patch
    align = COMPRESSION * patch
    width, height = roundup(width, align, "width"), roundup(height, align, "height")

    n = num_images
    prompts, negatives = [prompt] * n, [""] * n
    use_cfg = cfg > 0

    noise = torch.cat(
        [
            torch.randn(
                1,
                CHANNELS,
                height // COMPRESSION,
                width // COMPRESSION,
                device=device,
                dtype=dtype,
                generator=torch.Generator(device=device).manual_seed(seed + i),
            )
            for i in range(n)
        ],
        dim=0,
    )

    # --- Phase 1: text encoding (encoder on GPU, DiT not yet loaded) ---
    click.echo("[fp8] loading text encoder + encoding prompt ...")
    encoder = (
        Qwen3VLConditioner(
            qwen3_vl_4b.model_id, qwen3_vl_4b.max_length, qwen3_vl_4b.select_layers
        )
        .to(device=device, dtype=dtype)
        .eval()
        .requires_grad_(False)
    )
    txt, txtmask = encoder(prompts)
    x, pos, mask = prepare(noise, txt.shape[1], patch, txtmask)
    if use_cfg:
        untxt, untxtmask = encoder(negatives)
        _, unpos, unmask = prepare(noise, untxt.shape[1], patch, untxtmask)
    del encoder
    torch.cuda.empty_cache()

    # --- Phase 2: load fp8 DiT (~13 GB) and denoise ---
    click.echo("[fp8] streaming + quantizing DiT to fp8 ...")
    dit = load_dit_fp8(checkpoints[checkpoint], single_mmdit_large_wide, device)

    x1 = (256 // align) ** 2
    x2 = (1280 // align) ** 2
    ts = timesteps(x.shape[1], steps, x1, x2, y1=y1, y2=y2, mu=mu)

    click.echo(f"[fp8] denoising ({steps} steps) ...")
    img = x
    for tcurr, tprev in zip(ts[:-1], ts[1:]):
        t = torch.full((len(img),), tcurr, dtype=img.dtype, device=img.device)
        cond = dit(img=img, context=txt, t=t, pos=pos, mask=mask)
        if use_cfg:
            uncond = dit(img=img, context=untxt, t=t, pos=unpos, mask=unmask)
            v = cond + cfg * (cond - uncond)
        else:
            v = cond
        img = img + (tprev - tcurr) * v

    del dit
    torch.cuda.empty_cache()

    # --- Phase 3: decode latent to pixels ---
    click.echo("[fp8] loading autoencoder + decoding ...")
    ae = QwenAutoencoder().to(device=device, dtype=dtype).eval().requires_grad_(False)
    img = rearrange(
        img,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        ph=patch,
        pw=patch,
        h=height // align,
        w=width // align,
    )
    img = ae.decode(img.to(torch.bfloat16))
    img = img.clamp(-1, 1) * 0.5 + 0.5
    img = rearrange(img * 255.0, "b c h w -> b h w c").cpu().byte().numpy()
    return [Image.fromarray(img[i]) for i in range(len(img))]


@click.command(help="Generate images with Krea 2 (K2) using fp8 weights (~16 GB VRAM).")
@click.argument("prompt")
@click.option("--steps", default=28, show_default=True, help="number of denoising steps")
@click.option("--cfg", default=4.5, show_default=True, help="CFG scale (0 disables CFG)")
@click.option("--y1", default=0.5, show_default=True, help="timestep-shift mu at min res")
@click.option("--y2", default=1.15, show_default=True, help="timestep-shift mu at max res")
@click.option("--width", default=1024, show_default=True)
@click.option("--height", default=1024, show_default=True)
@click.option("--num-images", default=1, show_default=True, help="images per prompt")
@click.option("--seed", default=0, show_default=True, help="base seed; image i uses seed + i")
@click.option(
    "--checkpoint",
    envvar="K2_CHECKPOINT",
    default="oss_raw",
    show_default=True,
    type=click.Choice(list(checkpoints)),
)
@click.option("--mu", default=None, type=float, help="pin a constant timestep-shift mu")
@click.option("--output", default="sample", show_default=True, help="output filename prefix")
def main(prompt, steps, cfg, y1, y2, width, height, num_images, seed, checkpoint, mu, output):
    images = generate(
        prompt, steps, cfg, y1, y2, width, height, num_images, seed, checkpoint, mu
    )
    for i, image in enumerate(images):
        out = f"{output}_{i}.png"
        image.save(out)
        click.echo(f"saved {out}")


if __name__ == "__main__":
    main()
