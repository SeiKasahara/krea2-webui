import os

import torch
from einops import rearrange
from torch import Tensor, nn

HERE = os.path.dirname(os.path.abspath(__file__))
# Custom Krea 2 "Real" VAE finetune (ComfyUI/native Qwen-Image VAE format). Override with
# the KREA_VAE env var; falls back to the file shipped in models/.
KREA_VAE = os.environ.get("KREA_VAE") or os.path.join(
    HERE, "models", "krea2RealVae_v10.safetensors"
)


class QwenAutoencoder(nn.Module):
    """qwen-ae-f8-16c: the Qwen-Image VAE (f8, 16 latent channels).

    Weights come from the local Krea 2 Real VAE finetune. The file is stored in the native
    (ComfyUI / Wan-VAE) key layout, so we remap it to the diffusers `AutoencoderKLQwenImage`
    layout with diffusers' own Wan-VAE converter (an exact 1:1 key match for this VAE) and
    load it into a module built from the published config — no VAE weights are downloaded.
    """

    def __init__(self, vae_path: str = KREA_VAE):
        super().__init__()
        from diffusers import AutoencoderKLQwenImage
        from diffusers.loaders.single_file_utils import convert_wan_vae_to_diffusers
        from safetensors.torch import load_file

        if not os.path.isfile(vae_path):
            raise FileNotFoundError(
                f"VAE weights not found: {vae_path} — place krea2RealVae_v10.safetensors in "
                "models/ or set the KREA_VAE env var."
            )

        # Build the architecture from the published config (tiny, cached) but skip its
        # weights; latents_mean / latents_std come from the config and are preserved.
        config = AutoencoderKLQwenImage.load_config("Qwen/Qwen-Image", subfolder="vae")
        self.ae = AutoencoderKLQwenImage.from_config(config)
        state_dict = convert_wan_vae_to_diffusers(load_file(vae_path))
        self.ae.load_state_dict(state_dict, strict=True, assign=True)

        self.compression = 8
        self.channels = 16
        self.register_buffer("latents_mean", torch.tensor(self.ae.config.latents_mean).view(1, -1, 1, 1, 1))
        self.register_buffer("latents_std", torch.tensor(self.ae.config.latents_std).view(1, -1, 1, 1, 1))

        # Tiled decode keeps peak VRAM bounded for large images, so the pipeline can decode
        # without evicting the DiT (avoids the slow staged-offload path).
        self.ae.enable_tiling()

    def decode(self, x: Tensor) -> Tensor:
        x = rearrange(x, "b c h w -> b c 1 h w")
        x = (x * self.latents_std) + self.latents_mean
        return rearrange(self.ae.decode(x).sample, "b c 1 h w -> b c h w")
