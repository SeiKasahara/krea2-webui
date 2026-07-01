import os

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
NMKD_DEFAULT = os.environ.get("KREA_UPSCALER") or os.path.join(
    HERE, "models", "8x_NMKD-Superscale_150000_G.pth"
)


class Upscaler:
    def __init__(self, path: str = NMKD_DEFAULT, device: str = "cuda"):
        self.path = path
        self.device = device
        self.model = None
        self.scale = None

    def _ensure(self):
        if self.model is not None:
            return
        if not os.path.isfile(self.path):
            raise FileNotFoundError(
                f"upscaler weights not found: {self.path} — place the .pth in models/ or set "
                "KREA_UPSCALER."
            )
        from spandrel import ModelLoader

        md = ModelLoader().load_from_file(self.path)
        self.model = md.model.eval().to(self.device)
        self.scale = int(md.scale)

    @torch.no_grad()
    def upscale(self, img: Image.Image, *, target_scale=None, tile=192, overlap=16, progress=None):
        """Upscale a PIL image. Runs the model at its native scale (tiled), then optionally
        Lanczos-downscales to `target_scale`x the original for 2x/4x targets."""
        self._ensure()
        img = img.convert("RGB")
        x = (
            torch.from_numpy(np.asarray(img).copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div_(255.0)
        )
        y = self._tiled(x, tile, overlap, progress)  # [1,3,H*s,W*s] on cpu, 0..1
        arr = (y.clamp_(0, 1).mul_(255.0).round_().byte().squeeze(0).permute(1, 2, 0).numpy())
        out = Image.fromarray(arr)
        if target_scale and target_scale < self.scale:
            out = out.resize(
                (img.width * target_scale, img.height * target_scale), Image.LANCZOS
            )
        return out

    def _tiled(self, x, tile, overlap, progress):
        s, (_, _, H, W) = self.scale, x.shape
        out = torch.empty(1, 3, H * s, W * s, dtype=torch.float32)
        ys = list(range(0, H, tile))
        xs = list(range(0, W, tile))
        total = len(ys) * len(xs)
        k = 0
        for yi in ys:
            for xi in xs:
                # input tile padded by `overlap` on each side (clamped to bounds)
                top, left = max(0, yi - overlap), max(0, xi - overlap)
                bot, right = min(H, yi + tile + overlap), min(W, xi + tile + overlap)
                patch = x[:, :, top:bot, left:right].to(self.device)
                o = self.model(patch).clamp(0, 1).float()
                # drop the padded margins, keep the core that maps to this tile
                ct, cl = (yi - top) * s, (xi - left) * s
                h, w = min(tile, H - yi), min(tile, W - xi)
                out[:, :, yi * s:yi * s + h * s, xi * s:xi * s + w * s] = (
                    o[:, :, ct:ct + h * s, cl:cl + w * s].cpu()
                )
                k += 1
                if progress:
                    progress(stage="upscaling", step=k, total=total)
        return out
