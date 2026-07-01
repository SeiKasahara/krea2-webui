
import gc
from collections import OrderedDict

import torch
from einops import rearrange

# Allow TF32 on the Ampere+/Ada tensor cores: speeds up the fp32 matmuls in the VAE and the
# text encoder's rotary/softmax paths at no meaningful quality cost. bf16 ops are unaffected.
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from autoencoder import QwenAutoencoder
from encoder import Qwen3VLConditioner
from inference import qwen3_vl_4b, single_mmdit_large_wide
from inference_fp8 import COMPRESSION, CHANNELS, checkpoints, load_dit_fp8
from sampling import prepare, roundup, timesteps

NAMES = ("encoder", "ae", "dit")


class K2Pipeline:
    def __init__(self, device: str = "cuda", embed_cache: int = 8):
        self.device = device
        self.config = single_mmdit_large_wide
        self.patch = self.config.patch
        self.align = COMPRESSION * self.patch

        # Big modules live on CPU until a phase needs them on the GPU.
        self.encoder = (
            Qwen3VLConditioner(
                qwen3_vl_4b.model_id, qwen3_vl_4b.max_length, qwen3_vl_4b.select_layers
            )
            .to(dtype=torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
        self.ae = (
            QwenAutoencoder().to(dtype=torch.bfloat16).eval().requires_grad_(False)
        )
        self.dit = None  # lazily streamed+quantized per checkpoint
        self.dit_ckpt = None

        self._loc = {"encoder": "cpu", "ae": "cpu", "dit": None}
        self._embeds = OrderedDict()  # (prompt, negative, ckpt) -> cpu tensors
        self._embed_cache = embed_cache

    # --- device placement -------------------------------------------------
    def _to(self, name: str, dev: str):
        module = getattr(self, name)
        if module is None or self._loc.get(name) == dev:
            return
        module.to(dev)
        self._loc[name] = dev
        if dev == "cpu":
            torch.cuda.empty_cache()

    def _gpu_only(self, keep: set):
        """Put exactly `keep` on the GPU, evict the rest to CPU first (to free VRAM)."""
        for name in NAMES:
            if name not in keep:
                self._to(name, "cpu")
        for name in keep:
            self._to(name, self.device)

    def free_gpu(self):
        """Evict every resident module to CPU and clear the cache (e.g. before upscaling,
        which needs the VRAM). The DiT stays in CPU RAM and is moved back on next generate."""
        self._gpu_only(set())
        gc.collect()
        torch.cuda.empty_cache()

    def _ensure_dit(self, checkpoint: str):
        if self.dit_ckpt == checkpoint and self.dit is not None:
            return
        if self.dit is not None:  # free the previously loaded checkpoint
            self.dit = None
            self._loc["dit"] = None
            gc.collect()
            torch.cuda.empty_cache()
        if checkpoint not in checkpoints or checkpoints[checkpoint] is None:
            raise RuntimeError(
                f"checkpoint '{checkpoint}' is unavailable — set its env var "
                "(OSS_RAW / OSS_TURBO / OSS_COMMUNITY1 / OSS_COMMUNITY2) or place the file in models/."
            )
        path = checkpoints[checkpoint]
        # Stream + quantize to fp8 directly onto the GPU.
        self.dit = load_dit_fp8(path, self.config, self.device)
        self.dit_ckpt = checkpoint
        self._loc["dit"] = self.device

    # --- text embeddings (cached) ----------------------------------------
    def _embeddings(self, prompt, negative, use_cfg, progress):
        # Embeddings depend only on the text (the encoder is independent of the DiT
        # checkpoint). A cached entry computed without CFG has no negative embedding, so
        # treat that as a miss when CFG is now requested.
        key = (prompt, negative)
        if key in self._embeds and not (use_cfg and self._embeds[key][2] is None):
            self._embeds.move_to_end(key)
            return self._embeds[key]

        progress(stage="encoding")
        self._gpu_only({"encoder"})
        txt, txtmask = self.encoder([prompt])
        if use_cfg:
            untxt, untxtmask = self.encoder([negative])
        else:
            untxt = untxtmask = None
        # Park on CPU so cached entries don't hold VRAM during denoise.
        entry = tuple(
            None if t is None else t.cpu()
            for t in (txt, txtmask, untxt, untxtmask)
        )
        self._embeds[key] = entry
        if len(self._embeds) > self._embed_cache:
            self._embeds.popitem(last=False)
        return entry

    # --- conversational prompt assistant ---------------------------------
    @torch.no_grad()
    def chat(
        self,
        messages,
        *,
        max_new_tokens=220,
        temperature=0.7,
        top_p=0.9,
        progress=lambda **k: None,
    ):
        """Generate a chat reply with the (already resident) Qwen3-VL text encoder.

        The encoder is a full instruct LLM, so we reuse it as a prompt-crafting assistant
        with no extra VRAM. It runs on the GPU alone (DiT/AE evicted, same as encoding); the
        DiT stays resident on CPU and is just moved back for the next generation.
        """
        progress(stage="thinking")
        self._gpu_only({"encoder"})
        model = self.encoder.qwen
        tok = self.encoder.tokenizer
        # Multimodal messages carry list-form content (image + text blocks); those need the
        # full VL processor. Plain string content stays on the lighter text-only path.
        has_image = any(isinstance(m.get("content"), list) for m in messages)
        if has_image:
            # The VL processor's template expects every message's content to be block-form,
            # so wrap any plain-string content (system / text turns) as a text block.
            templater = self.encoder.mm_processor()
            messages = [
                m if isinstance(m["content"], list)
                else {"role": m["role"], "content": [{"type": "text", "text": m["content"]}]}
                for m in messages
            ]
        else:
            templater = tok
        inputs = templater.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        ).to(model.device)
        gen = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=top_p,
            pad_token_id=tok.eos_token_id,
        )
        new_tokens = gen[:, inputs["input_ids"].shape[1]:]
        reply = templater.batch_decode(new_tokens, skip_special_tokens=True)[0]
        return reply.strip()

    # --- generation -------------------------------------------------------
    @torch.no_grad()
    def generate(
        self,
        *,
        prompt,
        negative_prompt="",
        checkpoint="oss_turbo",
        steps=8,
        cfg=0.0,
        width=1024,
        height=1024,
        num_images=1,
        seed=0,
        mu=None,
        y1=0.5,
        y2=1.15,
        progress=lambda **k: None,
    ):
        dev, dtype = self.device, torch.bfloat16
        width = roundup(width, self.align, "width")
        height = roundup(height, self.align, "height")
        n = num_images
        use_cfg = cfg > 0

        progress(stage="loading model")
        self._ensure_dit(checkpoint)

        txt, txtmask, untxt, untxtmask = self._embeddings(
            prompt, negative_prompt, use_cfg, progress
        )

        # Denoise: DiT alone on the GPU.
        self._gpu_only({"dit"})
        txt = txt.to(dev).repeat(n, 1, 1, 1)
        txtmask = txtmask.to(dev).repeat(n, 1)
        if use_cfg:
            untxt = untxt.to(dev).repeat(n, 1, 1, 1)
            untxtmask = untxtmask.to(dev).repeat(n, 1)

        noise = torch.cat(
            [
                torch.randn(
                    1,
                    CHANNELS,
                    height // COMPRESSION,
                    width // COMPRESSION,
                    device=dev,
                    dtype=dtype,
                    generator=torch.Generator(device=dev).manual_seed(seed + i),
                )
                for i in range(n)
            ],
            dim=0,
        )

        x, pos, mask = prepare(noise, txt.shape[1], self.patch, txtmask)
        if use_cfg:
            _, unpos, unmask = prepare(noise, untxt.shape[1], self.patch, untxtmask)

        x1 = (256 // self.align) ** 2
        x2 = (1280 // self.align) ** 2
        ts = timesteps(x.shape[1], steps, x1, x2, y1=y1, y2=y2, mu=mu)

        img = x
        for i, (tcurr, tprev) in enumerate(zip(ts[:-1], ts[1:])):
            progress(stage="denoising", step=i + 1, total=steps)
            t = torch.full((len(img),), tcurr, dtype=img.dtype, device=dev)
            cond = self.dit(img=img, context=txt, t=t, pos=pos, mask=mask)
            if use_cfg:
                uncond = self.dit(img=img, context=untxt, t=t, pos=unpos, mask=unmask)
                v = cond + cfg * (cond - uncond)
            else:
                v = cond
            img = img + (tprev - tcurr) * v

        # Decode: keep DiT resident if it still fits; offload it on OOM (big images).
        progress(stage="decoding")
        img = rearrange(
            img,
            "b (h w) (c ph pw) -> b c (h ph) (w pw)",
            ph=self.patch,
            pw=self.patch,
            h=height // self.align,
            w=width // self.align,
        )
        pixels = self._decode(img.to(dtype))

        pixels = pixels.clamp(-1, 1) * 0.5 + 0.5
        pixels = (pixels * 255.0).permute(0, 2, 3, 1).cpu().byte().numpy()
        seeds = [seed + i for i in range(n)]
        return pixels, seeds

    def _decode(self, latent):
        try:
            self._to("ae", self.device)
            return self.ae.decode(latent)
        except torch.cuda.OutOfMemoryError:
            self._to("dit", "cpu")
            torch.cuda.empty_cache()
            self._to("ae", self.device)
            return self.ae.decode(latent)
