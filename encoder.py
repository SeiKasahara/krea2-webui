import os
from dataclasses import dataclass

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import (
    AutoConfig,
    AutoTokenizer,
    Qwen2TokenizerFast,
    Qwen3VLForConditionalGeneration,
)

HERE = os.path.dirname(os.path.abspath(__file__))
# Custom "Heretic" Qwen3-VL-4B text encoder (ComfyUI scaled-fp8). Override with KREA_ENCODER;
# falls back to the file shipped in models/.
KREA_ENCODER = os.environ.get("KREA_ENCODER") or os.path.join(
    HERE, "models", "qwen3VLInstruct4bHeretic_v10.safetensors"
)


@dataclass
class TextEncoderConfig:
    model_id: str
    max_length: int = 512
    select_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)


def _set_tensor(model: torch.nn.Module, key: str, tensor: Tensor) -> None:
    """Place a real tensor at a dotted path into a model built on the meta device."""
    module_path, _, leaf = key.rpartition(".")
    module = model.get_submodule(module_path) if module_path else model
    if leaf in module._parameters:
        module._parameters[leaf] = torch.nn.Parameter(tensor, requires_grad=False)
    elif leaf in module._buffers:
        module._buffers[leaf] = tensor
    else:
        setattr(module, leaf, tensor)


def _load_qwen3vl_fp8(model_id: str, weights_path: str) -> Qwen3VLForConditionalGeneration:
    """Build Qwen3-VL on meta and stream local weights into it (no 8GB hub download).

    The checkpoint is ComfyUI `scaled_fp8`: heavy linears are float8_e4m3 `weight` + a scalar
    `weight_scale` (+ a `comfy_quant` marker we ignore); norms/embeddings stay bf16. We
    dequantize each fp8 weight to bf16 (weight * scale) on load — the encoder runs alone on
    the GPU per phase, so bf16 is the simplest correct choice.
    """
    if not os.path.isfile(weights_path):
        raise FileNotFoundError(
            f"encoder weights not found: {weights_path} — place "
            "qwen3VLInstruct4bHeretic_v10.safetensors in models/ or set KREA_ENCODER."
        )

    config = AutoConfig.from_pretrained(model_id)
    with torch.device("meta"):
        model = Qwen3VLForConditionalGeneration._from_config(config)

    with safe_open(weights_path, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        scale_keys = {k for k in keys if k.endswith(".weight_scale")}
        for key in keys:
            if key.endswith(".comfy_quant") or key.endswith(".weight_scale"):
                continue  # quant marker / consumed alongside its weight below
            t = f.get_tensor(key)
            if key.endswith(".weight") and (key + "_scale") in scale_keys:
                scale = f.get_tensor(key + "_scale")
                t = (t.to(torch.float32) * scale.to(torch.float32)).to(torch.bfloat16)
            else:
                t = t.to(torch.bfloat16)
            _set_tensor(model, key, t)

    # lm_head is tied to embed_tokens (not stored in the file); restore the tie.
    model.tie_weights()

    # Rotary inv_freq buffers are non-persistent, so they were never in the checkpoint and
    # remain on meta. Recompute them: the language-model rotary exposes rope_init_fn; the
    # vision rotary uses the standard 1/theta**(...) formula (theta=10000).
    for module in model.modules():
        inv_freq = getattr(module, "inv_freq", None)
        if isinstance(inv_freq, Tensor) and inv_freq.is_meta:
            if hasattr(module, "rope_init_fn"):
                new_inv_freq, module.attention_scaling = module.rope_init_fn(
                    module.config, device="cpu"
                )
                module.original_inv_freq = new_inv_freq
            else:
                dim = 2 * inv_freq.shape[0]
                new_inv_freq = 1.0 / (
                    10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float) / dim)
                )
            module.register_buffer("inv_freq", new_inv_freq, persistent=False)

    return model.eval().requires_grad_(False)


class Qwen3VLConditioner(torch.nn.Module):
    def __init__(
        self,
        version: str,
        max_length: int = 512,
        select_layers: tuple[int, ...] = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35),
        weights_path: str = KREA_ENCODER,
    ):
        super().__init__()
        self.version = version
        self.qwen = _load_qwen3vl_fp8(version, weights_path)
        self.tokenizer = AutoTokenizer.from_pretrained(version, max_length=max_length)
        self.processor = Qwen2TokenizerFast.from_pretrained(
            version, max_length=max_length
        )
        self._mm_processor = None  # lazy AutoProcessor (image+text), only for VL chat
        self.max_length = max_length
        self.select_layers = select_layers
        self.prompt_template_encode_prefix = "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
        self.prompt_template_encode_suffix = "<|im_end|>\n<|im_start|>assistant\n"
        self.prompt_template_encode_start_idx = 34
        self.prompt_template_encode_suffix_start_idx = 5

    def mm_processor(self):
        """Lazily build the full Qwen3-VL processor (image+text) for vision chat.

        Only loaded when the user actually attaches a reference image — text-only chat and
        image encoding don't need it (and it pulls in torchvision via the video processor).
        """
        if self._mm_processor is None:
            from transformers import AutoProcessor

            self._mm_processor = AutoProcessor.from_pretrained(self.version)
        return self._mm_processor

    def forward(self, text: list[str]) -> tuple[Tensor, Tensor]:
        prefix_idx = self.prompt_template_encode_start_idx
        text = [self.prompt_template_encode_prefix + item for item in text]
        suffix_text = [self.prompt_template_encode_suffix] * len(text)
        suffix_inputs = self.processor(text=suffix_text, return_tensors="pt").to(
            self.qwen.device, non_blocking=True
        )
        suffix_ids, suffix_mask = (
            suffix_inputs["input_ids"],
            suffix_inputs["attention_mask"].bool(),
        )

        with torch.no_grad():
            inputs = self.tokenizer(
                text,
                truncation=True,
                return_length=False,
                return_overflowing_tokens=False,
                padding="max_length",
                max_length=self.max_length
                + prefix_idx
                - self.prompt_template_encode_suffix_start_idx,
                return_tensors="pt",
            ).to(self.qwen.device, non_blocking=True)
            input_ids = torch.cat([inputs["input_ids"], suffix_ids], dim=1)
            mask = torch.cat([inputs["attention_mask"].bool(), suffix_mask], dim=1)
            states = self.qwen(
                input_ids=input_ids, attention_mask=mask, output_hidden_states=True
            )

            hiddens = torch.stack(
                [states.hidden_states[i] for i in self.select_layers], dim=2
            )
            hiddens = hiddens[:, prefix_idx:]
            mask = mask[:, prefix_idx:]

            return hiddens, mask
