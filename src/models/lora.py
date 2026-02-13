"""Model loading and LoRA adapter injection for diffusion model fine-tuning.

Loads pretrained Stable Diffusion components (VAE, UNet, text encoder, tokenizer,
noise scheduler), freezes base model parameters, and injects trainable LoRA
adapters into UNet attention layers.
"""

import logging
from dataclasses import dataclass
from typing import Any

import torch
from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
from peft import LoraConfig
from transformers import CLIPTextModel, CLIPTokenizer

logger = logging.getLogger(__name__)


@dataclass
class DiffusionComponents:
    """Container for loaded diffusion model components."""

    unet: UNet2DConditionModel
    vae: AutoencoderKL
    text_encoder: CLIPTextModel
    tokenizer: CLIPTokenizer
    noise_scheduler: DDPMScheduler


def load_models(
    pretrained_model_name_or_path: str,
    revision: str | None = None,
    variant: str | None = None,
) -> DiffusionComponents:
    """Load pretrained Stable Diffusion components and freeze base weights.

    Args:
        pretrained_model_name_or_path: HuggingFace model ID or local path.
        revision: Model revision to load.
        variant: Weight variant (e.g., "fp16").

    Returns:
        DiffusionComponents with all models frozen (requires_grad=False).
    """
    logger.info(f"Loading models from '{pretrained_model_name_or_path}'...")

    noise_scheduler = DDPMScheduler.from_pretrained(
        pretrained_model_name_or_path, subfolder="scheduler"
    )
    tokenizer = CLIPTokenizer.from_pretrained(
        pretrained_model_name_or_path, subfolder="tokenizer", revision=revision
    )
    text_encoder = CLIPTextModel.from_pretrained(
        pretrained_model_name_or_path, subfolder="text_encoder", revision=revision
    )
    vae = AutoencoderKL.from_pretrained(
        pretrained_model_name_or_path, subfolder="vae", revision=revision, variant=variant
    )
    unet = UNet2DConditionModel.from_pretrained(
        pretrained_model_name_or_path, subfolder="unet", revision=revision, variant=variant
    )

    # Freeze all base model parameters
    unet.requires_grad_(False)
    vae.requires_grad_(False)
    text_encoder.requires_grad_(False)

    logger.info("All base model parameters frozen")

    return DiffusionComponents(
        unet=unet,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        noise_scheduler=noise_scheduler,
    )


def inject_lora_adapter(
    unet: UNet2DConditionModel,
    rank: int = 4,
    alpha: int = 4,
    target_modules: list[str] | None = None,
    init_weights: str = "gaussian",
) -> LoraConfig:
    """Inject LoRA adapter layers into the UNet's attention projections.

    Args:
        unet: The UNet model to adapt (should have frozen base weights).
        rank: LoRA rank - controls adapter capacity. Typical values: 4-128.
        alpha: LoRA alpha scaling factor, usually set equal to rank.
        target_modules: Attention layers to target. Defaults to Q/K/V/Out projections.
        init_weights: Weight initialization method.

    Returns:
        The LoraConfig used for injection.
    """
    if target_modules is None:
        target_modules = ["to_k", "to_q", "to_v", "to_out.0"]

    lora_config = LoraConfig(
        r=rank,
        lora_alpha=alpha,
        init_lora_weights=init_weights,
        target_modules=target_modules,
    )

    unet.add_adapter(lora_config)

    trainable_params = sum(p.numel() for p in unet.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in unet.parameters())
    logger.info(
        f"LoRA adapter injected: {trainable_params:,} trainable params "
        f"/ {total_params:,} total ({100 * trainable_params / total_params:.2f}%)"
    )

    return lora_config
