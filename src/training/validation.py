"""Validation utilities for monitoring training progress.

Generates sample images at regular intervals using the current LoRA weights,
logging results to experiment trackers (TensorBoard, Weights & Biases).
"""

import logging
from contextlib import nullcontext

import numpy as np
import torch
from accelerate import Accelerator
from diffusers import DiffusionPipeline

logger = logging.getLogger(__name__)


def log_validation(
    pipeline: DiffusionPipeline,
    prompt: str,
    num_images: int,
    num_inference_steps: int,
    accelerator: Accelerator,
    epoch: int,
    seed: int | None = None,
    is_final: bool = False,
) -> list:
    """Generate and log validation images.

    Args:
        pipeline: Diffusion pipeline with current LoRA weights.
        prompt: Text prompt for image generation.
        num_images: Number of images to generate.
        num_inference_steps: Denoising steps for generation.
        accelerator: Accelerate instance for device and tracker access.
        epoch: Current training epoch.
        seed: Random seed for reproducible generation.
        is_final: Whether this is the final validation after training.

    Returns:
        List of generated PIL images.
    """
    logger.info(f"Running validation: generating {num_images} images with prompt: '{prompt}'")

    pipeline = pipeline.to(accelerator.device)
    pipeline.set_progress_bar_config(disable=True)

    generator = torch.Generator(device=accelerator.device)
    if seed is not None:
        generator = generator.manual_seed(seed)

    if torch.backends.mps.is_available():
        autocast_ctx = nullcontext()
    else:
        autocast_ctx = torch.autocast(accelerator.device.type)

    images = []
    with autocast_ctx:
        for _ in range(num_images):
            image = pipeline(
                prompt, num_inference_steps=num_inference_steps, generator=generator
            ).images[0]
            images.append(image)

    # Log to trackers
    phase_name = "test" if is_final else "validation"
    for tracker in accelerator.trackers:
        if tracker.name == "tensorboard":
            np_images = np.stack([np.asarray(img) for img in images])
            tracker.writer.add_images(phase_name, np_images, epoch, dataformats="NHWC")
        if tracker.name == "wandb":
            import wandb

            tracker.log(
                {
                    phase_name: [
                        wandb.Image(image, caption=f"{i}: {prompt}")
                        for i, image in enumerate(images)
                    ]
                }
            )

    logger.info(f"Validation complete: {len(images)} images generated")
    return images
