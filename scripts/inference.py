#!/usr/bin/env python3
"""Generate images using a trained LoRA adapter.

Usage:
    python scripts/inference.py --base_model stable-diffusion-v1-5/stable-diffusion-v1-5 --lora_path outputs/lora-finetuned --prompt "a naruto character, anime style"
    python scripts/inference.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from diffusers import DiffusionPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base model ID or path (e.g. 'stable-diffusion-v1-5/stable-diffusion-v1-5')",
    )
    parser.add_argument(
        "--lora_path",
        type=str,
        required=True,
        help="Path to trained LoRA weights directory",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Text prompt for image generation",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default=None,
        help="Negative prompt to guide generation away from",
    )
    parser.add_argument("--num_images", type=int, default=1, help="Number of images to generate")
    parser.add_argument("--num_inference_steps", type=int, default=50, help="Denoising steps")
    parser.add_argument("--guidance_scale", type=float, default=7.5, help="Classifier-free guidance scale")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--output_dir", type=str, default="outputs/generated", help="Output directory for images")
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "bf16", "fp32"], help="Model precision")
    parser.add_argument("--lora_scale", type=float, default=1.0, help="LoRA adapter scaling factor")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dtype_map = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
    torch_dtype = dtype_map[args.dtype]

    logger.info(f"Loading base model: {args.base_model}")
    pipeline = DiffusionPipeline.from_pretrained(args.base_model, torch_dtype=torch_dtype)

    logger.info(f"Loading LoRA weights from: {args.lora_path}")
    pipeline.load_lora_weights(args.lora_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipeline = pipeline.to(device)

    generator = None
    if args.seed is not None:
        generator = torch.Generator(device=device).manual_seed(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Generating {args.num_images} image(s) with prompt: '{args.prompt}'")

    for i in range(args.num_images):
        result = pipeline(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
            cross_attention_kwargs={"scale": args.lora_scale},
        )
        image = result.images[0]

        output_path = output_dir / f"generated_{i:04d}.png"
        image.save(output_path)
        logger.info(f"Saved image to {output_path}")

    logger.info("Inference complete!")


if __name__ == "__main__":
    main()
