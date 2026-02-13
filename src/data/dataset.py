"""Dataset loading, preprocessing, and DataLoader construction for LoRA training.

Handles loading image-caption datasets from HuggingFace Hub or local directories,
applying image transforms (resize, crop, flip, normalize), tokenizing captions,
and constructing PyTorch DataLoaders.
"""

import logging
import os
import random
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from torchvision import transforms
from transformers import CLIPTokenizer

logger = logging.getLogger(__name__)

DATASET_NAME_MAPPING = {
    "lambdalabs/naruto-blip-captions": ("image", "text"),
}


def build_transforms(
    resolution: int,
    center_crop: bool = False,
    random_flip: bool = True,
    interpolation_mode: str = "lanczos",
) -> transforms.Compose:
    """Build image preprocessing transforms for training.

    Args:
        resolution: Target image resolution (both height and width).
        center_crop: If True, use center crop; otherwise use random crop.
        random_flip: If True, apply random horizontal flips.
        interpolation_mode: Interpolation method for resizing.

    Returns:
        Composed torchvision transforms.
    """
    interpolation = getattr(
        transforms.InterpolationMode,
        interpolation_mode.upper(),
        transforms.InterpolationMode.LANCZOS,
    )

    transform_list = [
        transforms.Resize(resolution, interpolation=interpolation),
        transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
    ]

    if random_flip:
        transform_list.append(transforms.RandomHorizontalFlip())

    transform_list.extend([
        transforms.ToTensor(),
        transforms.Normalize([0.5], [0.5]),
    ])

    return transforms.Compose(transform_list)


def load_and_prepare_dataset(
    tokenizer: CLIPTokenizer,
    dataset_name: str | None = None,
    dataset_config_name: str | None = None,
    train_data_dir: str | None = None,
    cache_dir: str | None = None,
    image_column: str = "image",
    caption_column: str = "text",
    resolution: int = 512,
    center_crop: bool = False,
    random_flip: bool = True,
    max_train_samples: int | None = None,
    seed: int | None = None,
) -> "datasets.Dataset":
    """Load and prepare the training dataset with image transforms and tokenization.

    Args:
        tokenizer: CLIP tokenizer for caption encoding.
        dataset_name: HuggingFace dataset name or path.
        dataset_config_name: Dataset configuration name.
        train_data_dir: Local directory with training data.
        cache_dir: Cache directory for downloaded datasets.
        image_column: Dataset column containing images.
        caption_column: Dataset column containing captions.
        resolution: Target image resolution.
        center_crop: Whether to center crop images.
        random_flip: Whether to randomly flip images.
        max_train_samples: Limit training samples for debugging.
        seed: Random seed for sample selection.

    Returns:
        Prepared HuggingFace Dataset with transforms applied.
    """
    if dataset_name is None and train_data_dir is None:
        raise ValueError("Provide either dataset_name or train_data_dir.")

    if dataset_name is not None:
        dataset = load_dataset(
            dataset_name,
            dataset_config_name,
            cache_dir=cache_dir,
            data_dir=train_data_dir,
        )
    else:
        data_files = {"train": os.path.join(train_data_dir, "**")}
        dataset = load_dataset("imagefolder", data_files=data_files, cache_dir=cache_dir)

    column_names = dataset["train"].column_names

    # Resolve column names
    dataset_columns = DATASET_NAME_MAPPING.get(dataset_name, None)
    if image_column not in column_names:
        image_column = dataset_columns[0] if dataset_columns else column_names[0]
    if caption_column not in column_names:
        caption_column = dataset_columns[1] if dataset_columns else column_names[1]

    logger.info(f"Using image_column='{image_column}', caption_column='{caption_column}'")

    train_transforms = build_transforms(resolution, center_crop, random_flip)

    def tokenize_captions(examples: dict[str, Any]) -> torch.Tensor:
        captions = []
        for caption in examples[caption_column]:
            if isinstance(caption, str):
                captions.append(caption)
            elif isinstance(caption, (list, np.ndarray)):
                captions.append(random.choice(caption))
            else:
                raise ValueError(
                    f"Caption column '{caption_column}' should contain strings or lists of strings."
                )
        inputs = tokenizer(
            captions,
            max_length=tokenizer.model_max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return inputs.input_ids

    def preprocess_train(examples: dict[str, Any]) -> dict[str, Any]:
        images = [image.convert("RGB") for image in examples[image_column]]
        examples["pixel_values"] = [train_transforms(image) for image in images]
        examples["input_ids"] = tokenize_captions(examples)
        return examples

    train_dataset = dataset["train"]
    if max_train_samples is not None:
        train_dataset = train_dataset.shuffle(seed=seed).select(range(max_train_samples))

    train_dataset = train_dataset.with_transform(preprocess_train)
    logger.info(f"Training dataset loaded with {len(train_dataset)} samples")

    return train_dataset


def collate_fn(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    """Collate function for the training DataLoader.

    Args:
        examples: List of dataset examples with pixel_values and input_ids.

    Returns:
        Batched dictionary with pixel_values and input_ids tensors.
    """
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    pixel_values = pixel_values.to(memory_format=torch.contiguous_format).float()
    input_ids = torch.stack([example["input_ids"] for example in examples])
    return {"pixel_values": pixel_values, "input_ids": input_ids}
