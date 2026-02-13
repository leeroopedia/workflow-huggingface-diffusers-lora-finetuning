"""LoRA training loop for diffusion models.

Implements the core training loop: encode images to latents via frozen VAE,
sample noise and timesteps, compute noise prediction loss through the
LoRA-adapted UNet, and update LoRA parameters.
"""

import logging
import math
import os
import shutil

import torch
import torch.nn.functional as F
from accelerate import Accelerator
from diffusers import DDPMScheduler, DiffusionPipeline, StableDiffusionPipeline
from diffusers.optimization import get_scheduler
from diffusers.training_utils import cast_training_params, compute_snr
from diffusers.utils import convert_state_dict_to_diffusers
from peft.utils import get_peft_model_state_dict
from tqdm.auto import tqdm

from src.training.validation import log_validation

logger = logging.getLogger(__name__)


class LoRATrainer:
    """Orchestrates the LoRA fine-tuning loop for diffusion models.

    Manages the training lifecycle including optimizer setup, learning rate
    scheduling, gradient accumulation, checkpointing, validation, and
    final model export.

    Args:
        unet: UNet with LoRA adapter injected.
        vae: Frozen VAE encoder for latent extraction.
        text_encoder: Frozen text encoder for caption embedding.
        noise_scheduler: DDPM noise scheduler.
        train_dataloader: DataLoader yielding pixel_values and input_ids.
        accelerator: HuggingFace Accelerate instance.
        config: Training configuration dictionary.
    """

    def __init__(
        self,
        unet: torch.nn.Module,
        vae: torch.nn.Module,
        text_encoder: torch.nn.Module,
        noise_scheduler: DDPMScheduler,
        train_dataloader: torch.utils.data.DataLoader,
        accelerator: Accelerator,
        config: dict,
    ):
        self.unet = unet
        self.vae = vae
        self.text_encoder = text_encoder
        self.noise_scheduler = noise_scheduler
        self.train_dataloader = train_dataloader
        self.accelerator = accelerator
        self.config = config

        self.weight_dtype = torch.float32
        if accelerator.mixed_precision == "fp16":
            self.weight_dtype = torch.float16
        elif accelerator.mixed_precision == "bf16":
            self.weight_dtype = torch.bfloat16

    def setup_optimizer(self) -> tuple:
        """Initialize the optimizer and learning rate scheduler.

        Returns:
            Tuple of (optimizer, lr_scheduler).
        """
        train_cfg = self.config["training"]
        opt_cfg = self.config["optimizer"]

        lora_params = list(filter(lambda p: p.requires_grad, self.unet.parameters()))

        if train_cfg.get("use_8bit_adam", False):
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        else:
            optimizer_cls = torch.optim.AdamW

        optimizer = optimizer_cls(
            lora_params,
            lr=train_cfg["learning_rate"],
            betas=(opt_cfg["beta1"], opt_cfg["beta2"]),
            weight_decay=opt_cfg["weight_decay"],
            eps=opt_cfg["epsilon"],
        )

        # Compute scheduler steps
        num_warmup = train_cfg["lr_warmup_steps"] * self.accelerator.num_processes
        if train_cfg.get("max_train_steps") is None:
            steps_per_epoch = math.ceil(
                math.ceil(len(self.train_dataloader) / self.accelerator.num_processes)
                / train_cfg["gradient_accumulation_steps"]
            )
            num_training_steps = (
                train_cfg["num_train_epochs"] * steps_per_epoch * self.accelerator.num_processes
            )
        else:
            num_training_steps = train_cfg["max_train_steps"] * self.accelerator.num_processes

        lr_scheduler = get_scheduler(
            train_cfg["lr_scheduler"],
            optimizer=optimizer,
            num_warmup_steps=num_warmup,
            num_training_steps=num_training_steps,
        )

        return optimizer, lr_scheduler

    def train(self) -> None:
        """Execute the full training loop."""
        train_cfg = self.config["training"]
        noise_cfg = self.config["noise"]
        ckpt_cfg = self.config["checkpointing"]
        val_cfg = self.config["validation"]

        optimizer, lr_scheduler = self.setup_optimizer()

        # Move frozen models to device
        self.vae.to(self.accelerator.device, dtype=self.weight_dtype)
        self.text_encoder.to(self.accelerator.device, dtype=self.weight_dtype)

        # Upcast trainable LoRA params to fp32 for mixed precision stability
        if self.accelerator.mixed_precision == "fp16":
            cast_training_params(self.unet, dtype=torch.float32)

        if train_cfg.get("gradient_checkpointing", False):
            self.unet.enable_gradient_checkpointing()

        if train_cfg.get("allow_tf32", False):
            torch.backends.cuda.matmul.allow_tf32 = True

        # Scale learning rate if requested
        if train_cfg.get("scale_lr", False):
            lr = (
                train_cfg["learning_rate"]
                * train_cfg["gradient_accumulation_steps"]
                * train_cfg["train_batch_size"]
                * self.accelerator.num_processes
            )
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

        # Prepare with accelerator
        self.unet, optimizer, self.train_dataloader, lr_scheduler = self.accelerator.prepare(
            self.unet, optimizer, self.train_dataloader, lr_scheduler
        )

        # Compute training steps
        num_update_steps_per_epoch = math.ceil(
            len(self.train_dataloader) / train_cfg["gradient_accumulation_steps"]
        )
        max_train_steps = train_cfg.get("max_train_steps")
        if max_train_steps is None:
            max_train_steps = train_cfg["num_train_epochs"] * num_update_steps_per_epoch
        num_train_epochs = math.ceil(max_train_steps / num_update_steps_per_epoch)

        # Initialize trackers
        if self.accelerator.is_main_process:
            self.accelerator.init_trackers("lora-finetuning", config=self.config)

        total_batch_size = (
            train_cfg["train_batch_size"]
            * self.accelerator.num_processes
            * train_cfg["gradient_accumulation_steps"]
        )
        logger.info("***** Running training *****")
        logger.info(f"  Num epochs = {num_train_epochs}")
        logger.info(f"  Batch size per device = {train_cfg['train_batch_size']}")
        logger.info(f"  Total train batch size (w. accumulation) = {total_batch_size}")
        logger.info(f"  Gradient accumulation steps = {train_cfg['gradient_accumulation_steps']}")
        logger.info(f"  Total optimization steps = {max_train_steps}")

        global_step = 0
        first_epoch = 0

        # Handle checkpoint resumption
        resume_from = ckpt_cfg.get("resume_from")
        if resume_from:
            global_step, first_epoch = self._resume_from_checkpoint(
                resume_from, train_cfg["output_dir"], num_update_steps_per_epoch
            )

        progress_bar = tqdm(
            range(max_train_steps),
            initial=global_step,
            desc="Steps",
            disable=not self.accelerator.is_local_main_process,
        )

        lora_params = list(filter(lambda p: p.requires_grad, self.unet.parameters()))

        for epoch in range(first_epoch, num_train_epochs):
            self.unet.train()
            train_loss = 0.0

            for step, batch in enumerate(self.train_dataloader):
                with self.accelerator.accumulate(self.unet):
                    loss = self._training_step(batch, noise_cfg)

                    avg_loss = self.accelerator.gather(
                        loss.repeat(train_cfg["train_batch_size"])
                    ).mean()
                    train_loss += avg_loss.item() / train_cfg["gradient_accumulation_steps"]

                    self.accelerator.backward(loss)
                    if self.accelerator.sync_gradients:
                        self.accelerator.clip_grad_norm_(lora_params, train_cfg["max_grad_norm"])
                    optimizer.step()
                    lr_scheduler.step()
                    optimizer.zero_grad()

                if self.accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    self.accelerator.log({"train_loss": train_loss}, step=global_step)
                    train_loss = 0.0

                    # Checkpointing
                    if global_step % ckpt_cfg["every_n_steps"] == 0:
                        self._save_checkpoint(
                            global_step,
                            train_cfg["output_dir"],
                            ckpt_cfg.get("total_limit"),
                        )

                logs = {"step_loss": loss.detach().item(), "lr": lr_scheduler.get_last_lr()[0]}
                progress_bar.set_postfix(**logs)

                if global_step >= max_train_steps:
                    break

            # Validation
            if (
                self.accelerator.is_main_process
                and val_cfg.get("prompt")
                and epoch % val_cfg["every_n_epochs"] == 0
            ):
                self._run_validation(epoch, val_cfg)

        # Final save
        self._save_final(train_cfg, val_cfg, num_train_epochs - 1)
        self.accelerator.end_training()

    def _training_step(self, batch: dict, noise_cfg: dict) -> torch.Tensor:
        """Execute a single training step.

        Args:
            batch: Dictionary with pixel_values and input_ids.
            noise_cfg: Noise configuration (prediction_type, noise_offset, snr_gamma).

        Returns:
            Scalar loss tensor.
        """
        # Encode images to latent space
        latents = self.vae.encode(
            batch["pixel_values"].to(dtype=self.weight_dtype)
        ).latent_dist.sample()
        latents = latents * self.vae.config.scaling_factor

        # Sample noise
        noise = torch.randn_like(latents)
        if noise_cfg.get("noise_offset", 0) > 0:
            noise += noise_cfg["noise_offset"] * torch.randn(
                (latents.shape[0], latents.shape[1], 1, 1), device=latents.device
            )

        bsz = latents.shape[0]
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
        ).long()

        # Forward diffusion
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # Text conditioning
        encoder_hidden_states = self.text_encoder(
            batch["input_ids"], return_dict=False
        )[0]

        # Determine prediction target
        prediction_type = noise_cfg.get("prediction_type")
        if prediction_type is not None:
            self.noise_scheduler.register_to_config(prediction_type=prediction_type)

        if self.noise_scheduler.config.prediction_type == "epsilon":
            target = noise
        elif self.noise_scheduler.config.prediction_type == "v_prediction":
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(
                f"Unknown prediction type: {self.noise_scheduler.config.prediction_type}"
            )

        # UNet forward pass
        model_pred = self.unet(noisy_latents, timesteps, encoder_hidden_states, return_dict=False)[0]

        # Compute loss
        snr_gamma = noise_cfg.get("snr_gamma")
        if snr_gamma is None:
            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
        else:
            snr = compute_snr(self.noise_scheduler, timesteps)
            mse_loss_weights = torch.stack(
                [snr, snr_gamma * torch.ones_like(timesteps)], dim=1
            ).min(dim=1)[0]
            if self.noise_scheduler.config.prediction_type == "epsilon":
                mse_loss_weights = mse_loss_weights / snr
            elif self.noise_scheduler.config.prediction_type == "v_prediction":
                mse_loss_weights = mse_loss_weights / (snr + 1)

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="none")
            loss = loss.mean(dim=list(range(1, len(loss.shape)))) * mse_loss_weights
            loss = loss.mean()

        return loss

    def _run_validation(self, epoch: int, val_cfg: dict) -> None:
        """Run validation by generating sample images.

        Args:
            epoch: Current epoch number.
            val_cfg: Validation configuration.
        """
        model_cfg = self.config["model"]
        pipeline = DiffusionPipeline.from_pretrained(
            model_cfg["pretrained_model_name_or_path"],
            unet=self.accelerator.unwrap_model(self.unet),
            revision=model_cfg.get("revision"),
            variant=model_cfg.get("variant"),
            torch_dtype=self.weight_dtype,
        )
        log_validation(
            pipeline=pipeline,
            prompt=val_cfg["prompt"],
            num_images=val_cfg["num_images"],
            num_inference_steps=val_cfg.get("inference_steps", 30),
            accelerator=self.accelerator,
            epoch=epoch,
            seed=self.config["training"].get("seed"),
        )
        del pipeline
        torch.cuda.empty_cache()

    def _save_checkpoint(self, global_step: int, output_dir: str, total_limit: int | None) -> None:
        """Save a training checkpoint.

        Args:
            global_step: Current global step number.
            output_dir: Output directory.
            total_limit: Maximum number of checkpoints to keep.
        """
        if not self.accelerator.is_main_process:
            return

        if total_limit is not None:
            checkpoints = [d for d in os.listdir(output_dir) if d.startswith("checkpoint")]
            checkpoints = sorted(checkpoints, key=lambda x: int(x.split("-")[1]))
            if len(checkpoints) >= total_limit:
                for ckpt in checkpoints[: len(checkpoints) - total_limit + 1]:
                    shutil.rmtree(os.path.join(output_dir, ckpt))

        save_path = os.path.join(output_dir, f"checkpoint-{global_step}")
        self.accelerator.save_state(save_path)
        logger.info(f"Checkpoint saved to {save_path}")

    def _resume_from_checkpoint(
        self, resume_path: str, output_dir: str, steps_per_epoch: int
    ) -> tuple[int, int]:
        """Resume training from a checkpoint.

        Args:
            resume_path: Path to checkpoint or "latest".
            output_dir: Output directory to search for checkpoints.
            steps_per_epoch: Update steps per epoch.

        Returns:
            Tuple of (global_step, first_epoch).
        """
        if resume_path == "latest":
            dirs = [d for d in os.listdir(output_dir) if d.startswith("checkpoint")]
            dirs = sorted(dirs, key=lambda x: int(x.split("-")[1]))
            path = dirs[-1] if dirs else None
        else:
            path = os.path.basename(resume_path)

        if path is None:
            logger.warning("No checkpoint found. Starting fresh.")
            return 0, 0

        self.accelerator.load_state(os.path.join(output_dir, path))
        global_step = int(path.split("-")[1])
        first_epoch = global_step // steps_per_epoch
        logger.info(f"Resumed from checkpoint {path} (step {global_step}, epoch {first_epoch})")
        return global_step, first_epoch

    def _save_final(self, train_cfg: dict, val_cfg: dict, last_epoch: int) -> None:
        """Save final LoRA weights and run final validation.

        Args:
            train_cfg: Training configuration.
            val_cfg: Validation configuration.
            last_epoch: Last completed epoch.
        """
        self.accelerator.wait_for_everyone()
        if not self.accelerator.is_main_process:
            return

        unet = self.unet.to(torch.float32)
        unwrapped_unet = self.accelerator.unwrap_model(unet)
        unet_lora_state_dict = convert_state_dict_to_diffusers(
            get_peft_model_state_dict(unwrapped_unet)
        )

        StableDiffusionPipeline.save_lora_weights(
            save_directory=train_cfg["output_dir"],
            unet_lora_layers=unet_lora_state_dict,
            safe_serialization=True,
        )
        logger.info(f"LoRA weights saved to {train_cfg['output_dir']}")

        # Final validation
        if val_cfg.get("prompt"):
            model_cfg = self.config["model"]
            pipeline = DiffusionPipeline.from_pretrained(
                model_cfg["pretrained_model_name_or_path"],
                revision=model_cfg.get("revision"),
                variant=model_cfg.get("variant"),
                torch_dtype=self.weight_dtype,
            )
            pipeline.load_lora_weights(train_cfg["output_dir"])
            log_validation(
                pipeline=pipeline,
                prompt=val_cfg["prompt"],
                num_images=val_cfg["num_images"],
                num_inference_steps=val_cfg.get("inference_steps", 30),
                accelerator=self.accelerator,
                epoch=last_epoch,
                seed=train_cfg.get("seed"),
                is_final=True,
            )
