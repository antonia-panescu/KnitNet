"""Lightning module for RNA inverse design model.

This module implements the training/validation/test logic for the RNA
inverse design architecture, following the hydra-lightning template pattern.
"""

import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric

from src.models.components.pairing_aware_loss import compute_pairing_penalty, pairing_aware_loss
from src.utils.rna_utils import (
    ETERNAFOLD_AVAILABLE,
    RIBONANZA_INPUT_PROTOCOL_VERSION,
    VIENNARNA_AVAILABLE,
    calculate_jaccard_index,
    calculate_relative_mcc,
    calculate_rna_distance,
    calculate_structure_accuracy,
    calculate_structure_mcc,
    decode_sequence,
    predict_structure,
    predict_structures_mixed_batch,
    sequence_recovery,
)
from src.utils.dotbracket import dotbracket_pair_set
from src.utils.precision import finite_or


class RNAInverseDesignModule(LightningModule):
    """LightningModule for RNA inverse design.

    This module handles:
    - Training with cross-entropy loss
    - Validation with structure prediction metrics
    - Test set evaluation
    - Sequence generation

    Args:
        net: The RNA inverse design model
        optimizer: The optimizer to use for training
        scheduler: The learning rate scheduler
        compile: Whether to compile the model with torch.compile
        use_structure_metrics: Whether to compute structure prediction metrics (slow)
        teacher_forcing_ratio: Ratio of teacher forcing during training
        use_pairing_loss: Whether to use pairing-aware loss (penalizes non-canonical pairs)
        pairing_weight: Weight for pairing penalty (λ in L_total = L_CE + λ·L_pairing)
        log_cross_attn_entropy: If True, log val/cross_attn_entropy_frac each val epoch
    """

    def __init__(
        self,
        net: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        compile: bool = False,
        use_structure_metrics: bool = False,  # noqa: E501 — Dictates whether to compute structure prediction metrics
        # teacher_forcing_ratio: float = 1.0,
        use_pairing_loss: bool = True,
        pairing_weight: float = 0.5,
        mcc_threshold: float = 0.8,
        pretrain_weight: float = 0.0,
        generation_temperature: float = 0.1,
        generation_num_steps: int = 20,
        generation_rollout_mode: Optional[str] = None,
        generation_top_k: Optional[int] = None,
        val_fold_back_batches: Optional[int] = 1,
        val_generation_seed: Optional[int] = None,
        val_generation_samples_per_target: int = 1,
        fold_back_fail_closed: bool = False,
        folding_method: str = "vienna",
        warmup_fraction: Optional[float] = None,
        log_cross_attn_entropy: bool = False,
        lr_reference_batch_size: Optional[int] = None,
        lr_scale_rule: str = "sqrt",
    ) -> None:
        """Initialize RNA inverse design module."""
        super().__init__()

        # Save hyperparameters
        self.save_hyperparameters(logger=False, ignore=["net"])

        self.net = net
        if int(val_generation_samples_per_target) < 1:
            raise ValueError("val_generation_samples_per_target must be at least one")

        # Loss function for sequence generation
        self.criterion = torch.nn.CrossEntropyLoss(ignore_index=-100)

        # Training metrics
        self.train_loss = MeanMetric()
        self.train_seq_loss = MeanMetric()
        self.train_perplexity = MeanMetric()
        self.train_accuracy = MeanMetric()
        if use_pairing_loss:
            self.train_pairing_penalty = MeanMetric()

        # Validation metrics
        self.val_loss = MeanMetric()
        self.val_seq_loss = MeanMetric()
        self.val_perplexity = MeanMetric()
        self.val_accuracy = MeanMetric()
        if use_pairing_loss:
            self.val_pairing_penalty = MeanMetric()

        # Structure prediction metrics (optional, slower)
        if use_structure_metrics:
            self.val_f1 = MeanMetric()
            self.val_rna_distance = MeanMetric()
            self.val_seq_recovery = MeanMetric()

        # Test metrics
        self.test_loss = MeanMetric()
        self.test_perplexity = MeanMetric()
        self.test_accuracy = MeanMetric()

        if use_structure_metrics:
            self.test_f1 = MeanMetric()
            self.test_rna_distance = MeanMetric()
            self.test_seq_recovery = MeanMetric()

        # Self-consistency metric: fraction of generated sequences that fold to target structure
        self.val_self_consistency = MeanMetric()
        self.test_self_consistency = MeanMetric()

        # Average MCC and native-relative MCC as torchmetrics. MeanMetric syncs across
        # ranks in compute(), so multi-GPU validation aggregates the full validation set,
        # whereas logging plain floats would report only rank 0's shard under DDP. They are
        # logged in on_{validation,test}_epoch_end (balanced collective).
        self.val_avg_mcc = MeanMetric()
        self.val_avg_relative_mcc = MeanMetric()
        self.test_avg_mcc = MeanMetric()
        self.test_avg_relative_mcc = MeanMetric()
        self.val_exact_pair_rate = MeanMetric()
        self.val_pair_jaccard = MeanMetric()
        self.val_pair_f1 = MeanMetric()
        self.val_fold_back_coverage = MeanMetric()
        self.val_rnss_input_protocol_version = MeanMetric()
        self.test_exact_pair_rate = MeanMetric()
        self.test_pair_jaccard = MeanMetric()
        self.test_pair_f1 = MeanMetric()
        self.test_fold_back_coverage = MeanMetric()
        self.test_rnss_input_protocol_version = MeanMetric()

        # Track average MCC for monitoring (initialized to None)
        self._last_avg_mcc = None
        self._last_avg_relative_mcc = None

        # Best validation metric tracking
        self.val_loss_best = MaxMetric()

        # NaN/Inf tracking for stability monitoring
        self.nan_count = 0
        self.nan_threshold = 10  # Stop training after 10 consecutive NaN batches

        # Cache first val batch for cross-attn entropy logging (Tier 2b)
        self._last_val_batch: Optional[Dict] = None

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Persist the exact graph-featurization contract with every checkpoint."""

        datamodule = getattr(self.trainer, "datamodule", None)
        hparams = getattr(datamodule, "hparams", None)
        if hparams is not None:
            checkpoint["datamodule_hyper_parameters"] = dict(hparams)

    def _graph_denoiser_generation_kwargs(self) -> Dict[str, Any]:
        """Optional sampling contract shared by val, test, and prediction.

        ``None`` keeps the call identical to versions of the model that predate this
        option. A non-null value is passed only to the time-conditioned GraphDenoiser
        API. MDLM decoder and autoregressive models do not accept ``rollout_mode``.
        """

        rollout_mode = self.hparams.generation_rollout_mode
        is_graph_denoiser = (
            hasattr(self.net, "denoiser")
            and hasattr(self.net, "noise")
            and not hasattr(self.net, "decoder")
        )
        if not is_graph_denoiser:
            return {}
        kwargs: Dict[str, Any] = {}
        if rollout_mode is not None:
            kwargs["rollout_mode"] = str(rollout_mode)
        if self.hparams.generation_top_k is not None:
            kwargs["top_k"] = int(self.hparams.generation_top_k)
        return kwargs

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass through the model.

        Args:
            batch: Dictionary containing graph data and sequences

        Returns:
            Model outputs
        """
        # Check model type
        # if hasattr(self.net, 'd3pm'):
        # D3PM Diffusion model interface
        #    return self.net(
        #        x=batch['node_features'],
        #        edge_index=batch['edge_index'],
        #        batch=batch.get('batch'),
        #        edge_attr=batch.get('edge_attr'),
        #        #seq=batch.get('seq_out'),
        #        seq=batch.get('seq'),  # Use seq for diffusion
        #        seq_mask=batch.get('seq_mask'),
        #    )
        if (
            hasattr(self.net, "decoder")
            or hasattr(self.net, "sampler")
            or hasattr(self.net, "denoiser")
        ):
            # MDLM / graph-denoiser / AR model interface
            model_kwargs = dict(
                x=batch["node_features"],
                edge_index=batch["edge_index"],
                batch=batch.get("batch"),
                edge_attr=batch.get("edge_attr"),
                seq=batch.get("seq"),  # Use seq for MDLM
                seq_mask=batch.get("seq_mask"),
                structures=batch.get("structures"),  # For Struct2SeQ encoder
                structural_units_batch=batch.get(
                    "structural_units_batch"
                ),  # Precomputed motif cache
            )
            if getattr(self.net, "uses_precomputed_pair_metadata", False):
                model_kwargs.update(
                    pair_partner_index=batch.get("pair_partner_index"),
                    pair_leader_mask=batch.get("pair_leader_mask"),
                )
            if getattr(self.net, "h101r_stage2_architecture", False):
                model_kwargs.update(
                    positive_sequences=batch.get("positive_sequences"),
                    positive_set_mask=batch.get("positive_set_mask"),
                    negative_seq=batch.get("negative_seq"),
                    ranking_available=batch.get("ranking_available"),
                )
            return self.net(**model_kwargs)
        # else:
        # Autoregressive model interface
        #    return self.net(
        #       x=batch['node_features'],
        #        edge_index=batch['edge_index'],
        #        batch=batch.get('batch'),
        #        edge_attr=batch.get('edge_attr'),
        #        seq_in=batch.get('seq_in'),
        #    )

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        structures: Optional[List[str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute loss for inverse design task.

        Args:
            outputs: Model outputs from forward pass
            targets: Target sequence tokens [batch_size, seq_len]
            mask: Optional mask for valid positions [batch_size, seq_len]
            structures: List of dot-bracket structure strings (for pairing-aware loss)

        Returns:
            total_loss: Combined loss
            loss_dict: Dictionary with individual loss components
        """
        loss_dict = {}

        # Check if using diffusion/MDLM model (has 'loss' key)
        if "loss" in outputs:
            # Diffusion/MDLM model already computed loss
            model_loss = outputs["loss"]

            # Check for NaN/Inf and print debug info instead of silently replacing
            if torch.isnan(model_loss) or torch.isinf(model_loss):
                print(f"WARNING: Loss is NaN/Inf! Value: {model_loss.item()}")
                if "logits" in outputs:
                    logits = outputs["logits"]
                    lo, hi = logits.min().item(), logits.max().item()
                    mn = logits.mean().item()
                    has_nan = torch.isnan(logits).any().item()
                    has_inf = torch.isinf(logits).any().item()
                    print(
                        f"  Logits stats: min={lo:.4f}, max={hi:.4f}, "
                        f"mean={mn:.4f}, has_nan={has_nan}, has_inf={has_inf}"
                    )
                # Non-finite loss is handled by the training_step bad-batch skip (the right
                # mechanism); we keep the diagnostic above and do not silently replace it.

            # Architecture-specific denoisers may add a direct pair/unit term
            # to ``loss`` while retaining the checkpoint-native nucleotide
            # MDLM term as ``seq_loss`` for cross-run comparability.
            loss_dict["seq_loss"] = outputs.get("seq_loss", model_loss)

            # Add pairing-aware loss if enabled and logits are available
            # Pairing loss applies to logits for masked tokens (MDLM) or all tokens (diffusion)
            if self.hparams.use_pairing_loss and "logits" in outputs and structures is not None:
                logits = outputs["logits"]

                # For MDLM: only apply pairing loss to masked positions
                # For diffusion: apply to all positions
                mask_positions = outputs.get("mask_positions", None)  # MDLM provides this
                pairing_penalty = compute_pairing_penalty(
                    logits=logits,
                    structures=structures,
                    pairing_weight=self.hparams.pairing_weight,
                    mask_positions=mask_positions,  # None for diffusion, tensor for MDLM
                )

                # Sanitize pairing penalty
                if torch.isnan(pairing_penalty) or torch.isinf(pairing_penalty):
                    pairing_penalty = torch.tensor(
                        0.0, device=model_loss.device, requires_grad=True
                    )

                # Total loss = model loss + pairing penalty
                total_loss = model_loss + pairing_penalty
                loss_dict["pairing_penalty"] = pairing_penalty
            else:
                total_loss = model_loss

            # Compute perplexity from logits if available
            # For diffusion models, we compute perplexity from entropy of predicted distribution
            # rather than using targets (which may contain -100 padding tokens)
            if "logits" in outputs:
                logits = outputs["logits"]
                with torch.no_grad():
                    # Compute perplexity as exp(entropy) of predicted distribution
                    # This avoids needing valid target indices
                    log_probs = torch.log_softmax(logits, dim=-1)
                    probs = torch.softmax(logits, dim=-1)
                    entropy = -(probs * log_probs).sum(dim=-1)  # [batch_size, seq_len]
                    # entropy is bounded in [0, log V] (V~8), so exp() cannot overflow under
                    # bf16/fp32 -- no clamps needed; finite_or is the cheap last-resort guard.
                    if mask is not None:
                        valid_mask = mask.float()  # True for valid positions (from datamodule)
                        num_valid = valid_mask.sum()
                        if num_valid > 0:
                            mean_entropy = (entropy * valid_mask).sum() / num_valid
                            perplexity = torch.exp(mean_entropy)
                        else:
                            perplexity = torch.tensor(1.0, device=logits.device)
                    else:
                        perplexity = torch.exp(entropy.mean())
                    loss_dict["perplexity"] = finite_or(perplexity, 1.0)
            else:
                # Fallback: perplexity ~ exp(loss) (shouldn't happen for diffusion).
                loss_dict["perplexity"] = finite_or(torch.exp(total_loss), 1.0)
        else:
            # Autoregressive model: compute cross-entropy loss
            logits = outputs["logits"]  # [batch_size, seq_len, vocab_size]
            batch_size, seq_len, vocab_size = logits.shape

            # Use pairing-aware loss if enabled and structures are available
            if self.hparams.use_pairing_loss and structures is not None:
                total_loss, pairing_loss_dict = pairing_aware_loss(
                    logits=logits,
                    targets=targets,
                    structures=structures,
                    criterion=self.criterion,
                    mask=mask,
                    pairing_weight=self.hparams.pairing_weight,
                )

                # Non-finite loss is handled by the training_step bad-batch skip (a 1e6
                # replacement would backprop a huge gradient -- worse than skipping).

                # Update loss_dict with pairing-aware loss components
                loss_dict["seq_loss"] = pairing_loss_dict["ce_loss"]
                loss_dict["pairing_penalty"] = pairing_loss_dict["pairing_penalty"]
                loss_dict["total_loss"] = total_loss
            else:
                # Standard cross-entropy loss (original implementation)
                logits_flat = logits.reshape(-1, vocab_size)
                targets_flat = targets.reshape(-1)

                # Apply mask if provided
                if mask is not None:
                    mask_flat = mask.reshape(-1)
                    targets_flat = targets_flat.masked_fill(~mask_flat, -100)

                seq_loss = self.criterion(logits_flat, targets_flat)

                # Non-finite loss is handled by the training_step bad-batch skip.

                loss_dict["seq_loss"] = seq_loss
                total_loss = seq_loss

            # Compute perplexity (entropy/CE bounded -> exp safe; finite_or as last guard)
            with torch.no_grad():
                loss_dict["perplexity"] = finite_or(torch.exp(seq_loss), 1.0)

        return total_loss, loss_dict

    def model_step(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """Perform a single model step.

        Args:
            batch: Batch of data containing graphs and sequences

        Returns:
            loss: Total loss
            metrics: Dictionary of metrics for logging
        """
        # Forward pass
        outputs = self.forward(batch)

        # Compute loss
        targets = batch["seq"]
        mask = batch.get("seq_mask")
        structures = batch.get("structures")  # List[str] of dot-bracket strings
        loss, loss_dict = self.compute_loss(outputs, targets, mask, structures)

        # Compute accuracy
        with torch.no_grad():
            logits = outputs["logits"]
            preds = torch.argmax(logits, dim=-1)

            # Get mask positions if available (MDLM provides this)
            mask_positions = outputs.get("mask_positions")

            if mask_positions is not None:
                # For MDLM: only compute accuracy on masked positions
                # mask_positions is [batch_size, seq_len] boolean tensor
                masked_valid = mask_positions & (targets != -100)  # Exclude padding

                if mask is not None:
                    # Also respect provided mask if available
                    masked_valid = masked_valid & mask

                if masked_valid.sum() > 0:
                    correct = (preds == targets) & masked_valid
                    accuracy = correct.sum().float() / masked_valid.sum().float()
                else:
                    accuracy = torch.tensor(0.0, device=logits.device)
            else:
                # Fallback for non-MDLM models: compute accuracy on all valid positions
                valid_mask = targets != -100

                if mask is not None:
                    valid_mask = valid_mask & mask

                if valid_mask.sum() > 0:
                    correct = (preds == targets) & valid_mask
                    accuracy = correct.sum().float() / valid_mask.sum().float()
                else:
                    accuracy = torch.tensor(0.0, device=logits.device)

            loss_dict["accuracy"] = accuracy

        # Include model outputs for collapse monitoring (MDLM specific)
        loss_dict["logits"] = outputs.get("logits")
        loss_dict["mask_positions"] = outputs.get("mask_positions")
        if "entropy_loss" in outputs:
            loss_dict["entropy_loss"] = outputs["entropy_loss"]
        if "ce_loss" in outputs:
            loss_dict["ce_loss"] = outputs["ce_loss"]
        for key in (
            "repair_nll",
            "set_nll",
            "objective_nll",
            "ranking_loss",
            "ranking_margin",
            "ranking_coverage",
            "mean_positive_set_size",
            "pair_token_loss",
            "valid_pair_tokens",
            "invalid_pair_tokens",
            "supervised_pair_tokens",
            "unit_loss",
            "singleton_unit_loss",
            "pair_unit_loss",
            "masked_units",
        ):
            if key in outputs:
                loss_dict[key] = outputs[key]

        # Forward encoder/decoder mask-sync debug metrics
        for key in ("debug/enc_masked_frac", "debug/enc_unmasked_frac"):
            if key in outputs:
                loss_dict[key] = outputs[key]

        return loss, loss_dict

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """Training step.

        Args:
            batch: Batch of training data
            batch_idx: Index of the batch

        Returns:
            Loss tensor for backpropagation
        """
        loss, metrics = self.model_step(batch)

        # Enhanced NaN/Inf detection BEFORE sanitization
        if torch.isnan(loss) or torch.isinf(loss):
            self.nan_count += 1

            # Log detailed warning
            print(f"\n[WARNING] NaN/Inf detected at global step {self.global_step}")
            print(f"  Batch index: {batch_idx}")
            print(f"  Loss value: {loss.item() if loss.numel() == 1 else 'multi-element tensor'}")
            print(f"  Consecutive NaN count: {self.nan_count}")

            # Save debug information
            debug_info = {
                "global_step": self.global_step,
                "batch_idx": batch_idx,
                "loss": loss.item() if loss.numel() == 1 else loss.detach().cpu(),
                "metrics": {
                    k: v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
                    for k, v in metrics.items()
                },
                "learning_rate": self.trainer.optimizers[0].param_groups[0]["lr"],
            }
            debug_path = str(
                Path(self.trainer.default_root_dir) / f"nan_debug_step_{self.global_step}.pt"
            )
            torch.save(debug_info, debug_path)
            print(f"  Debug info saved to: {debug_path}")

            # Check if threshold exceeded
            if self.nan_count >= self.nan_threshold:
                raise RuntimeError(
                    f"Training unstable: {self.nan_count} consecutive NaN/Inf batches detected. "
                    f"Stopping training. Check nan_debug_*.pt files for details."
                )

            print("  Skipping batch and continuing...\n")
            # Return None to skip this batch (Lightning will handle it)
            return None
        else:
            # Reset NaN counter on valid loss
            self.nan_count = 0

        # Sanitize metrics: replace NaN/Inf with safe values before logging
        def sanitize_metric(value):
            """Replace NaN/Inf with safe finite values."""
            if isinstance(value, torch.Tensor):
                if torch.isnan(value) or torch.isinf(value):
                    return torch.tensor(0.0, device=value.device)
                return value
            elif isinstance(value, (float, int)):
                import math

                if math.isnan(value) or math.isinf(value):
                    return 0.0
                return value
            return value

        # Update and log metrics (with sanitization)
        loss = sanitize_metric(loss)
        metrics["seq_loss"] = sanitize_metric(metrics["seq_loss"])
        metrics["perplexity"] = sanitize_metric(metrics.get("perplexity", torch.tensor(1.0)))

        # Get batch size to suppress Lightning warnings
        batch_size = (
            batch.get("seq", batch.get("node_features", torch.empty(0))).size(0)
            if isinstance(batch, dict)
            else None
        )

        self.train_loss(loss)
        self.train_seq_loss(metrics["seq_loss"])
        self.train_perplexity(metrics["perplexity"])

        # Log metrics both on_step (for frequent WandB updates) and on_epoch (for final values)
        self.log(
            "train/loss",
            self.train_loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "train/seq_loss",
            self.train_seq_loss,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "train/perplexity",
            self.train_perplexity,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
        )

        # Log learning rate (both on_step and on_epoch for tracking scheduler)
        if self.trainer.optimizers:
            lr = self.trainer.optimizers[0].param_groups[0]["lr"]
            self.log(
                "train/learning_rate",
                lr,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        # Log training accuracy
        if "accuracy" in metrics:
            accuracy = sanitize_metric(metrics["accuracy"])
            self.train_accuracy(accuracy)
            self.log(
                "train/accuracy",
                self.train_accuracy,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        # Log pairing penalty if using pairing-aware loss
        if self.hparams.use_pairing_loss and "pairing_penalty" in metrics:
            pairing_penalty = sanitize_metric(metrics["pairing_penalty"])
            self.train_pairing_penalty(pairing_penalty)
            self.log(
                "train/pairing_penalty",
                self.train_pairing_penalty,
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        if "pair_token_loss" in metrics:
            self.log(
                "train/pair_token_loss",
                sanitize_metric(metrics["pair_token_loss"]),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        if "repair_nll" in metrics:
            self.log(
                "train/repair_nll",
                sanitize_metric(metrics["repair_nll"]),
                on_step=True,
                on_epoch=True,
                batch_size=batch_size,
            )

        for key in (
            "set_nll",
            "objective_nll",
            "ranking_loss",
            "ranking_margin",
            "ranking_coverage",
            "mean_positive_set_size",
        ):
            if key in metrics:
                self.log(
                    f"train/{key}",
                    sanitize_metric(metrics[key]),
                    on_step=True,
                    on_epoch=True,
                    batch_size=batch_size,
                )

        for key in (
            "elbo_weight_clamped_frac",
            "valid_pair_tokens",
            "invalid_pair_tokens",
            "supervised_pair_tokens",
            "unit_loss",
            "singleton_unit_loss",
            "pair_unit_loss",
            "masked_units",
        ):
            if key in metrics:
                self.log(
                    f"train/{key}",
                    sanitize_metric(metrics[key]),
                    on_step=True,
                    on_epoch=True,
                    batch_size=batch_size,
                )

        # Log encoder/decoder mask-sync sanity checks (from MDLM forward)
        if "debug/enc_masked_frac" in metrics:
            self.log(
                "debug/enc_masked_frac",
                metrics["debug/enc_masked_frac"],
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )
            self.log(
                "debug/enc_unmasked_frac",
                metrics["debug/enc_unmasked_frac"],
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

        # Log collapse monitoring metrics for MDLM models (every 100 steps)
        if batch_idx % 100 == 0 and "logits" in metrics:
            self._log_collapse_metrics(metrics, batch_size, targets=batch["seq"])

        return loss

    def on_before_optimizer_step(self, optimizer) -> None:
        """Log the established gradient norm after accumulation and unscaling."""

        del optimizer
        if self.global_step % 100 != 0:
            return
        squared_norm = 0.0
        for parameter in self.net.parameters():
            if parameter.grad is not None:
                squared_norm += float(parameter.grad.detach().norm(2).item()) ** 2
        self.log(
            "train/grad_norm",
            squared_norm**0.5,
            on_step=True,
            on_epoch=False,
            logger=True,
        )

    def _log_collapse_metrics(
        self,
        metrics: Dict[str, Any],
        batch_size: Optional[int] = None,
        targets: Optional[torch.Tensor] = None,
    ) -> None:
        """Log metrics to detect model collapse early.

        Monitors:
        - Average entropy: Should stay in [0.8, 1.8] for RNA (4 nucleotides)
        - Token frequencies: Each should be ~15-35% (balanced)
        - Average confidence: Should be <0.9 early in training

        Args:
            metrics: Dictionary of metrics from model_step
            batch_size: Batch size for logging
        """
        with torch.no_grad():
            logits = metrics.get("logits")
            if logits is None:
                return

            # Get mask positions if available (for MDLM)
            mask_positions = metrics.get("mask_positions")

            # Compute probabilities
            probs = torch.softmax(logits, dim=-1)
            log_probs = torch.log_softmax(logits, dim=-1)

            # 1. Average entropy
            entropy = -(probs * log_probs).sum(dim=-1)  # [batch, seq_len]
            if mask_positions is not None:
                # Only consider masked positions for MDLM
                masked_entropy = entropy[mask_positions]
                if masked_entropy.numel() > 0:
                    avg_entropy = masked_entropy.mean()
                else:
                    avg_entropy = entropy.mean()
            else:
                avg_entropy = entropy.mean()
            self.log(
                "train/avg_entropy",
                avg_entropy,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

            # 2. Reconstructed-sequence token frequencies
            # At unmasked positions: use ground-truth (SUBS forces delta there)
            # At masked positions: use 4-way argmax (exclude MASK token)
            vocab_size = logits.size(-1)
            mask_idx = vocab_size - 1

            if mask_positions is not None and targets is not None:
                pred_4way = logits[:, :, :4].argmax(dim=-1)  # [batch, seq_len]
                recon_seq = targets.clone()  # start from ground-truth
                recon_seq[mask_positions] = pred_4way[mask_positions]  # overlay predictions

                # Exclude padding from frequency computation
                valid = targets != -100
                n_valid = valid.float().sum()

                if n_valid > 0:
                    for nuc_idx, nuc_name in enumerate(["A", "C", "G", "U"]):
                        freq = ((recon_seq == nuc_idx) & valid).float().sum() / n_valid
                        self.log(
                            f"train/pred_freq_{nuc_name}",
                            freq,
                            on_step=True,
                            on_epoch=False,
                            batch_size=batch_size,
                        )

                # 2b. Lightweight NSR: 4-way accuracy at masked positions only
                masked_valid = mask_positions & valid
                n_masked_valid = masked_valid.float().sum()
                if n_masked_valid > 0:
                    nsr = ((pred_4way == targets) & masked_valid).float().sum() / n_masked_valid
                    self.log(
                        "train/nsr_4way",
                        nsr,
                        on_step=True,
                        on_epoch=False,
                        batch_size=batch_size,
                    )
            else:
                # Fallback for non-MDLM or missing targets: 4-way argmax over all positions
                pred_4way = logits[:, :, :4].argmax(dim=-1)
                n_total = float(pred_4way.numel())
                if n_total > 0:
                    for nuc_idx, nuc_name in enumerate(["A", "C", "G", "U"]):
                        freq = (pred_4way == nuc_idx).float().sum() / n_total
                        self.log(
                            f"train/pred_freq_{nuc_name}",
                            freq,
                            on_step=True,
                            on_epoch=False,
                            batch_size=batch_size,
                        )

            # Masked-position diagnostics.
            if mask_positions is not None and mask_positions.any():
                n_masked = mask_positions.sum().float()

                # (1) train/dec_mask_rate: masked fraction of VALID positions
                # (exclude padding to avoid dilution from variable-length batches)
                if targets is not None:
                    valid_positions = targets != -100
                    n_valid = valid_positions.float().sum()
                    if n_valid > 0:
                        dec_mask_rate = mask_positions.float().sum() / n_valid
                    else:
                        dec_mask_rate = mask_positions.float().mean()
                else:
                    dec_mask_rate = mask_positions.float().mean()
                self.log(
                    "train/dec_mask_rate",
                    dec_mask_rate,
                    on_step=True,
                    on_epoch=False,
                    batch_size=batch_size,
                )

                masked_logits = logits[mask_positions]  # [N_masked, 5]
                pred_5way = masked_logits.argmax(dim=-1)

                # (2) train/pred_freq_MASK_masked: 5-way argmax = MASK?
                self.log(
                    "train/pred_freq_MASK_masked",
                    (pred_5way == mask_idx).float().sum() / n_masked,
                    on_step=True,
                    on_epoch=False,
                    batch_size=batch_size,
                )

                # (3) train/pred_freq_U_masked: 4-way argmax (nucleotides only) = U?
                pred_4way = masked_logits[:, :4].argmax(dim=-1)
                self.log(
                    "train/pred_freq_U_masked",
                    (pred_4way == 3).float().sum() / n_masked,
                    on_step=True,
                    on_epoch=False,
                    batch_size=batch_size,
                )

                # Bonus: all 4 nucleotide freqs from 4-way argmax
                for nuc_idx, nuc_name in enumerate(["A", "C", "G", "U"]):
                    self.log(
                        f"train/pred_freq_{nuc_name}_masked_4way",
                        (pred_4way == nuc_idx).float().sum() / n_masked,
                        on_step=True,
                        on_epoch=False,
                        batch_size=batch_size,
                    )

                # (4) data/true_freq_U_masked: ground-truth U rate at masked positions
                if targets is not None:
                    mt = targets[mask_positions]
                    valid = mt != -100
                    if valid.any():
                        vt = mt[valid]
                        n_valid = valid.float().sum()
                        self.log(
                            "data/true_freq_U_masked",
                            (vt == 3).float().sum() / n_valid,
                            on_step=True,
                            on_epoch=False,
                            batch_size=batch_size,
                        )
                        for nuc_idx, nuc_name in enumerate(["A", "C", "G", "U"]):
                            self.log(
                                f"data/true_freq_{nuc_name}_masked",
                                (vt == nuc_idx).float().sum() / n_valid,
                                on_step=True,
                                on_epoch=False,
                                batch_size=batch_size,
                            )

            # 3. Average confidence (max probability)
            max_prob = probs.max(dim=-1)[0]  # [batch, seq_len]
            if mask_positions is not None:
                masked_confidence = max_prob[mask_positions]
                if masked_confidence.numel() > 0:
                    avg_confidence = masked_confidence.mean()
                else:
                    avg_confidence = max_prob.mean()
            else:
                avg_confidence = max_prob.mean()
            self.log(
                "train/avg_confidence",
                avg_confidence,
                on_step=True,
                on_epoch=False,
                batch_size=batch_size,
            )

            # 4. Log entropy loss if available (from MDLM model)
            if "entropy_loss" in metrics:
                entropy_loss = metrics["entropy_loss"]
                if isinstance(entropy_loss, torch.Tensor):
                    self.log(
                        "train/entropy_loss",
                        entropy_loss,
                        on_step=True,
                        on_epoch=False,
                        batch_size=batch_size,
                    )

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """Validation step.

        Args:
            batch: Batch of validation data
            batch_idx: Index of the batch
        """
        # Cache first val batch for cross-attn entropy probe (Tier 2b)
        if batch_idx == 0:
            self._last_val_batch = batch

        loss, metrics = self.model_step(batch)

        # Sanitize metrics: replace NaN/Inf with safe values before logging
        def sanitize_metric(value):
            """Replace NaN/Inf with safe finite values."""
            if isinstance(value, torch.Tensor):
                if torch.isnan(value) or torch.isinf(value):
                    return torch.tensor(0.0, device=value.device)
                return value
            elif isinstance(value, (float, int)):
                import math

                if math.isnan(value) or math.isinf(value):
                    return 0.0
                return value
            return value

        # Update and log metrics (with sanitization)
        loss = sanitize_metric(loss)
        metrics["seq_loss"] = sanitize_metric(metrics["seq_loss"])
        metrics["perplexity"] = sanitize_metric(metrics.get("perplexity", torch.tensor(1.0)))
        metrics["accuracy"] = sanitize_metric(metrics.get("accuracy", torch.tensor(0.0)))

        # Get batch size to suppress Lightning warnings
        batch_size = (
            batch.get("seq", batch.get("node_features", torch.empty(0))).size(0)
            if isinstance(batch, dict)
            else None
        )

        self.val_loss(loss)
        self.val_seq_loss(metrics["seq_loss"])
        self.val_perplexity(metrics["perplexity"])
        self.val_accuracy(metrics["accuracy"])

        self.log(
            "val/loss",
            self.val_loss,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )
        self.log(
            "val/seq_loss",
            self.val_seq_loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/perplexity",
            self.val_perplexity,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "val/accuracy",
            self.val_accuracy,
            on_step=False,
            on_epoch=True,
            prog_bar=True,
            batch_size=batch_size,
        )

        # Log pairing penalty if using pairing-aware loss
        if self.hparams.use_pairing_loss and "pairing_penalty" in metrics:
            pairing_penalty = sanitize_metric(metrics["pairing_penalty"])
            self.val_pairing_penalty(pairing_penalty)
            self.log(
                "val/pairing_penalty",
                self.val_pairing_penalty,
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

        if "pair_token_loss" in metrics:
            self.log(
                "val/pair_token_loss",
                sanitize_metric(metrics["pair_token_loss"]),
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

        if "repair_nll" in metrics:
            # This common, per-state-normalized SYN metric is the Stage-1
            # checkpoint criterion for all arms.  batch_size weighting keeps
            # the final partial validation batch from receiving equal weight.
            self.log(
                "val/common_repair_nll",
                sanitize_metric(metrics["repair_nll"]),
                on_step=False,
                on_epoch=True,
                batch_size=batch_size,
            )

        for key in (
            "set_nll",
            "objective_nll",
            "ranking_loss",
            "ranking_margin",
            "ranking_coverage",
            "mean_positive_set_size",
        ):
            if key in metrics:
                self.log(
                    f"val/{key}",
                    sanitize_metric(metrics[key]),
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )

        for key in (
            "elbo_weight_clamped_frac",
            "valid_pair_tokens",
            "invalid_pair_tokens",
            "supervised_pair_tokens",
            "unit_loss",
            "singleton_unit_loss",
            "pair_unit_loss",
            "masked_units",
        ):
            if key in metrics:
                self.log(
                    f"val/{key}",
                    sanitize_metric(metrics[key]),
                    on_step=False,
                    on_epoch=True,
                    batch_size=batch_size,
                )

        # Step 3: Self-Consistency Check (Teacher Forcing Ablation)
        # Generate sequences without teacher forcing and check if they fold to target structure
        # Uses MCC-based metric (RNA-Inverse-Design standard: MCC > 0.8). The metrics
        # (self_consistency + avg_mcc + avg_relative_mcc) are accumulated on torchmetrics
        # here and logged in on_validation_epoch_end, so the DDP sync collective fires on
        # every rank (a conditional per-rank self.log would hang when ranks disagree on
        # whether batch-0 produced a value).
        fold_back_batches = self.hparams.val_fold_back_batches
        if fold_back_batches is None or batch_idx < int(fold_back_batches):
            self._compute_self_consistency(
                batch,
                mcc_threshold=self.hparams.mcc_threshold,
                stage="val",
                batch_idx=batch_idx,
            )

        # Optional: Compute structure prediction metrics (expensive)
        if self.hparams.use_structure_metrics and batch_idx == 0:
            # Only compute on first batch to save time
            self._compute_structure_metrics(batch, stage="val")

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        """Test step.

        Args:
            batch: Batch of test data
            batch_idx: Index of the batch
        """
        loss, metrics = self.model_step(batch)

        # Get batch size to suppress Lightning warnings
        batch_size = (
            batch.get("seq", batch.get("node_features", torch.empty(0))).size(0)
            if isinstance(batch, dict)
            else None
        )

        # Update and log metrics
        self.test_loss(loss)
        self.test_perplexity(metrics["perplexity"])
        self.test_accuracy(metrics["accuracy"])

        self.log(
            "test/loss",
            self.test_loss,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "test/perplexity",
            self.test_perplexity,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )
        self.log(
            "test/accuracy",
            self.test_accuracy,
            on_step=False,
            on_epoch=True,
            batch_size=batch_size,
        )

        # Step 3: Self-Consistency Check on test set (see validation_step; metrics are
        # accumulated on torchmetrics and logged in on_test_epoch_end for DDP-safe,
        # cross-rank aggregation).
        fold_back_batches = self.hparams.val_fold_back_batches
        if fold_back_batches is None or batch_idx < int(fold_back_batches):
            self._compute_self_consistency(
                batch,
                mcc_threshold=self.hparams.mcc_threshold,
                stage="test",
                batch_idx=batch_idx,
            )

        # Compute structure metrics on test set
        if self.hparams.use_structure_metrics:
            self._compute_structure_metrics(batch, stage="test")

    def _compute_self_consistency(
        self,
        batch: Dict[str, torch.Tensor],
        mcc_threshold: float = 0.8,
        stage: str = "val",
        batch_idx: int = 0,
    ) -> Optional[float]:
        """Fold generated candidates and accumulate one best result per target.

        ``val_generation_samples_per_target`` candidates are generated sequentially
        (bounded denoiser memory), folded in exact-length RibonanzaNet groups, and
        selected per target by exact pair recovery, pair Jaccard, then MCC. Thus
        best-of-N validation still contributes exactly one observation per target.
        """
        cpu_rng_state = None
        cuda_rng_state = None
        if self.hparams.val_generation_seed is not None:
            cpu_rng_state = torch.random.get_rng_state()
            if torch.cuda.is_available():
                cuda_rng_state = torch.cuda.get_rng_state_all()
            trainer = getattr(self, "_trainer", None)
            global_rank = int(getattr(trainer, "global_rank", 0))
            generation_seed = (
                int(self.hparams.val_generation_seed)
                + 1_000_003 * global_rank
                + 10_007 * int(batch_idx)
            )
            torch.manual_seed(generation_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(generation_seed)

        try:
            with torch.no_grad():
                # Get target structures
                structures = batch.get("structures")  # List[str] of dot-bracket strings
                if structures is None or len(structures) == 0:
                    return None

                max_len = batch["seq"].size(1)
                samples_per_target = int(self.hparams.val_generation_samples_per_target)
                generated_samples = []
                for _sample_idx in range(samples_per_target):
                    if not hasattr(self.net, "generate"):
                        return None
                    if hasattr(self.net, "d3pm"):
                        generated = self.net.generate(
                            x=batch["node_features"],
                            edge_index=batch["edge_index"],
                            seq_len=max_len,
                            batch=batch.get("batch"),
                            edge_attr=batch.get("edge_attr"),
                            mask=batch.get("seq_mask"),
                        )
                    elif hasattr(self.net, "decoder") or hasattr(self.net, "denoiser"):
                        # MDLM-style / GraphDenoiser model — uses seq_len param.
                        # GraphDenoiserModel exposes `denoiser`, not `decoder`, so
                        # this branch must check both. Falling through to the AR
                        # else-branch would raise TypeError(max_len=...) which was
                        # silently caught upstream, killing val-time quality signal.
                        generated = self.net.generate(
                            x=batch["node_features"],
                            edge_index=batch["edge_index"],
                            seq_len=max_len,
                            batch=batch.get("batch"),
                            edge_attr=batch.get("edge_attr"),
                            mask=batch.get("seq_mask"),
                            temperature=self.hparams.generation_temperature,
                            num_steps=self.hparams.generation_num_steps,
                            structures=batch.get("structures"),  # For Struct2SeQ encoder
                            **self._graph_denoiser_generation_kwargs(),
                        )
                    else:
                        # Autoregressive model
                        generated = self.net.generate(
                            x=batch["node_features"],
                            edge_index=batch["edge_index"],
                            max_len=max_len,
                            batch=batch.get("batch"),
                            edge_attr=batch.get("edge_attr"),
                        )
                    generated_samples.append(generated)

                batch_size = generated_samples[0].size(0)
                if any(sample.size(0) != batch_size for sample in generated_samples):
                    raise RuntimeError("Validation generation changed batch size across samples")
                seq_mask = batch.get("seq_mask")
                seq = batch.get("seq")  # Native sequences (target)
                folding_method = self.hparams.folding_method
                candidate_sequences = []
                candidate_targets = []
                for generated in generated_samples:
                    for b in range(batch_size):
                        valid_length = (
                            int(seq_mask[b].sum().item()) if seq_mask is not None else max_len
                        )
                        gen_sequence = decode_sequence(generated[b, :valid_length].cpu())
                        if len(gen_sequence) >= 4 and len(gen_sequence) == len(structures[b]):
                            candidate_sequences.append(gen_sequence)
                            candidate_targets.append(b)

                attempted_candidates = batch_size * samples_per_target
                if folding_method == "ribonanza" and samples_per_target > 1:
                    predicted_structures = predict_structures_mixed_batch(
                        candidate_sequences,
                        seq_lens=[len(value) for value in candidate_sequences],
                        device=str(self.device),
                        allow_fallback=not bool(self.hparams.fold_back_fail_closed),
                    )
                else:
                    predicted_structures = [
                        predict_structure(value, method=folding_method)
                        for value in candidate_sequences
                    ]
                if folding_method == "ribonanza":
                    (
                        self.val_rnss_input_protocol_version
                        if stage == "val"
                        else self.test_rnss_input_protocol_version
                    ).update(
                        torch.full(
                            (batch_size,),
                            float(RIBONANZA_INPUT_PROTOCOL_VERSION),
                            device=self.device,
                        )
                    )

                records_by_target: List[List[Dict[str, float]]] = [[] for _ in range(batch_size)]
                valid_candidates = 0
                for target_idx, gen_sequence, pred_structure in zip(
                    candidate_targets, candidate_sequences, predicted_structures
                ):
                    target_structure = structures[target_idx]
                    if len(pred_structure) != len(target_structure):
                        continue
                    try:
                        mcc = calculate_structure_mcc(pred_structure, target_structure)
                        pred_pairs = dotbracket_pair_set(pred_structure, strict=True)
                        target_pairs = dotbracket_pair_set(target_structure, strict=True)
                        record = {
                            "exact": float(pred_pairs == target_pairs),
                            "jaccard": calculate_jaccard_index(pred_structure, target_structure),
                            "mcc": mcc,
                            "f1": calculate_structure_accuracy(pred_structure, target_structure)[
                                "f1"
                            ],
                            "sequence": gen_sequence,
                        }
                        records_by_target[target_idx].append(record)
                        valid_candidates += 1
                    except (ValueError, ZeroDivisionError):
                        continue

                if self.hparams.fold_back_fail_closed and valid_candidates != attempted_candidates:
                    raise RuntimeError(
                        "Fold-back validation scored "
                        f"{valid_candidates}/{attempted_candidates} candidates"
                    )

                best_records = [
                    max(
                        records,
                        key=lambda item: (item["exact"], item["jaccard"], item["mcc"], item["f1"]),
                    )
                    for records in records_by_target
                    if records
                ]
                total = len(best_records)
                if total == 0:
                    coverage_metric = (
                        self.val_fold_back_coverage
                        if stage == "val"
                        else self.test_fold_back_coverage
                    )
                    coverage_metric.update(torch.zeros(batch_size, device=self.device))
                    if self.hparams.fold_back_fail_closed:
                        raise RuntimeError("No fold-back validation target was scored")
                    return None

                mcc_scores = [float(record["mcc"]) for record in best_records]
                exact_pair_scores = [float(record["exact"]) for record in best_records]
                pair_jaccard_scores = [float(record["jaccard"]) for record in best_records]
                pair_f1_scores = [float(record["f1"]) for record in best_records]
                self_consistency = sum(score >= mcc_threshold for score in mcc_scores) / total
                consistency_metric = (
                    self.val_self_consistency if stage == "val" else self.test_self_consistency
                )
                consistency_metric.update(
                    torch.tensor(
                        [float(score >= mcc_threshold) for score in mcc_scores],
                        device=self.device,
                    )
                )
                coverage_values = torch.cat(
                    [
                        torch.ones(total, device=self.device),
                        torch.zeros(batch_size - total, device=self.device),
                    ]
                )
                (
                    self.val_fold_back_coverage if stage == "val" else self.test_fold_back_coverage
                ).update(coverage_values)
                if self.hparams.fold_back_fail_closed and total != batch_size:
                    raise RuntimeError(f"Fold-back validation scored {total}/{batch_size} targets")

                metric_prefix = "val" if stage == "val" else "test"
                metric_map = {
                    "exact": getattr(self, f"{metric_prefix}_exact_pair_rate"),
                    "jaccard": getattr(self, f"{metric_prefix}_pair_jaccard"),
                    "f1": getattr(self, f"{metric_prefix}_pair_f1"),
                }
                metric_map["exact"].update(torch.tensor(exact_pair_scores, device=self.device))
                metric_map["jaccard"].update(torch.tensor(pair_jaccard_scores, device=self.device))
                metric_map["f1"].update(torch.tensor(pair_f1_scores, device=self.device))

                self._last_avg_mcc = sum(mcc_scores) / len(mcc_scores)
                (self.val_avg_mcc if stage == "val" else self.test_avg_mcc).update(
                    torch.tensor(mcc_scores, device=self.device)
                )

                relative_mcc_scores = []
                if seq is not None:
                    for target_idx, record in enumerate(records_by_target):
                        if not record:
                            continue
                        selected = max(
                            record,
                            key=lambda item: (
                                item["exact"],
                                item["jaccard"],
                                item["mcc"],
                                item["f1"],
                            ),
                        )
                        valid_length = (
                            int(seq_mask[target_idx].sum().item())
                            if seq_mask is not None
                            else max_len
                        )
                        native_sequence = decode_sequence(seq[target_idx, :valid_length].cpu())
                        try:
                            rel_mcc = calculate_relative_mcc(
                                generated_sequence=str(selected["sequence"]),
                                native_sequence=native_sequence,
                                target_structure=structures[target_idx],
                                folding_method=folding_method,
                            )
                            if rel_mcc is not None:
                                relative_mcc_scores.append(rel_mcc)
                        except Exception as exc:
                            warnings.warn(
                                f"Relative MCC calculation failed: {exc}",
                                UserWarning,
                                stacklevel=2,
                            )
                if relative_mcc_scores:
                    avg_relative_mcc = sum(relative_mcc_scores) / len(relative_mcc_scores)
                    self._last_avg_relative_mcc = avg_relative_mcc
                    (
                        self.val_avg_relative_mcc if stage == "val" else self.test_avg_relative_mcc
                    ).update(torch.tensor(relative_mcc_scores, device=self.device))

                return self_consistency

        except (TypeError, AttributeError) as e:
            # Dispatch / signature bugs must fail loudly. Silently catching a
            # TypeError from generate(max_len=...) once masked a 400-epoch
            # training run with no sample-quality feedback — never again.
            raise RuntimeError(
                f"Self-consistency generation dispatch failed ({type(e).__name__}: {e}). "
                f"This is a code bug in rna_module.py generation dispatch, not a "
                f"runtime issue. Check whether self.net (type={type(self.net).__name__}) "
                f"is handled by the dispatch branches in _compute_self_consistency."
            ) from e
        except Exception as e:
            if self.hparams.fold_back_fail_closed:
                raise
            # Runtime errors (folding engine failures, numerical issues, etc.)
            # return None so training continues, but warn loudly.
            warnings.warn(
                f"Self-consistency computation failed at runtime: {e}. "
                f"EternaFold available: {ETERNAFOLD_AVAILABLE}, "
                f"ViennaRNA available: {VIENNARNA_AVAILABLE}",
                UserWarning,
                stacklevel=2,
            )
            return None
        finally:
            if cpu_rng_state is not None:
                torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(cuda_rng_state)

    def _compute_structure_metrics(
        self, batch: Dict[str, torch.Tensor], stage: str = "val"
    ) -> None:
        """Compute native sequence recovery and, when available, structure metrics.

        Generates sequences for the batch and computes native sequence recovery (overall,
        paired and unpaired). When ViennaRNA or EternaFold is available, also folds the
        generated sequences and logs F1 and RNA-distance against the target structure.

        Args:
            batch: Batch of data
            stage: 'val' or 'test'
        """
        if not self.hparams.use_structure_metrics:
            return

        # Generate sequences
        with torch.no_grad():
            max_len = batch["seq"].size(1)

            # Check model type for generation
            if hasattr(self.net, "generate"):
                if hasattr(self.net, "d3pm"):
                    # D3PM Diffusion model: use seq_len parameter
                    generated = self.net.generate(
                        x=batch["node_features"],
                        edge_index=batch["edge_index"],
                        seq_len=max_len,
                        batch=batch.get("batch"),
                        edge_attr=batch.get("edge_attr"),
                        mask=batch.get("seq_mask"),
                    )
                elif (
                    hasattr(self.net, "sampler")
                    or hasattr(self.net, "decoder")
                    or hasattr(self.net, "denoiser")
                ):
                    # MDLM-style / GraphDenoiser model — uses seq_len param.
                    # GraphDenoiserModel exposes `denoiser`, not `decoder`.
                    generated = self.net.generate(
                        x=batch["node_features"],
                        edge_index=batch["edge_index"],
                        seq_len=max_len,
                        batch=batch.get("batch"),
                        edge_attr=batch.get("edge_attr"),
                        mask=batch.get("seq_mask"),
                        structures=batch.get("structures"),  # For Struct2SeQ encoder
                        **self._graph_denoiser_generation_kwargs(),
                    )
                else:
                    # Autoregressive model: use max_len parameter
                    generated = self.net.generate(
                        x=batch["node_features"],
                        edge_index=batch["edge_index"],
                        max_len=max_len,
                        batch=batch.get("batch"),
                        edge_attr=batch.get("edge_attr"),
                    )
            else:
                raise ValueError("Model does not have generate() method")

        # Compute NSR (Native Sequence Recovery) metrics
        # NSR measures how well generated sequences match native sequences
        # at different structural positions (overall, paired, unpaired)

        try:
            batch_size = generated.size(0)
            seq_mask = batch.get("seq_mask")
            seq = batch.get("seq")  # Native sequences
            structures = batch.get("structures")  # Target structures

            if seq is None or structures is None or len(structures) == 0:
                warnings.warn(
                    "Missing native sequences or structures for NSR computation.",
                    UserWarning,
                )
                return

            # Track NSR scores
            nsr_overall_scores = []
            nsr_paired_scores = []
            nsr_unpaired_scores = []

            # Also track structure prediction metrics if folding is available
            f1_scores = []
            rna_distance_scores = []

            # Use configured folding method for structure prediction
            folding_method = self.hparams.folding_method
            folding_available = ETERNAFOLD_AVAILABLE or VIENNARNA_AVAILABLE

            for b in range(batch_size):
                # Get valid sequence length
                if seq_mask is not None:
                    valid_length = int(seq_mask[b].sum().item())
                else:
                    valid_length = generated.size(1)

                # Decode generated and native sequences
                gen_seq_tokens = generated[b, :valid_length].cpu()
                native_seq_tokens = seq[b, :valid_length].cpu()

                gen_sequence = decode_sequence(gen_seq_tokens)
                native_sequence = decode_sequence(native_seq_tokens)
                target_structure = structures[b] if b < len(structures) else "." * valid_length

                # Validate lengths
                if len(gen_sequence) < 4:
                    continue
                if len(gen_sequence) != len(native_sequence):
                    continue
                if len(gen_sequence) != len(target_structure):
                    # Truncate or pad structure to match sequence length
                    if len(target_structure) > len(gen_sequence):
                        target_structure = target_structure[: len(gen_sequence)]
                    else:
                        target_structure = target_structure + "." * (
                            len(gen_sequence) - len(target_structure)
                        )

                # Compute NSR using utility function
                try:
                    nsr_results = sequence_recovery(gen_sequence, native_sequence, target_structure)
                    nsr_overall_scores.append(nsr_results["overall"])
                    nsr_paired_scores.append(nsr_results["paired"])
                    nsr_unpaired_scores.append(nsr_results["unpaired"])
                except Exception as e:
                    warnings.warn(
                        f"NSR calculation failed for sample {b}: {e}",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue

                # Compute structure prediction metrics if folding is available
                if folding_available:
                    try:
                        pred_structure = predict_structure(gen_sequence, method=folding_method)

                        if len(pred_structure) == len(target_structure):
                            # F1 score
                            struct_metrics = calculate_structure_accuracy(
                                pred_structure, target_structure
                            )
                            f1_scores.append(struct_metrics["f1"])

                            # RNA distance
                            rna_dist = calculate_rna_distance(pred_structure, target_structure)
                            rna_distance_scores.append(rna_dist)
                    except Exception:
                        # Skip structure prediction metrics if folding fails
                        pass

            # Compute and log averages
            batch_size_for_log = (
                batch.get("seq", batch.get("node_features", torch.empty(0))).size(0)
                if isinstance(batch, dict)
                else None
            )

            if len(nsr_overall_scores) > 0:
                avg_nsr_overall = sum(nsr_overall_scores) / len(nsr_overall_scores)
                avg_nsr_paired = sum(nsr_paired_scores) / len(nsr_paired_scores)
                avg_nsr_unpaired = sum(nsr_unpaired_scores) / len(nsr_unpaired_scores)

                if stage == "val":
                    self.val_seq_recovery(avg_nsr_overall)
                    self.log(
                        "val/seq_recovery",
                        self.val_seq_recovery,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "val/nsr_overall",
                        avg_nsr_overall,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "val/nsr_paired",
                        avg_nsr_paired,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "val/nsr_unpaired",
                        avg_nsr_unpaired,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                else:
                    self.test_seq_recovery(avg_nsr_overall)
                    self.log(
                        "test/seq_recovery",
                        self.test_seq_recovery,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "test/nsr_overall",
                        avg_nsr_overall,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "test/nsr_paired",
                        avg_nsr_paired,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "test/nsr_unpaired",
                        avg_nsr_unpaired,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )

            # Log structure prediction metrics if available
            if len(f1_scores) > 0:
                avg_f1 = sum(f1_scores) / len(f1_scores)
                avg_rna_distance = sum(rna_distance_scores) / len(rna_distance_scores)

                if stage == "val":
                    self.val_f1(avg_f1)
                    self.val_rna_distance(avg_rna_distance)
                    self.log(
                        "val/f1",
                        self.val_f1,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "val/rna_distance",
                        self.val_rna_distance,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                else:
                    self.test_f1(avg_f1)
                    self.test_rna_distance(avg_rna_distance)
                    self.log(
                        "test/f1",
                        self.test_f1,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )
                    self.log(
                        "test/rna_distance",
                        self.test_rna_distance,
                        on_step=False,
                        on_epoch=True,
                        batch_size=batch_size_for_log,
                    )

        except Exception as e:
            warnings.warn(f"Structure metrics computation failed: {e}", UserWarning, stacklevel=2)

    # Tier 2b: Cross-attention entropy validation metric

    def _log_cross_attn_entropy(self, val_batch: Optional[Dict] = None) -> None:
        """Compute and log mean cross-attention entropy fraction as a val metric.

        Runs a single forward pass at sigma=1 (all tokens masked) on one val batch,
        extracts cross-attention weights with need_weights=True, and logs:
            val/cross_attn_entropy_frac   — mean entropy / log2(L_enc) across all layers

        A value near 1.0 means collapsed (uniform), while dropping toward 0.5 means fixing.

        Guard: only runs when self.hparams.get('log_cross_attn_entropy', False) is True.
        """
        if not self.hparams.get("log_cross_attn_entropy", False):
            return

        net = self.net
        if not hasattr(net, "decoder"):
            return
        decoder = net.decoder
        if getattr(decoder, "conditioning_mode", "cross_attn") != "cross_attn":
            return
        if not hasattr(decoder, "transformer"):
            return

        if val_batch is None:
            return

        try:
            device = next(net.parameters()).device

            # Build encoder output from first val batch
            from torch_geometric.utils import to_dense_batch as _to_dense_batch

            with torch.no_grad():
                x = val_batch["node_features"].to(device)
                edge_index = val_batch["edge_index"].to(device)
                batch_idx_t = val_batch.get("batch")
                if batch_idx_t is not None:
                    batch_idx_t = batch_idx_t.to(device)
                edge_attr = val_batch.get("edge_attr")
                if edge_attr is not None:
                    edge_attr = edge_attr.to(device)

                node_emb, _ = net.encode(x, edge_index, batch_idx_t, edge_attr)
                node_emb_dense, node_mask = _to_dense_batch(node_emb, batch_idx_t)
                # Use only the first sample in the batch
                node_emb_dense = node_emb_dense[:1]  # [1, L_enc, D]
                node_mask = node_mask[:1]  # [1, L_enc]

                seq_len = node_mask[0].sum().item()
                if seq_len < 2:
                    return

                # All-masked sequence at sigma≈1
                vocab_size = decoder.vocab_size
                hidden_dim = decoder.hidden_dim
                mask_idx = vocab_size
                sigma_val = 1.0 - 1e-3

                xt = torch.full((1, seq_len), mask_idx, dtype=torch.long, device=device)
                seq_mask_t = torch.ones(1, seq_len, dtype=torch.bool, device=device)

                sigma = torch.tensor([sigma_val], device=device)

                # Replicate decoder forward with need_weights=True
                token_emb = decoder.token_embedding(xt)
                if seq_len > decoder.pos_encoding.size(1):
                    decoder._create_pos_encoding(seq_len * 2, hidden_dim)
                    decoder.pos_encoding = decoder.pos_encoding.to(device)
                token_emb = token_emb + decoder.pos_encoding[:, :seq_len, :]

                # Sigma time embedding
                half = hidden_dim // 2
                freqs = torch.exp(
                    -math.log(10000.0) * torch.arange(0, half, device=device).float() / half
                )
                args = sigma[:, None] * freqs[None, :]
                time_emb_raw = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
                if hidden_dim % 2 == 1:
                    time_emb_raw = F.pad(time_emb_raw, (0, 1))
                time_emb = decoder.time_mlp(time_emb_raw)
                token_emb = token_emb + time_emb[:, None, :]

                memory_proj = decoder.context_norm(decoder.context_proj(node_emb_dense))
                memory_T = memory_proj.transpose(0, 1)  # [L_enc, 1, D]
                tgt = token_emb.transpose(0, 1)  # [L_seq, 1, D]
                tgt_key_padding_mask = ~seq_mask_t
                context_key_padding_mask = ~node_mask

                eps = 1e-9
                n_enc = node_mask[0].sum().item()
                max_entropy = math.log2(n_enc) if n_enc > 1 else 1.0
                layer_entropies = []

                x_dec = tgt
                for layer in decoder.transformer.layers:
                    x_norm = layer.norm1(x_dec)
                    x2, _ = layer.self_attn(
                        x_norm,
                        x_norm,
                        x_norm,
                        key_padding_mask=tgt_key_padding_mask,
                        need_weights=False,
                    )
                    x_dec = x_dec + layer.dropout1(x2)

                    x_norm = layer.norm2(x_dec)
                    try:
                        ctx = torch.backends.cuda.sdp_kernel(
                            enable_flash=False,
                            enable_mem_efficient=False,
                            enable_math=True,
                        )
                        with ctx:
                            x2, attn_w = layer.multihead_attn(
                                x_norm,
                                memory_T,
                                memory_T,
                                key_padding_mask=context_key_padding_mask,
                                need_weights=True,
                                average_attn_weights=True,
                            )
                    except Exception:
                        x2, attn_w = layer.multihead_attn(
                            x_norm,
                            memory_T,
                            memory_T,
                            key_padding_mask=context_key_padding_mask,
                            need_weights=True,
                            average_attn_weights=True,
                        )
                    x_dec = x_dec + layer.dropout2(x2)

                    x_norm = layer.norm3(x_dec)
                    x2 = layer.linear2(layer.dropout(layer.activation(layer.linear1(x_norm))))
                    x_dec = x_dec + layer.dropout3(x2)

                    # Compute entropy
                    valid_enc = node_mask[0]
                    w = attn_w[0, :, :]  # [L_seq, L_enc]
                    w_valid = w[:, valid_enc]
                    w_renorm = w_valid / (w_valid.sum(dim=-1, keepdim=True) + eps)
                    layer_ent = -(w_renorm * torch.log2(w_renorm + eps)).sum(dim=-1).mean().item()
                    layer_entropies.append(layer_ent)

                mean_ent = sum(layer_entropies) / len(layer_entropies)
                ent_frac = mean_ent / max_entropy
                self.log(
                    "val/cross_attn_entropy_frac",
                    ent_frac,
                    on_step=False,
                    on_epoch=True,
                    prog_bar=True,
                    sync_dist=True,
                )

        except Exception as e:
            warnings.warn(
                f"_log_cross_attn_entropy failed: {e}",
                UserWarning,
                stacklevel=2,
            )

    def on_train_start(self) -> None:
        """Called when training starts."""
        self.val_loss.reset()
        self.val_loss_best.reset()

    def on_validation_epoch_end(self) -> None:
        """Called when validation epoch ends."""
        val_loss = self.val_loss.compute()

        # Sanitize val_loss before tracking (replace NaN/Inf with large finite value)
        if torch.isnan(val_loss) or torch.isinf(val_loss):
            val_loss = torch.tensor(1e6, device=val_loss.device)

        self.val_loss_best(-val_loss)  # Track best as negative for MaxMetric
        best_loss = -self.val_loss_best.compute()

        # Sanitize best_loss before logging
        if torch.isnan(best_loss) or torch.isinf(best_loss):
            best_loss = torch.tensor(1e6, device=best_loss.device)

        self.log(
            "val/loss_best",
            best_loss,
            sync_dist=True,
            prog_bar=True,
        )

        # Self-consistency family: compute()/reset() runs on EVERY rank (balanced DDP
        # collective) and the returned scalar is already synced across ranks.
        self._log_synced_epoch_metric(
            "val/self_consistency", self.val_self_consistency, prog_bar=True
        )
        # Checkpoint-quality order: exact pair-set recovery, pair-aware overlap,
        # then partner-blind paired/unpaired MCC as a tertiary diagnostic.
        self._log_synced_epoch_metric(
            "val/exact_pair_rate", self.val_exact_pair_rate, prog_bar=True
        )
        self._log_synced_epoch_metric("val/mean_pair_jaccard", self.val_pair_jaccard, prog_bar=True)
        self._log_synced_epoch_metric("val/mean_pair_f1", self.val_pair_f1)
        self._log_synced_epoch_metric("val/avg_mcc", self.val_avg_mcc)
        self._log_synced_epoch_metric("val/avg_relative_mcc", self.val_avg_relative_mcc)
        self._log_synced_epoch_metric("val/fold_back_coverage", self.val_fold_back_coverage)
        self._log_synced_epoch_metric(
            "val/rnss_input_protocol_version",
            self.val_rnss_input_protocol_version,
        )

        # Tier 2b: log cross-attention entropy fraction (guarded by hparam)
        self._log_cross_attn_entropy(val_batch=self._last_val_batch)

    def on_test_epoch_end(self) -> None:
        """Log the test-set self-consistency family with a balanced DDP collective."""
        self._log_synced_epoch_metric(
            "test/self_consistency", self.test_self_consistency, prog_bar=True
        )
        self._log_synced_epoch_metric(
            "test/exact_pair_rate", self.test_exact_pair_rate, prog_bar=True
        )
        self._log_synced_epoch_metric(
            "test/mean_pair_jaccard", self.test_pair_jaccard, prog_bar=True
        )
        self._log_synced_epoch_metric("test/mean_pair_f1", self.test_pair_f1)
        self._log_synced_epoch_metric("test/avg_mcc", self.test_avg_mcc)
        self._log_synced_epoch_metric("test/avg_relative_mcc", self.test_avg_relative_mcc)
        self._log_synced_epoch_metric("test/fold_back_coverage", self.test_fold_back_coverage)
        self._log_synced_epoch_metric(
            "test/rnss_input_protocol_version",
            self.test_rnss_input_protocol_version,
        )

    def _log_synced_epoch_metric(
        self, name: str, metric: MeanMetric, prog_bar: bool = False
    ) -> None:
        """Compute and reset a MeanMetric on every rank and log the DDP-synced scalar.

        Called unconditionally from the epoch-end hooks so ``metric.compute()``, which
        performs the cross-rank all_gather, fires on every rank. Guarding the call per
        rank would deadlock when ranks disagree on whether the metric was updated. When a
        metric received no updates this epoch, ``compute()`` returns NaN and the
        ``self.log`` call is skipped, which is safe because the collective has already
        completed. The isnan/isinf branch is consistent across ranks (same post-sync
        value), so the conditional ``self.log`` stays balanced. ``sync_dist=True`` is a
        redundant all-reduce over already-identical values, a no-op on the number, but
        it silences Lightning's epoch-level sync heuristic warning (matches
        ``val/loss_best`` above).
        """
        value = metric.compute()
        metric.reset()
        if not (torch.isnan(value) or torch.isinf(value)):
            self.log(name, value, prog_bar=prog_bar, sync_dist=True)

    def setup(self, stage: str) -> None:
        """Called at the beginning of fit/validate/test/predict.

        Args:
            stage: Either 'fit', 'validate', 'test', or 'predict'
        """
        if self.hparams.compile and stage == "fit":
            self.net = torch.compile(self.net)

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and learning rate schedulers.

        Returns:
            Dictionary with optimizer and optional scheduler
        """
        # Only optimize trainable parameters (frozen encoder params excluded)
        trainable_params = [p for p in self.trainer.model.parameters() if p.requires_grad]
        optimizer = self.hparams.optimizer(params=trainable_params)

        # Scale peak LR with effective batch size when a reference batch is configured.
        # This keeps gradient-update magnitude consistent across batch size changes.
        # Warmup and cosine schedule durations already adapt automatically via
        # estimated_stepping_batches, so only the peak LR needs explicit scaling.
        lr_ref = getattr(self.hparams, "lr_reference_batch_size", None)
        if lr_ref:
            dm = getattr(self.trainer, "datamodule", None)
            if dm is not None and hasattr(dm, "hparams"):
                eff_batch = dm.hparams.batch_size * self.trainer.accumulate_grad_batches
                rule = getattr(self.hparams, "lr_scale_rule", "sqrt")
                scale = math.sqrt(eff_batch / lr_ref) if rule == "sqrt" else (eff_batch / lr_ref)
                for pg in optimizer.param_groups:
                    pg["lr"] = pg["lr"] * scale
                    pg["initial_lr"] = pg["lr"]
                print(
                    f"[LR scaling] eff_batch={eff_batch}, ref={lr_ref}, "
                    f"rule={rule}, scale={scale:.4f}, "
                    f"peak_lr={optimizer.param_groups[0]['lr']:.2e}"
                )

        if self.hparams.scheduler is not None:
            total_steps = self.trainer.estimated_stepping_batches
            # When total_steps is finite, always inject warmup_t and t_initial so schedule scales with run length.  # noqa: E501
            # Default warmup_fraction to 0.07 when not set (e.g. lr_scheduler=null with old model config).  # noqa: E501
            if total_steps != float("inf"):
                warmup_fraction = getattr(self.hparams, "warmup_fraction", 0.07)
                warmup_t = int(warmup_fraction * total_steps)
                scheduler = self.hparams.scheduler(
                    optimizer=optimizer,
                    warmup_t=warmup_t,
                    t_initial=int(total_steps),
                )
            else:
                scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "step",
                    "frequency": 1,
                },
            }

        return {"optimizer": optimizer}
