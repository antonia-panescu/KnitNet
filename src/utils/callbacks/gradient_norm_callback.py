"""Gradient norm logging callback for cross-attention and self-attention diagnostics.

Logs per-group gradient norms at every optimizer step:
  - cross_attn Q/K/V in_proj_weight gradients
  - self_attn Q/K/V in_proj_weight gradients
  - encoder (last GNN layer) parameters

The ratio between cross-attention and self-attention gradient norms is a
diagnostic for whether cross-attention is receiving gradient signal relative
to self-attention.

The callback is registered as ``callbacks.gradient_norm`` in configs/train_rna.yaml.
It logs only for networks with a ``decoder`` attribute and returns without logging
for the graph denoiser, which has none.
"""

import torch
from lightning import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback


class GradientNormCallback(Callback):
    """Log cross-attn / self-attn / encoder gradient norms each optimizer step.

    Logs:
        grad/cross_attn_qkv_norm  — mean grad norm of cross-attn Q/K/V weights
        grad/self_attn_qkv_norm   — mean grad norm of self-attn Q/K/V weights
        grad/encoder_last_norm    — mean grad norm of last encoder GNN layer
        grad/cross_self_ratio     — ratio of cross/self grad norm (key metric)

    A ratio near 0 indicates gradient starvation, while a ratio near 1 indicates
    balanced learning.
    """

    def __init__(self, log_every_n_steps: int = 50):
        """Store the optimizer-step interval at which gradient norms are logged."""
        super().__init__()
        self.log_every_n_steps = log_every_n_steps

    def on_after_backward(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Log gradient norms after the backward pass, every ``log_every_n_steps`` steps."""
        if trainer.global_step % self.log_every_n_steps != 0:
            return

        # Collect decoder cross-attn and self-attn grad norms
        cross_attn_norms = []
        self_attn_norms = []

        net = pl_module.net
        if not hasattr(net, "decoder"):
            return

        decoder = net.decoder

        # cross_attn mode: decoder.transformer is a TransformerDecoder with cross-attn layers
        # concat mode:     decoder.transformer is None; decoder.encoder_transformer is used
        if getattr(decoder, "transformer", None) is not None:
            for layer in decoder.transformer.layers:
                ca_w = layer.multihead_attn.in_proj_weight
                if ca_w.grad is not None:
                    cross_attn_norms.append(ca_w.grad.norm(p=2).item())
                sa_w = layer.self_attn.in_proj_weight
                if sa_w.grad is not None:
                    self_attn_norms.append(sa_w.grad.norm(p=2).item())
        elif getattr(decoder, "encoder_transformer", None) is not None:
            # concat mode: only self-attention layers exist; log under self_attn_norms
            for layer in decoder.encoder_transformer.layers:
                sa_w = layer.self_attn.in_proj_weight
                if sa_w.grad is not None:
                    self_attn_norms.append(sa_w.grad.norm(p=2).item())
        else:
            return

        # Encoder: last GNN layer parameters
        encoder_norms = []
        if hasattr(net, "encoder") and hasattr(net.encoder, "convs"):
            last_conv = net.encoder.convs[-1]
            for p in last_conv.parameters():
                if p.grad is not None:
                    encoder_norms.append(p.grad.norm(p=2).item())

        log_kwargs = dict(
            on_step=True,
            on_epoch=False,
            prog_bar=False,
            logger=True,
        )

        if cross_attn_norms:
            mean_ca = torch.tensor(cross_attn_norms).mean().item()
            pl_module.log("grad/cross_attn_qkv_norm", mean_ca, **log_kwargs)
        else:
            mean_ca = None

        if self_attn_norms:
            mean_sa = torch.tensor(self_attn_norms).mean().item()
            pl_module.log("grad/self_attn_qkv_norm", mean_sa, **log_kwargs)
        else:
            mean_sa = None

        if encoder_norms:
            mean_enc = torch.tensor(encoder_norms).mean().item()
            pl_module.log("grad/encoder_last_norm", mean_enc, **log_kwargs)

        # Cross/self ratio (key diagnostic)
        if mean_ca is not None and mean_sa is not None and mean_sa > 0:
            ratio = mean_ca / mean_sa
            pl_module.log("grad/cross_self_ratio", ratio, **log_kwargs)
