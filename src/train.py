"""Hydra entry point for training KnitNet models with PyTorch Lightning."""

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import hydra
import lightning as L
import rootutils
import torch
import torch.multiprocessing

# Use TF32 for float32 matmuls on H200/H100 Tensor Cores (significant speedup)
torch.set_float32_matmul_precision("medium")
from lightning import Callback, LightningDataModule, LightningModule, Trainer
from lightning.pytorch.loggers import Logger
from omegaconf import DictConfig
from omegaconf.listconfig import ListConfig

# Set multiprocessing start method for cluster compatibility
# 'spawn' is safer than 'fork' for cluster environments and avoids deadlocks
try:
    torch.multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    # Already set, ignore
    pass

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)

from src.utils import (  # noqa: E402
    RankedLogger,
    extras,
    get_metric_value,
    instantiate_callbacks,
    instantiate_loggers,
    log_hyperparameters,
    task_wrapper,
)

log = RankedLogger(__name__, rank_zero_only=True)


class TrainingProgressGuard(Callback):
    """Terminate stalled training and record lightweight GPU telemetry.

    If no training or validation batch completes within ``timeout_seconds``, the
    watchdog sends SIGTERM to the training process. On the primary rank it also
    records ``nvidia-smi dmon`` output next to the run's logs.
    """

    def __init__(self, timeout_seconds: int = 1200) -> None:
        """Initialize the watchdog state with the given stall timeout in seconds."""
        super().__init__()
        self.timeout_seconds = timeout_seconds
        self._last_progress = time.monotonic()
        self._stop = threading.Event()
        self._watcher: Optional[threading.Thread] = None
        self._telemetry: Optional[subprocess.Popen] = None
        self._telemetry_file = None

    def _mark_progress(self) -> None:
        self._last_progress = time.monotonic()

    def _watch(self) -> None:
        """Poll for training stalls and terminate the process if the timeout is exceeded."""
        while not self._stop.wait(60):
            stalled_for = time.monotonic() - self._last_progress
            if stalled_for < self.timeout_seconds:
                continue
            print(
                f"Training watchdog: no completed train/validation batch for "
                f"{self.timeout_seconds}s; terminating PID {os.getpid()}.",
                flush=True,
            )
            os.kill(os.getpid(), signal.SIGTERM)
            if not self._stop.wait(60):
                os._exit(124)
            return

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Start the stall watchdog and GPU telemetry subprocess on the primary rank."""
        if not trainer.is_global_zero:
            return
        self._mark_progress()
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()

        job_id = os.environ.get("SLURM_JOB_ID", "local")
        wandb_dir = Path(os.environ.get("WANDB_DIR", trainer.default_root_dir))
        output_dir = wandb_dir.parent if wandb_dir.name == "wandb" else wandb_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        telemetry_path = output_dir / f"gpu_dmon_{job_id}.csv"
        try:
            self._telemetry_file = telemetry_path.open("w")
            self._telemetry = subprocess.Popen(
                ["nvidia-smi", "dmon", "-s", "pucm", "-d", "5", "-o", "DT"],
                stdout=self._telemetry_file,
                stderr=subprocess.DEVNULL,
            )
            log.info(f"Training GPU telemetry: {telemetry_path}")
        except (OSError, ValueError) as exc:
            log.warning(f"Could not start Training GPU telemetry: {exc}")

    def on_train_batch_end(self, *args, **kwargs) -> None:
        """Reset the stall timer after a completed training batch."""
        self._mark_progress()

    def on_validation_batch_end(self, *args, **kwargs) -> None:
        """Reset the stall timer after a completed validation batch."""
        self._mark_progress()

    def on_load_checkpoint(
        self, trainer: Trainer, pl_module: LightningModule, checkpoint: Dict[str, Any]
    ) -> None:
        """Normalize a completed epoch before resuming with a new microbatch.

        Effective optimizer batch and optimizer-step counts are unchanged, but
        Lightning persists the old number of microbatches in its loop state.
        Reset only per-epoch/current counters when the checkpoint explicitly
        says its last batch completed. Never rewrite a mid-epoch checkpoint.
        """
        fit_loop = checkpoint.get("loops", {}).get("fit_loop", {})
        batch_progress = fit_loop.get("epoch_loop.batch_progress", {})
        if not batch_progress.get("is_last_batch", False):
            return

        old_epoch = int(checkpoint.get("epoch", 0))
        next_epoch = old_epoch + 1
        checkpoint["epoch"] = next_epoch

        def _zero_current(progress_key: str) -> None:
            progress = fit_loop.get(progress_key, {})
            current = progress.get("current", {})
            for key in current:
                current[key] = 0
            if "is_last_batch" in progress:
                progress["is_last_batch"] = False

        _zero_current("epoch_loop.batch_progress")
        _zero_current("epoch_loop.scheduler_progress")
        _zero_current("epoch_loop.val_loop.batch_progress")
        _zero_current("epoch_loop.manual_optimization.optim_step_progress")
        optim_progress = fit_loop.get("epoch_loop.automatic_optimization.optim_progress", {}).get(
            "optimizer", {}
        )
        for action in optim_progress.values():
            current = action.get("current", {})
            for key in current:
                current[key] = 0

        epoch_progress = fit_loop.get("epoch_progress", {})
        for scope in ("total", "current"):
            for key in epoch_progress.get(scope, {}):
                epoch_progress[scope][key] = next_epoch
        log.info(
            f"Training resume normalized completed epoch {old_epoch} -> {next_epoch}; "
            "optimizer/global-step totals preserved"
        )

    def _shutdown(self) -> None:
        """Stop the watchdog thread and the GPU telemetry subprocess."""
        self._stop.set()
        if self._telemetry is not None and self._telemetry.poll() is None:
            self._telemetry.terminate()
            try:
                self._telemetry.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._telemetry.kill()
        if self._telemetry_file is not None:
            self._telemetry_file.close()

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Stop the watchdog and telemetry subprocess when training finishes."""
        self._shutdown()

    def on_exception(
        self, trainer: Trainer, pl_module: LightningModule, exception: BaseException
    ) -> None:
        """Stop the watchdog and telemetry subprocess after an unhandled exception."""
        self._shutdown()


def training_world_size(devices: Any) -> int:
    """Return the number of ranks a ``trainer.devices`` setting resolves to on this node.

    Accepts every form Lightning does: an int, ``-1``/``"auto"`` (all visible
    GPUs), an explicit list, or a comma-separated string. Used to keep the
    optimizer batch at 1,024 no matter how many GPUs the run is given.
    """
    if devices is None:
        return 1
    if isinstance(devices, (list, tuple, ListConfig)):
        return max(1, len(devices))
    if isinstance(devices, str):
        if devices.strip() in {"auto", "-1"}:
            return max(1, torch.cuda.device_count())
        if "," in devices:
            return max(1, len([d for d in devices.split(",") if d.strip()]))
        devices = int(devices)
    devices = int(devices)
    if devices <= 0:
        return max(1, torch.cuda.device_count())
    return devices


@task_wrapper
def train(cfg: DictConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train the model, optionally evaluating on the test set with the best checkpoint weights.

    The function is wrapped by the optional ``task_wrapper`` decorator, which controls behavior
    on failure and is useful for multirun sweeps and crash logging.

    Args:
        cfg: A DictConfig configuration composed by Hydra.

    Returns:
        A tuple of the metrics dict and a dict with all instantiated objects.
    """
    # set seed for random number generators in pytorch, numpy and python.random
    if cfg.get("seed"):
        L.seed_everything(cfg.seed, workers=True)

    world_size = training_world_size(cfg.trainer.get("devices", 1)) * int(
        cfg.trainer.get("num_nodes", 1) or 1
    )
    effective_batch = (
        int(cfg.data.batch_size) * int(cfg.trainer.accumulate_grad_batches) * world_size
    )
    if effective_batch != int(cfg.effective_batch_size):
        raise ValueError(
            f"Expected optimizer batch {cfg.effective_batch_size}, got {effective_batch}"
        )

    log.info(f"Instantiating datamodule <{cfg.data._target_}>")
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.data)

    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model)

    log.info("Instantiating callbacks...")
    callbacks: List[Callback] = instantiate_callbacks(cfg.get("callbacks"))
    if cfg.get("progress_timeout_seconds"):
        timeout = int(cfg.progress_timeout_seconds)
        callbacks.append(TrainingProgressGuard(timeout_seconds=timeout))
        log.info(f"Enabled Training progress watchdog ({timeout}s) and GPU telemetry")

    log.info("Instantiating loggers...")
    logger: List[Logger] = instantiate_loggers(cfg.get("logger"))

    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    requested_accelerator = str(cfg.trainer.get("accelerator", "")).lower()
    if requested_accelerator in {"gpu", "cuda"} and not torch.cuda.is_available():
        raise RuntimeError(
            "Trainer is configured with accelerator=gpu, but torch.cuda.is_available() is False. "
            "This usually means your environment has a CPU-only PyTorch build, or no GPU is "
            "allocated/visible on this node. Install a CUDA-enabled PyTorch build and/or request "
            "a GPU node, then re-run."
        )

    trainer: Trainer = hydra.utils.instantiate(
        cfg.trainer,
        callbacks=callbacks,
        logger=logger,
        profiler="pytorch" if cfg.get("profile", False) else None,
    )

    object_dict = {
        "cfg": cfg,
        "datamodule": datamodule,
        "model": model,
        "callbacks": callbacks,
        "logger": logger,
        "trainer": trainer,
    }

    if logger:
        log.info("Logging hyperparameters!")
        log_hyperparameters(object_dict)

    if cfg.get("train"):
        log.info("Starting training!")

        trainer.fit(
            model=model,
            datamodule=datamodule,
            ckpt_path=cfg.get("ckpt_path"),
            weights_only=False,
        )

    train_metrics = trainer.callback_metrics

    if cfg.get("test"):
        log.info("Starting testing!")
        ckpt_path = trainer.checkpoint_callback.best_model_path
        if ckpt_path == "":
            log.warning("Best ckpt not found! Using current weights for testing...")
            ckpt_path = None
        trainer.test(
            model=model,
            datamodule=datamodule,
            ckpt_path=ckpt_path,
            weights_only=False,
        )
        log.info(f"Best ckpt path: {ckpt_path}")

    test_metrics = trainer.callback_metrics

    # merge train and test metrics
    metric_dict = {**train_metrics, **test_metrics}

    return metric_dict, object_dict


@hydra.main(version_base="1.3", config_path="../configs", config_name="train_rna.yaml")
def main(cfg: DictConfig) -> Optional[float]:
    """Main entry point for training.

    Args:
        cfg: DictConfig configuration composed by Hydra.

    Returns:
        The optimized metric value, or None if it is not available.
    """
    # apply extra utilities
    # (e.g. ask for tags if none are provided in cfg, print cfg tree, etc.)
    extras(cfg)

    # train the model
    metric_dict, _ = train(cfg)

    # safely retrieve metric value for hydra-based hyperparameter optimization
    metric_value = get_metric_value(
        metric_dict=metric_dict, metric_name=cfg.get("optimized_metric")
    )

    # return optimized metric
    return metric_value


if __name__ == "__main__":
    main()
