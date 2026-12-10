"""
FlowFloor Training (FloorSet-Lite)
==================================

Trains the flow-matching model that represents each block by 4 floats,
``(cx, cy, w, h)`` in normalized die coordinates.

Everything is read from a YAML config (default
``configs/FlowFloor_training_phase1.yml``; pass another path as the first CLI
argument): dataset path, model architecture, training schedule, base
distribution and the per-term ``loss_weights``. Set
``continual_learning.enabled`` to resume from an existing checkpoint, typically
to introduce a new loss term on top of a converged model. The paper's model is
trained in three such phases, one config each::

    python FlowFloor_training.py configs/FlowFloor_training_phase1.yml   # flowfloor_flow1: velocity only
    python FlowFloor_training.py configs/FlowFloor_training_phase2.yml   # flowfloor_flow2_hpwl: + HPWL
    python FlowFloor_training.py configs/FlowFloor_training_phase3.yml   # flowfloor_flow3_const: + area, global_area, overlap

Runs single-process, or under ``torchrun`` for multi-GPU (DDP is picked up from
the ``LOCAL_RANK`` environment variable). Metrics are logged locally with
swanlab when it is installed; without it training runs the same, unlogged.

Each run writes a timestamped directory ``<OUTPUT_DIR>_<timestamp>_<rand>``
holding the checkpoints, the loss-curve figure and a report.
"""

import os
import sys
import time
from datetime import datetime

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, random_split
from torch.utils.data.distributed import DistributedSampler

from lite_floorplanning import (
    BASE_NOISE_MODES,
    load_config,
    FloorplanDatasetLite,
    FloorplanCollate,
    build_model,
    seed_everything,
    train_floorplan_flow,
    plot_training_loss,
    generate_report,
)
from lite_floorplanning.inference_utils import REPO_ROOT, resolve_path

try:
    import swanlab
except ImportError:  # optional: experiment tracking only
    swanlab = None


DEFAULT_CONFIG = REPO_ROOT / "configs" / "FlowFloor_training_phase1.yml"

# Short tags for the run name: one per loss term with a non-zero weight.
LOSS_TERM_ALIASES = {
    "velocity": "vel",
    "area": "area",
    "global_area": "garea",
    "overlap": "overl",
    "hpwl": "hpwl",
    "constraints": "const",
}


def setup_distributed():
    """``(local_rank, world_size, is_distributed)``; initializes NCCL under torchrun."""
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ.get("WORLD_SIZE", 1))
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, True
    return 0, 1, False


def main():
    local_rank, world_size, is_distributed = setup_distributed()
    rank0 = local_rank == 0

    config_path = sys.argv[1] if len(sys.argv) > 1 else str(DEFAULT_CONFIG)
    config = load_config(config_path)

    if rank0:
        print("=" * 60)
        print("FlowFloor Training (FloorSet-Lite)")
        print("=" * 60)
        print(f"Config: {config_path}")

    experiment_name = config.get("EXPERIMENT_NAME", "flowfloor")
    timestamp_str = datetime.now().strftime("%Y-%m-%d_%H-%M")
    rand_str = f"{torch.randint(1000, 9999, (1,)).item()}"
    output_dir = resolve_path(config.get("OUTPUT_DIR", "outputs/FlowFloor_training")).rstrip("/\\")
    output_dir = f"{output_dir}_{timestamp_str}_{rand_str}"

    continual_learning = config.get("continual_learning") or {}
    dataset_config = config.get("dataset", {})
    model_config = config.get("model", {})
    training_config = config.get("training", {})
    loss_weights = config.get("loss_weights", {})
    seed = int(config.get("seed", 42))

    # Base distribution x_0 of the flow: "informative" (the paper's
    # constraint-aware prior), or "uniform" / "gaussian" (ablation arms).
    # Validated here so a typo fails before the run starts. Recorded in every
    # checkpoint by train_floorplan_flow, and read back by inference.
    base_noise_mode = str((config.get("base_noise") or {}).get("mode", "informative"))
    if base_noise_mode not in BASE_NOISE_MODES:
        raise ValueError(
            f"config['base_noise']['mode'] must be one of {BASE_NOISE_MODES}, got {base_noise_mode!r}"
        )

    max_epochs = int(training_config.get("max_epochs", 10))

    checkpoint_path = None
    reset_optimizer = False
    resume_peak_lr = None
    new_skills = None
    if continual_learning.get("enabled", False):
        checkpoint_path = resolve_path(continual_learning["checkpoint_path"])
        if not os.path.isfile(checkpoint_path):
            raise SystemExit(f"continual_learning.checkpoint_path not found: {checkpoint_path}")
        reset_optimizer = bool(continual_learning.get("reset_optimizer", False))
        # Warm-restart at a reduced peak LR. When unset, falls back to the
        # from-scratch peak_lr.
        resume_peak_lr = continual_learning.get("resume_peak_lr", None)
        if resume_peak_lr is not None:
            resume_peak_lr = float(resume_peak_lr)
        # Loss component(s) introduced in this phase: they keep early stopping
        # alive while the new skill is still descending.
        new_skills = continual_learning.get("new_skills", None)

    if rank0:
        os.makedirs(output_dir, exist_ok=True)
        print(f"\nOutput directory: {output_dir}\n")

        active_loss_terms = "_".join(
            alias for key, alias in LOSS_TERM_ALIASES.items()
            if float(loss_weights.get(key, 0)) > 0
        )
        name = f"{experiment_name}_{max_epochs}e_{active_loss_terms}_{timestamp_str}"
        print(f"Experiment name: {name}")

        if swanlab is not None:
            run_config = {
                "dataset": dataset_config,
                "model": model_config,
                "training": training_config,
                "loss_weights": loss_weights,
                "base_noise": {"mode": base_noise_mode},
                "seed": seed,
                "curriculum_phase": "resume_phase" if checkpoint_path else "scratch",
            }
            if checkpoint_path:
                run_config["resumed_from"] = checkpoint_path
            swanlab.init(
                project="FlowFloor",
                name=name,
                mode="local",
                config=run_config,
                logdir=os.path.join(output_dir, "swanlab_logs"),
            )
        else:
            print("swanlab not installed: metrics are printed but not logged.")

    if is_distributed:
        dist.barrier()

    device = f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu"
    if rank0:
        print(f"Using device: {device}  (world_size={world_size})")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(local_rank)}")
            print(f"  CUDA Version: {torch.version.cuda}")
        print()
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    # Different seed per rank, so DDP ranks draw different noise and timesteps.
    seed_everything(seed + local_rank)

    # =========================================================================
    # Load Dataset
    # =========================================================================
    if rank0:
        print("-" * 60)
        print("Loading Floorplan Dataset (block tokens)")
        print("-" * 60)

    max_blocks = int(model_config.get("max_blocks", 120))
    max_pins = int(model_config.get("max_pins", 500))

    dataset = FloorplanDatasetLite(ds_root=resolve_path(dataset_config["path"]))
    collate_fn = FloorplanCollate(max_blocks=max_blocks, max_pins=max_pins)

    batch_size = int(training_config.get("batch_size", 128))
    batch_size_eval = int(training_config.get("batch_size_eval", 1024))
    num_workers = int(training_config.get("dataloader_num_workers", 4))

    # Seeded split, identical across ranks and runs on the same filesystem
    # (the shard list is in glob order, see FloorplanDatasetLite).
    total_size = len(dataset)
    train_size = int((1.0 - float(training_config.get("val_fraction", 0.05))) * total_size)
    val_size = total_size - train_size
    split_generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size], generator=split_generator)

    train_sampler = (
        DistributedSampler(train_dataset, num_replicas=world_size, rank=local_rank, shuffle=True)
        if is_distributed
        else None
    )
    val_sampler = (
        DistributedSampler(val_dataset, num_replicas=world_size, rank=local_rank, shuffle=False)
        if is_distributed
        else None
    )

    loader_kwargs = dict(collate_fn=collate_fn, num_workers=num_workers, pin_memory=True,
                         persistent_workers=(num_workers > 0))
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=(train_sampler is None),
                              sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=batch_size_eval, shuffle=False,
                            sampler=val_sampler, **loader_kwargs)

    if rank0:
        print(f"  Loaded {len(dataset)} floorplan samples ({train_size} train / {val_size} val)")
        print(f"  Max blocks (padded): {max_blocks}")
        print(f"  Max pins (padded): {max_pins}")
        print()
        print("-" * 60)
        print("Training Lite Floorplan Flow Model (block tokens)")
        print("-" * 60)

    model = build_model(model_config, device)

    if rank0:
        print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
        print()

    start_time = time.time()
    best_checkpoint_path = os.path.join(output_dir, "best_checkpoint.pt") if rank0 else None
    model, train_losses, val_losses, loss_info = train_floorplan_flow(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        max_epochs=max_epochs,
        early_stopping_patience=int(training_config.get("early_stopping_patience", 10)),
        peak_lr=float(training_config.get("peak_lr", 0.0002)),
        min_lr=float(training_config.get("min_lr", 0.00002)),
        device=device,
        print_every=int(training_config.get("print_every", 1)),
        is_distributed=is_distributed,
        grad_clip=float(training_config.get("grad_clip", 1.0)),
        warmup_lr_proportion=float(training_config.get("warmup_lr_proportion", 0.1)),
        loss_weights=loss_weights,
        checkpoint_path=checkpoint_path,
        reset_optimizer=reset_optimizer,
        resume_peak_lr=resume_peak_lr,
        new_skills=new_skills,
        cfg_dropout_prob=float(training_config.get("cfg_dropout_prob", 0.0)),
        constraint_dropout_prob=float(training_config.get("constraint_dropout_prob", 0.0)),
        initial_state_max_batches=int(training_config.get("initial_state_max_batches", 0)),
        best_checkpoint_path=best_checkpoint_path,
        ema_decay=float(training_config.get("ema_decay", 0.0)),
        gradient_accumulation_steps=int(training_config.get("gradient_accumulation_steps", 1)),
        n_checkpoints_to_save=int(training_config.get("n_checkpoints_to_save", 0)),
        checkpoint_dir=output_dir if rank0 else None,
        base_noise_mode=base_noise_mode,
    )
    training_time = time.time() - start_time

    # =========================================================================
    # Visualization and Reporting (rank 0 only)
    # =========================================================================
    if rank0:
        print(f"\nBest model checkpoint saved to {best_checkpoint_path}")

        training_info = {
            "Model Parameters": sum(p.numel() for p in model.parameters()),
            "Max Epochs": max_epochs,
            "Epochs Run": loss_info["last_epoch"],
            "Base Noise": base_noise_mode,
            "Final Training Loss": train_losses[-1],
            "Final Validation Loss": val_losses[-1],
            "Training Time": training_time,
        }

        plot_training_loss(
            loss_info["batch_train_loss"],
            loss_info["batch_val_loss"],
            os.path.join(output_dir, "lite_floorplan_loss.png"),
            train_components=loss_info["train_components"],
            val_components=loss_info["val_components"],
            shard_train_batches_per_epoch=loss_info["plot_shard_train_batches"],
            shard_val_batches_per_epoch=loss_info["plot_shard_val_batches"],
            train_epoch_idx=loss_info["plot_train_epoch"],
            train_batch_idx=loss_info["plot_train_batch_idx"],
            val_epoch_idx=loss_info["plot_val_epoch"],
            val_batch_idx=loss_info["plot_val_batch_idx"],
        )

        print("\n" + "-" * 60)
        print("Generating experiment report...")
        print("-" * 60)
        generate_report(output_dir, training_info, config)

        if swanlab is not None and swanlab.get_run():
            swanlab.log({
                "eval/final_train_loss": training_info["Final Training Loss"],
                "eval/final_val_loss": training_info["Final Validation Loss"],
                "eval/training_time": training_info["Training Time"],
            })

        print("\n" + "=" * 60)
        print("Training complete! All outputs saved to:")
        print(f"  {output_dir}")
        print("=" * 60)

    if is_distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
