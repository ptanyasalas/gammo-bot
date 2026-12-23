"""Train Gammo Bot on CPU using a prepared gammo_dataset.npz file.

The policy head is trained with cross-entropy loss against encoded legal
moves, while the value head is trained with mean squared error against game
results from White's point of view (+1 White win, -1 Black win, 0 draw).
The best checkpoint by validation total loss is saved to gammo_bot.pth.
"""

from __future__ import annotations

import argparse
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, TensorDataset, random_split
from tqdm import tqdm

from model import (
    BOARD_SIZE,
    INPUT_CHANNELS,
    POLICY_SIZE,
    GammoNet,
    count_parameters,
)

DEFAULT_DATASET_PATH = Path("gammo_dataset.npz")
DEFAULT_MODEL_PATH = Path("gammo_bot.pth")
DEFAULT_BATCH_SIZE = 128
DEFAULT_LEARNING_RATE = 1e-3
DEFAULT_EPOCHS = 5
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_VALUE_LOSS_WEIGHT = 1.0
DEFAULT_VAL_FRACTION = 0.1
DEFAULT_SEED = 42


def default_num_threads() -> int:
    """Return a sensible default number of CPU threads (at most eight)."""
    return max(1, min(8, os.cpu_count() or 1))


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducible CPU runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path: Path) -> TensorDataset:
    """Load and validate boards, move targets, and results from a .npz file."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run 'python prepare_data.py' first to create it."
        )

    try:
        with np.load(path, allow_pickle=False) as data:
            missing = [
                name
                for name in ("boards", "move_indices", "results")
                if name not in data.files
            ]
            if missing:
                raise ValueError(
                    f"Dataset is missing required arrays: {', '.join(missing)}."
                )
            boards_array = np.asarray(data["boards"], dtype=np.float32)
            moves_array = np.asarray(data["move_indices"], dtype=np.int64)
            results_array = np.asarray(data["results"], dtype=np.float32)
    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(f"Could not load dataset from {path}: {exc}") from exc

    expected_board_shape = (INPUT_CHANNELS, BOARD_SIZE, BOARD_SIZE)
    if boards_array.ndim != 4 or boards_array.shape[1:] != expected_board_shape:
        raise ValueError(
            f"Expected boards with shape (N, {INPUT_CHANNELS}, {BOARD_SIZE}, "
            f"{BOARD_SIZE}), got {boards_array.shape}."
        )

    num_positions = boards_array.shape[0]
    if num_positions == 0:
        raise ValueError("Dataset is empty.")
    if moves_array.shape != (num_positions,):
        raise ValueError(
            f"Expected move_indices with shape ({num_positions},), "
            f"got {moves_array.shape}."
        )
    if results_array.shape != (num_positions,):
        raise ValueError(
            f"Expected results with shape ({num_positions},), "
            f"got {results_array.shape}."
        )
    if np.any(moves_array < 0) or np.any(moves_array >= POLICY_SIZE):
        raise ValueError(
            f"move_indices must be in the range [0, {POLICY_SIZE - 1}]."
        )

    return TensorDataset(
        torch.from_numpy(np.ascontiguousarray(boards_array)),
        torch.from_numpy(np.ascontiguousarray(moves_array)),
        torch.from_numpy(np.ascontiguousarray(results_array)),
    )


def split_dataset(
    dataset: Dataset,
    val_fraction: float,
    seed: int,
) -> tuple[Dataset, Dataset | None]:
    """Split a dataset into training and validation subsets."""
    num_positions = len(dataset)
    if val_fraction <= 0.0 or num_positions < 2:
        return dataset, None

    val_size = max(1, int(num_positions * val_fraction))
    val_size = min(val_size, num_positions - 1)
    train_size = num_positions - val_size

    generator = torch.Generator().manual_seed(seed)
    train_subset, val_subset = random_split(
        dataset,
        [train_size, val_size],
        generator=generator,
    )
    return train_subset, val_subset


def _summarize_totals(
    total_loss_sum: float,
    policy_loss_sum: float,
    value_loss_sum: float,
    correct: int,
    seen: int,
) -> dict[str, float]:
    """Convert accumulated batch totals into sample-weighted epoch metrics."""
    if seen == 0:
        raise RuntimeError("Cannot compute metrics for an empty data loader.")
    return {
        "loss": total_loss_sum / seen,
        "policy_loss": policy_loss_sum / seen,
        "value_loss": value_loss_sum / seen,
        "accuracy": correct / seen,
    }


def train_one_epoch(
    model: GammoNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    cross_entropy: nn.CrossEntropyLoss,
    mse_loss: nn.MSELoss,
    value_loss_weight: float,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    show_progress: bool,
) -> dict[str, float]:
    """Train for one epoch and return sample-weighted loss and accuracy metrics."""
    model.train()
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    correct = 0
    seen = 0

    progress = tqdm(
        loader,
        desc=f"Epoch {epoch:02d}/{total_epochs:02d}",
        unit="batch",
        leave=False,
        disable=not show_progress,
    )
    try:
        for boards, move_targets, value_targets in progress:
            boards = boards.to(device)
            move_targets = move_targets.to(device)
            value_targets = value_targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            policy_logits, predicted_values = model(boards)

            policy_loss = cross_entropy(policy_logits, move_targets)
            value_loss = mse_loss(predicted_values.squeeze(-1), value_targets)
            loss = policy_loss + value_loss_weight * value_loss

            loss.backward()
            optimizer.step()

            batch_size = boards.size(0)
            total_loss_sum += float(loss.item()) * batch_size
            policy_loss_sum += float(policy_loss.item()) * batch_size
            value_loss_sum += float(value_loss.item()) * batch_size
            correct += int(
                (policy_logits.argmax(dim=1) == move_targets).sum().item()
            )
            seen += batch_size

            if show_progress:
                progress.set_postfix(
                    loss=f"{total_loss_sum / max(seen, 1):.4f}",
                    accuracy=f"{100.0 * correct / max(seen, 1):.2f}%",
                )
    finally:
        progress.close()

    return _summarize_totals(
        total_loss_sum,
        policy_loss_sum,
        value_loss_sum,
        correct,
        seen,
    )


@torch.no_grad()
def evaluate(
    model: GammoNet,
    loader: DataLoader,
    cross_entropy: nn.CrossEntropyLoss,
    mse_loss: nn.MSELoss,
    value_loss_weight: float,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate a model and return sample-weighted loss and accuracy metrics."""
    model.eval()
    total_loss_sum = 0.0
    policy_loss_sum = 0.0
    value_loss_sum = 0.0
    correct = 0
    seen = 0

    for boards, move_targets, value_targets in loader:
        boards = boards.to(device)
        move_targets = move_targets.to(device)
        value_targets = value_targets.to(device)

        policy_logits, predicted_values = model(boards)
        policy_loss = cross_entropy(policy_logits, move_targets)
        value_loss = mse_loss(predicted_values.squeeze(-1), value_targets)
        loss = policy_loss + value_loss_weight * value_loss

        batch_size = boards.size(0)
        total_loss_sum += float(loss.item()) * batch_size
        policy_loss_sum += float(policy_loss.item()) * batch_size
        value_loss_sum += float(value_loss.item()) * batch_size
        correct += int((policy_logits.argmax(dim=1) == move_targets).sum().item())
        seen += batch_size

    return _summarize_totals(
        total_loss_sum,
        policy_loss_sum,
        value_loss_sum,
        correct,
        seen,
    )


def main(argv: list[str] | None = None) -> int:
    """Run CPU training from the command line."""
    parser = argparse.ArgumentParser(
        description="Train Gammo Bot on CPU using a prepared dataset."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help=(
            "Dataset .npz path "
            f"(default: {DEFAULT_DATASET_PATH.name} in the current directory)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=(
            "Model weights output path "
            f"(default: {DEFAULT_MODEL_PATH.name} in the current directory)."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=DEFAULT_EPOCHS,
        help=f"Number of training epochs (default: {DEFAULT_EPOCHS}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Training batch size (default: {DEFAULT_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=DEFAULT_LEARNING_RATE,
        help=f"AdamW learning rate (default: {DEFAULT_LEARNING_RATE}).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help=f"AdamW weight decay (default: {DEFAULT_WEIGHT_DECAY}).",
    )
    parser.add_argument(
        "--value-loss-weight",
        type=float,
        default=DEFAULT_VALUE_LOSS_WEIGHT,
        help=(
            "Weight of the MSE value loss in the total loss "
            f"(default: {DEFAULT_VALUE_LOSS_WEIGHT})."
        ),
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=DEFAULT_VAL_FRACTION,
        help=(
            "Fraction of positions held out for validation; use 0 to disable "
            f"the split (default: {DEFAULT_VAL_FRACTION})."
        ),
    )
    parser.add_argument(
        "--num-threads",
        type=int,
        default=default_num_threads(),
        help=(
            "Number of PyTorch CPU threads "
            f"(default: {default_num_threads()})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Random seed (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--no-progress",
        action="store_true",
        help="Disable the per-batch progress bar.",
    )
    args = parser.parse_args(argv)

    if args.epochs < 1:
        parser.error("--epochs must be at least 1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.lr <= 0.0:
        parser.error("--lr must be positive.")
    if args.weight_decay < 0.0:
        parser.error("--weight-decay must be non-negative.")
    if args.value_loss_weight < 0.0:
        parser.error("--value-loss-weight must be non-negative.")
    if not 0.0 <= args.val_fraction < 1.0:
        parser.error("--val-fraction must be in the range [0.0, 1.0).")
    if args.num_threads < 1:
        parser.error("--num-threads must be at least 1.")

    torch.set_num_threads(args.num_threads)
    device = torch.device("cpu")
    seed_everything(args.seed)

    try:
        dataset = load_dataset(args.dataset)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    train_subset, val_subset = split_dataset(
        dataset,
        args.val_fraction,
        args.seed,
    )
    eval_subset = val_subset if val_subset is not None else train_subset
    eval_label = "validation" if val_subset is not None else "train-eval"

    train_loader = DataLoader(
        train_subset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(args.seed),
    )
    eval_loader = DataLoader(
        eval_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = GammoNet().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    cross_entropy = nn.CrossEntropyLoss()
    mse_loss = nn.MSELoss()

    print("Gammo Bot training")
    print(f"Device: CPU ({args.num_threads} thread(s))")
    if val_subset is not None:
        split_text = (
            f"{len(train_subset):,} train / {len(val_subset):,} validation positions"
        )
    else:
        split_text = (
            f"{len(train_subset):,} positions "
            "(validation split disabled; evaluating on training data)"
        )
    print(f"Dataset: {args.dataset} ({split_text})")
    print(f"Model parameters: {count_parameters(model):,}")
    print(f"Epochs: {args.epochs}; batch size: {args.batch_size}; learning rate: {args.lr}")
    print(
        "Loss: CrossEntropyLoss (policy) + "
        f"{args.value_loss_weight:g} * MSELoss (value)"
    )
    print()

    output_path = args.output
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Error: cannot create output directory for {output_path}: {exc}")
        return 1

    best_eval_loss = float("inf")
    best_epoch = 0
    best_accuracy = 0.0

    for epoch in range(1, args.epochs + 1):
        started_at = time.perf_counter()

        train_metrics = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            cross_entropy=cross_entropy,
            mse_loss=mse_loss,
            value_loss_weight=args.value_loss_weight,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
            show_progress=not args.no_progress,
        )
        eval_metrics = evaluate(
            model=model,
            loader=eval_loader,
            cross_entropy=cross_entropy,
            mse_loss=mse_loss,
            value_loss_weight=args.value_loss_weight,
            device=device,
        )
        elapsed = time.perf_counter() - started_at

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train policy loss {train_metrics['policy_loss']:.4f}, "
            f"value loss {train_metrics['value_loss']:.4f}, "
            f"top-1 accuracy {train_metrics['accuracy']:.2%} | "
            f"{eval_label} policy loss {eval_metrics['policy_loss']:.4f}, "
            f"value loss {eval_metrics['value_loss']:.4f}, "
            f"top-1 accuracy {eval_metrics['accuracy']:.2%} | "
            f"{elapsed:.1f}s",
            flush=True,
        )

        if eval_metrics["loss"] < best_eval_loss:
            best_eval_loss = eval_metrics["loss"]
            best_epoch = epoch
            best_accuracy = eval_metrics["accuracy"]
            try:
                torch.save(model.state_dict(), output_path)
            except OSError as exc:
                print(f"Error: could not save model to {output_path}: {exc}")
                return 1
            print(
                f"  New best model saved to {output_path} "
                f"({eval_label} total loss {best_eval_loss:.4f}, "
                f"top-1 accuracy {best_accuracy:.2%}).",
                flush=True,
            )

    print()
    print(
        f"Training complete. Best epoch: {best_epoch}/{args.epochs} "
        f"({eval_label} total loss {best_eval_loss:.4f}, "
        f"top-1 accuracy {best_accuracy:.2%})."
    )
    print(f"Best model weights saved to: {output_path}")
    print("Next step: python play.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
