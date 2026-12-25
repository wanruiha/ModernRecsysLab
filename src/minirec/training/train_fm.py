from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from minirec.data.dataset import (
    ALL_DENSE_COLS,
    CriteoDataset,
)

from minirec.models.fm_model import FactorizationMachine

from minirec.training.train_lr import (
    BATCH_SIZE,
    DEVICE,
    LEARNING_RATE,
    RANDOM_SEED,
    evaluate,
    train_one_epoch,
)

from minirec.training.tune_lr import (
    EarlyStopping,
    prepare_datasets,
)


# ============================================================
# Configuration
# ============================================================

FIRST_ORDER_L2 = 1e-4

SECOND_ORDER_L2_GRID = [
    3e-3,
    1e-2,
    3e-2,
]

EMBEDDING_DIM = 8
INIT_STD = 0.01

PATIENCE = 5
MAX_EPOCHS = 20

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "fm"


# ============================================================
# CORE 1 — Optimizer Parameter Groups
# ============================================================

def build_optimizer(
    model: FactorizationMachine,
    first_l2: float,
    second_l2: float,
) -> torch.optim.Adam:
    """
    Build an Adam optimizer with independent regularization.

    Group 1: Dense weights and bias
    Group 2: First-order embeddings
    Group 3: Second-order embeddings
    """

    if first_l2 < 0 or second_l2 < 0:
        raise ValueError("L2 coefficients must be nonnegative")

    # TODO 1:
    # Select only dense linear weights and bias.
    dense_params = model.linear.dense_linear.parameters()

    # TODO 2:
    # Select only first-order embedding parameters.
    first_params = model.linear.embeddings.parameters()

    # TODO 3:
    # Select only second-order embedding parameters.
    second_params = model.embeddings.parameters()

    if any(
        p is Ellipsis
        for p in (dense_params, first_params, second_params)
    ):
        raise NotImplementedError("Complete TODO 1-3")

    optimizer = torch.optim.Adam(
        [
            {
                "params": dense_params,
                "weight_decay": 0.0,
            },
            {
                "params": first_params,
                "weight_decay": first_l2,
            },
            {
                "params": second_params,
                "weight_decay": second_l2,
            },
        ],
        lr=LEARNING_RATE,
    )

    return optimizer


# ============================================================
# CORE 2 — Single Experiment
# ============================================================

def run_trial(
    train_dataset: CriteoDataset,
    val_dataset: CriteoDataset,
    cardinalities: list[int],
    initial_ctr: float,
    second_l2: float,
) -> dict[str, Any]:
    """Train a fresh FM model with a given second-order L2."""

    # Reset random state
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    generator = torch.Generator()
    generator.manual_seed(RANDOM_SEED)

    # --------------------------------------------------------
    # DataLoader
    # --------------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # --------------------------------------------------------
    # Model initialization
    # --------------------------------------------------------

    model_config = {
        "num_dense": len(ALL_DENSE_COLS),
        "cardinalities": cardinalities,
        "initial_ctr": initial_ctr,
        "embedding_dim": EMBEDDING_DIM,
        "init_std": INIT_STD,
    }

    model = FactorizationMachine(
        **model_config
    ).to(DEVICE)

    optimizer = build_optimizer(
        model=model,
        first_l2=FIRST_ORDER_L2,
        second_l2=second_l2,
    )

    criterion = nn.BCEWithLogitsLoss()

    early_stopping = EarlyStopping(
        patience=PATIENCE,
    )

    # --------------------------------------------------------
    # Model information
    # --------------------------------------------------------

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\n=================================")
    print(f"Embedding dimension: {EMBEDDING_DIM}")
    print(f"First-order L2: {FIRST_ORDER_L2}")
    print(f"Second-order L2: {second_l2}")
    print(f"Parameters: {num_params:,}")
    print("=================================")

    print(
        f"{'Epoch':>6}"
        f"{'Train BCE':>12}"
        f"{'Val AUC':>12}"
        f"{'Val Loss':>12}"
        f"{'Val pCTR':>12}"
        f"{'Patience':>12}"
    )

    # --------------------------------------------------------
    # Training loop
    # --------------------------------------------------------

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE,
        )

        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        if not all(
            np.isfinite(value)
            for value in (train_loss, *val_metrics.values())
        ):
            raise FloatingPointError(
                f"Non-finite metric at epoch {epoch}"
            )

        should_stop = early_stopping.step(
            model=model,
            epoch=epoch,
            val_metrics=val_metrics,
        )

        print(
            f"{epoch:>6}"
            f"{train_loss:>12.6f}"
            f"{val_metrics['auc']:>12.6f}"
            f"{val_metrics['logloss']:>12.6f}"
            f"{val_metrics['predicted_ctr']:>12.4%}"
            f"{early_stopping.patience_counter:>12}"
        )

        if should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    # --------------------------------------------------------
    # Restore best model
    # --------------------------------------------------------

    early_stopping.restore_best_model(model)

    best_metrics = evaluate(
        model,
        val_loader,
        criterion,
        DEVICE,
    )

    assert abs(
        best_metrics["auc"] - early_stopping.best_auc
    ) < 1e-7

    # --------------------------------------------------------
    # Interaction Ablation
    # --------------------------------------------------------

    # Evaluate the same model without FM interaction.
    # Only use its jointly trained first-order branch.

    linear_metrics = evaluate(
        model.linear,
        val_loader,
        criterion,
        DEVICE,
    )

    interaction_delta = (
        best_metrics["auc"] - linear_metrics["auc"]
    )

    print("\n----- Interaction Ablation -----")

    print(
        f"Full FM AUC: "
        f"{best_metrics['auc']:.6f}"
    )

    print(
        f"First-order Only AUC: "
        f"{linear_metrics['auc']:.6f}"
    )

    print(
        f"Interaction Delta AUC: "
        f"{interaction_delta:+.6f}"
    )

    # --------------------------------------------------------
    # Save checkpoint
    # --------------------------------------------------------

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    checkpoint_path = (
        CHECKPOINT_DIR
        / f"fm_k{EMBEDDING_DIM}_l2_{second_l2:g}.pt"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "config": model_config,
            "first_l2": FIRST_ORDER_L2,
            "second_l2": second_l2,
            "seed": RANDOM_SEED,
            "best_epoch": early_stopping.best_epoch,
            "val_auc": float(best_metrics["auc"]),
            "val_logloss": float(best_metrics["logloss"]),
        },
        checkpoint_path,
    )

    assert checkpoint_path.exists()

    return {
        "second_l2": second_l2,
        "best_epoch": early_stopping.best_epoch,
        "val_auc": best_metrics["auc"],
        "val_logloss": best_metrics["logloss"],
        "val_pctr": best_metrics["predicted_ctr"],
        "linear_auc": linear_metrics["auc"],
        "interaction_delta": interaction_delta,
        "checkpoint": str(checkpoint_path),
    }


# ============================================================
# TEST 1 — Optimizer Parameter Groups
# ============================================================

def test_optimizer() -> None:
    """Verify parameter identities, coverage and L2 assignment."""

    torch.manual_seed(42)

    model = FactorizationMachine(
        num_dense=2,
        cardinalities=[5, 6, 7],
        initial_ctr=0.03,
        embedding_dim=4,
    )

    for first_l2, second_l2 in [
        (1e-4, 1e-5),
        (2e-5, 0.0),
        (0.0, 1e-3),
    ]:

        optimizer = build_optimizer(
            model,
            first_l2,
            second_l2,
        )

        expected_groups = [
            (model.linear.dense_linear, 0.0),
            (model.linear.embeddings, first_l2),
            (model.embeddings, second_l2),
        ]

        assert len(optimizer.param_groups) == 3

        seen: set[int] = set()

        for group, (module, strength) in zip(
            optimizer.param_groups,
            expected_groups,
        ):

            actual_ids = {
                id(p) for p in group["params"]
            }

            expected_ids = {
                id(p) for p in module.parameters()
            }

            # Correct parameter group
            assert actual_ids == expected_ids

            # No duplicate parameters within group
            assert len(actual_ids) == len(group["params"])

            # No overlap between different groups
            assert actual_ids.isdisjoint(seen)

            seen.update(actual_ids)

            # Correct regularization strength
            assert group["weight_decay"] == strength

            # Correct learning rate
            assert group["lr"] == LEARNING_RATE

        # Every model parameter must be optimized
        all_parameter_ids = {
            id(p) for p in model.parameters()
        }

        assert seen == all_parameter_ids

    # Invalid regularization
    try:
        build_optimizer(model, 0.0, -1e-4)
    except ValueError:
        pass
    else:
        raise AssertionError("Negative L2 accepted")

    print("✅ Optimizer parameter group tests passed")


# ============================================================
# TEST 2 — Training Step
# ============================================================

def test_training_step() -> None:
    """Verify that all three parameter groups receive updates."""

    torch.manual_seed(42)

    model = FactorizationMachine(
        num_dense=2,
        cardinalities=[5, 6, 7],
        initial_ctr=0.03,
        embedding_dim=4,
    )

    optimizer = build_optimizer(
        model,
        first_l2=0.0,
        second_l2=0.0,
    )

    dense = torch.tensor([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    sparse = torch.tensor([
        [2, 3, 4],
        [3, 4, 5],
    ])

    labels = torch.tensor([1.0, 0.0])

    # Snapshot parameters before training
    before = [
        [
            p.detach().clone()
            for p in group["params"]
        ]
        for group in optimizer.param_groups
    ]

    optimizer.zero_grad()

    logits = model(dense, sparse)

    loss = nn.BCEWithLogitsLoss()(
        logits,
        labels,
    )

    assert torch.isfinite(loss)

    loss.backward()

    optimizer.step()

    # Every parameter group should have at least one update
    for group, saved_params in zip(
        optimizer.param_groups,
        before,
    ):

        updated = any(
            not torch.equal(param, old_param)
            for param, old_param in zip(
                group["params"],
                saved_params,
            )
        )

        assert updated, "Parameter group was not updated"

    print("✅ Training step test passed")


# ============================================================
# TEST 3 — Checkpoint Verification
# ============================================================

def test_checkpoint(
    result: dict[str, Any],
    val_dataset: CriteoDataset,
) -> None:
    """Reload the best checkpoint and verify validation metrics."""

    checkpoint = torch.load(
        result["checkpoint"],
        map_location="cpu",
        weights_only=True,
    )

    model = FactorizationMachine(
        **checkpoint["config"]
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(DEVICE)
    model.eval()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    metrics = evaluate(
        model,
        val_loader,
        nn.BCEWithLogitsLoss(),
        DEVICE,
    )

    assert abs(
        metrics["auc"] - result["val_auc"]
    ) < 1e-6

    assert abs(
        metrics["logloss"] - result["val_logloss"]
    ) < 1e-6

    print("✅ Checkpoint verification passed")


# ============================================================
# MAIN — Grid Search
# ============================================================

def main() -> None:
    """Run FM grid search and evaluate interaction contribution."""

    print("===== Unit Tests =====")

    test_optimizer()
    test_training_step()

    print("\n===== Preparing Data =====")

    (
        train_dataset,
        val_dataset,
        _,
        cardinalities,
        initial_ctr,
    ) = prepare_datasets()

    print(f"Train samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")

    # Grid Search
    results = []

    for second_l2 in SECOND_ORDER_L2_GRID:

        result = run_trial(
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            cardinalities=cardinalities,
            initial_ctr=initial_ctr,
            second_l2=second_l2,
        )

        results.append(result)

    # Select model by validation AUC
    results.sort(
        key=lambda r: r["val_auc"],
        reverse=True,
    )

    # Verify experiment coverage
    assert len(results) == len(SECOND_ORDER_L2_GRID)

    assert {
        result["second_l2"] for result in results
    } == set(SECOND_ORDER_L2_GRID)

    # Print summary
    print("\n===== FM Grid Search Summary =====")

    print(
        f"{'Second L2':>12}"
        f"{'Epoch':>8}"
        f"{'Val AUC':>12}"
        f"{'Val Loss':>12}"
        f"{'Val pCTR':>12}"
        f"{'Linear AUC':>14}"
        f"{'Delta AUC':>12}"
    )

    for result in results:

        print(
            f"{result['second_l2']:>12g}"
            f"{result['best_epoch']:>8}"
            f"{result['val_auc']:>12.6f}"
            f"{result['val_logloss']:>12.6f}"
            f"{result['val_pctr']:>12.4%}"
            f"{result['linear_auc']:>14.6f}"
            f"{result['interaction_delta']:>+12.6f}"
        )

    best_result = results[0]

    print("\n===== Best FM Model =====")

    print(
        f"Second-order L2: "
        f"{best_result['second_l2']}"
    )

    print(
        f"Best epoch: "
        f"{best_result['best_epoch']}"
    )

    print(
        f"Validation AUC: "
        f"{best_result['val_auc']:.6f}"
    )

    print(
        f"Checkpoint: "
        f"{best_result['checkpoint']}"
    )

    # Verify best checkpoint
    test_checkpoint(
        best_result,
        val_dataset,
    )

    print("\n✅ All FM experiments completed!")


if __name__ == "__main__":
    main()