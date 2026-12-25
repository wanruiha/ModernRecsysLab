import copy
import numpy as np
import torch
import torch.nn as nn

from pathlib import Path
from torch.utils.data import DataLoader

from minirec.training.train_lr import (
    train_one_epoch,
    evaluate,
    DEVICE,
    BATCH_SIZE,
    LEARNING_RATE,
    RANDOM_SEED,
)

from minirec.data.criteo import (
    DATA_PATH,
    DENSE_COLS,
    SPARSE_COLS,
    load_criteo,
    split_criteo,
)

from minirec.data.dataset import (
    CriteoDataset,
    ALL_DENSE_COLS,
)

from minirec.data.preprocessing import CriteoPreprocessor
from minirec.models.lr import LogisticRegression


# ============================================================
# Configuration
# ============================================================

WEIGHT_DECAYS = [
    0.0,
    1e-6,
    1e-5,
    1e-4,
    1e-3,
]

MAX_EPOCHS = 20
PATIENCE = 5

PROJECT_ROOT = Path(__file__).resolve().parents[3]

CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints" / "lr"

ExperimentResult = dict[str, float | int | str]


# ============================================================
# Data Preparation — Provided
# ============================================================

def prepare_datasets() -> tuple[
    CriteoDataset,
    CriteoDataset,
    CriteoDataset,
    list[int],
    float,
]:
    """Prepare datasets using training-only preprocessing."""

    df = load_criteo(DATA_PATH)

    train_df, val_df, test_df = split_criteo(df)

    preprocessor = CriteoPreprocessor(
        dense_cols=DENSE_COLS,
        sparse_cols=SPARSE_COLS,
    )

    preprocessor.fit(train_df)

    train_dataset = CriteoDataset(
        preprocessor.transform(train_df)
    )

    val_dataset = CriteoDataset(
        preprocessor.transform(val_df)
    )

    test_dataset = CriteoDataset(
        preprocessor.transform(test_df)
    )

    assert preprocessor.vocabs is not None

    cardinalities = [
        len(preprocessor.vocabs[col]) + 2
        for col in SPARSE_COLS
    ]

    initial_ctr = float(train_df["label"].mean())

    return (
        train_dataset,
        val_dataset,
        test_dataset,
        cardinalities,
        initial_ctr,
    )


# ============================================================
# CORE 1 — Optimizer
# ============================================================

def build_optimizer(
    model: LogisticRegression,
    weight_decay: float,
) -> torch.optim.Optimizer:
    """Apply L2 regularization to embedding parameters only."""

    optimizer = torch.optim.Adam(
        [
            {
                # Dense parameters without regularization
                "params": model.dense_linear.parameters(),
                "weight_decay": 0.0
            },
            {
                # Embedding parameters with L2 regularization
                "params": model.embeddings.parameters(),
                "weight_decay": weight_decay,
            },
        ],
        lr=LEARNING_RATE,
    )

    return optimizer


# ============================================================
# CORE 2 — Early Stopping
# ============================================================

class EarlyStopping:

    def __init__(self, patience: int) -> None:
        """Initialize early stopping state."""

        if patience < 1:
            raise ValueError("patience must be positive")

        self.patience = patience

        self.best_auc = -float("inf")
        self.best_epoch = 0

        self.best_state: dict[str, torch.Tensor] | None = None
        self.best_metrics: dict[str, float] | None = None

        self.patience_counter = 0

    def step(
        self,
        model: nn.Module,
        epoch: int,
        val_metrics: dict[str, float],
    ) -> bool:
        """
        Update early stopping state after validation.

        Returns:
            True if training should stop.
            False otherwise.
        """

        # TODO 3:
        # Determine whether the current validation AUC
        # is strictly better than the historical best.

        if val_metrics['auc'] > self.best_auc:

            # TODO 4:
            # Update best_auc, best_epoch and best_metrics.
            # Save an independent copy of val_metrics.
            self.best_auc = val_metrics['auc']
            self.best_epoch = epoch
            self.best_metrics = val_metrics.copy()

            # TODO 5:
            # Save an independent snapshot of model weights.
            # Hint: copy.deepcopy(model.state_dict())
            self.best_state = copy.deepcopy(model.state_dict())


            # TODO 6:
            # Reset patience counter.
            self.patience_counter = 0

        else:

            # TODO 7:
            # Increment patience counter.
            self.patience_counter += 1

        # TODO 8:
        # Return True if patience has been exhausted.
        # Otherwise return False.

        return self.patience_counter >= self.patience

    def restore_best_model(
        self,
        model: nn.Module,
    ) -> None:
        """Restore the best model found during training."""

        if self.best_state is None:
            raise RuntimeError("No checkpoint available")

        model.load_state_dict(self.best_state)


# ============================================================
# Single Experiment — Provided
# ============================================================

def run_experiment(
    train_dataset: CriteoDataset,
    val_dataset: CriteoDataset,
    cardinalities: list[int],
    initial_ctr: float,
    weight_decay: float,
) -> ExperimentResult:
    """Train one LR configuration with early stopping."""

    # Reset random state for fair comparison
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    # Initialize a fresh model for each experiment
    model = LogisticRegression(
        num_dense=len(ALL_DENSE_COLS),
        cardinalities=cardinalities,
        initial_ctr=initial_ctr,
    ).to(DEVICE)

    criterion = nn.BCEWithLogitsLoss()

    optimizer = build_optimizer(
        model=model,
        weight_decay=weight_decay,
    )

    early_stopping = EarlyStopping(
        patience=PATIENCE,
    )

    print(f"\n===== Weight Decay: {weight_decay} =====")

    print(
        f"{'Epoch':>6}"
        f"{'Train AUC':>12}"
        f"{'Val AUC':>12}"
        f"{'Val Loss':>12}"
        f"{'Val pCTR':>12}"
        f"{'Patience':>12}"
    )

    for epoch in range(1, MAX_EPOCHS + 1):

        # Train one epoch
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE,
        )

        # Evaluate training data
        train_metrics = evaluate(
            model,
            train_loader,
            criterion,
            DEVICE,
        )

        # Evaluate validation data
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        # Check early stopping
        should_stop = early_stopping.step(
            model=model,
            epoch=epoch,
            val_metrics=val_metrics,
        )

        print(
            f"{epoch:>6}"
            f"{train_metrics['auc']:>12.6f}"
            f"{val_metrics['auc']:>12.6f}"
            f"{val_metrics['logloss']:>12.6f}"
            f"{val_metrics['predicted_ctr']:>12.4%}"
            f"{early_stopping.patience_counter:>12}"
        )

        if should_stop:
            print(f"Early stopping at epoch {epoch}")
            break

    # Restore best checkpoint
    early_stopping.restore_best_model(model)

    assert early_stopping.best_state is not None
    assert early_stopping.best_metrics is not None

    best_metrics = early_stopping.best_metrics

    # Validate restored model
    restored_metrics = evaluate(
        model,
        val_loader,
        criterion,
        DEVICE,
    )

    assert abs(
        restored_metrics["auc"] - early_stopping.best_auc
    ) < 1e-7

    assert abs(
        restored_metrics["logloss"] - best_metrics["logloss"]
    ) < 1e-6

    # Save model checkpoint
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = (
        CHECKPOINT_DIR / f"lr_wd_{weight_decay}.pt"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "num_dense": len(ALL_DENSE_COLS),
            "cardinalities": cardinalities,
            "initial_ctr": initial_ctr,
            "weight_decay": weight_decay,
            "best_epoch": early_stopping.best_epoch,
            "val_auc": early_stopping.best_auc,
            "val_logloss": best_metrics["logloss"],
        },
        checkpoint_path,
    )

    assert checkpoint_path.exists()

    print(f"Best epoch: {early_stopping.best_epoch}")
    print(f"Best AUC: {early_stopping.best_auc:.6f}")

    return {
        "weight_decay": weight_decay,
        "best_epoch": early_stopping.best_epoch,
        "val_auc": early_stopping.best_auc,
        "val_logloss": best_metrics["logloss"],
        "val_pctr": best_metrics["predicted_ctr"],
        "checkpoint": str(checkpoint_path),
    }


# ============================================================
# CORE 3 — Grid Search
# ============================================================

def grid_search(
    train_dataset: CriteoDataset,
    val_dataset: CriteoDataset,
    cardinalities: list[int],
    initial_ctr: float,
) -> list[ExperimentResult]:
    """
    Run all weight decay experiments.

    Return results sorted by validation AUC,
    from highest to lowest.
    """

    results: list[ExperimentResult] = []

    for weight_decay in WEIGHT_DECAYS:

        # TODO 9:
        # Run an independent experiment for each
        # weight_decay configuration.
        #
        # Call run_experiment() and append its result
        # to the results list.
        #
        # Each experiment must start from a fresh model.

        results.append(
            run_experiment(train_dataset, val_dataset, cardinalities, initial_ctr, weight_decay)
        )



    # TODO 10:
    # Sort results by validation AUC in descending order.
    #
    # Hint:
    # results.sort(
    #     key=lambda result: float(result["..."]),
    #     reverse=...
    # )

    results.sort(
        key=lambda result: float(result["val_auc"]),
        reverse=True
    )


    return results


# ============================================================
# TEST — Optimizer
# ============================================================

def test_optimizer() -> None:
    """Verify optimizer parameter groups and regularization."""

    model = LogisticRegression(
        num_dense=2,
        cardinalities=[5, 6],
        initial_ctr=0.03,
    )

    optimizer = build_optimizer(
        model=model,
        weight_decay=1e-4,
    )

    assert isinstance(optimizer, torch.optim.Adam)

    assert len(optimizer.param_groups) == 2

    dense_group = optimizer.param_groups[0]
    sparse_group = optimizer.param_groups[1]

    # Correct regularization strengths
    assert dense_group["weight_decay"] == 0.0
    assert sparse_group["weight_decay"] == 1e-4

    # Correct learning rate
    assert dense_group["lr"] == LEARNING_RATE
    assert sparse_group["lr"] == LEARNING_RATE

    # Correct parameter assignment
    dense_ids = {
        id(p) for p in model.dense_linear.parameters()
    }

    sparse_ids = {
        id(p) for p in model.embeddings.parameters()
    }

    assert {
        id(p) for p in dense_group["params"]
    } == dense_ids

    assert {
        id(p) for p in sparse_group["params"]
    } == sparse_ids

    # Ensure no overlapping parameters
    assert dense_ids.isdisjoint(sparse_ids)

    # Ensure every parameter is optimized
    assert dense_ids | sparse_ids == {
        id(p) for p in model.parameters()
    }

    print("✅ Optimizer tests passed")


# ============================================================
# TEST — Early Stopping
# ============================================================

def test_early_stopping() -> None:
    """Verify improvement, patience and checkpoint restoration."""

    model = nn.Linear(1, 1, bias=False)

    stopper = EarlyStopping(patience=3)

    # Simulated validation AUC
    auc_history = [
        0.70,
        0.73,
        0.71,
        0.74,
        0.72,
        0.73,
        0.74,
        0.76,
    ]

    expected_counters = [0, 0, 1, 0, 1, 2, 3]

    stopped_epoch = 0

    for epoch, auc in enumerate(auc_history, start=1):

        # Simulate model parameter updates
        with torch.no_grad():
            model.weight.fill_(float(epoch))

        metrics = {
            "auc": auc,
            "logloss": 0.15,
        }

        should_stop = stopper.step(
            model=model,
            epoch=epoch,
            val_metrics=metrics,
        )

        assert isinstance(should_stop, bool)

        assert (
            stopper.patience_counter
            == expected_counters[epoch - 1]
        )

        if should_stop:
            stopped_epoch = epoch
            break

    # Training should stop at epoch 7
    assert stopped_epoch == 7

    # Best model should be from epoch 4
    assert stopper.best_epoch == 4
    assert stopper.best_auc == 0.74

    # Current model still contains epoch 7 weights
    assert model.weight.item() == 7.0

    # Restore epoch 4 weights
    stopper.restore_best_model(model)

    assert model.weight.item() == 4.0

    # Verify checkpoint is independent
    with torch.no_grad():
        model.weight.fill_(999.0)

    stopper.restore_best_model(model)

    assert model.weight.item() == 4.0

    print("✅ Early stopping tests passed")


def test_early_stopping_edge_cases() -> None:
    """Verify boundary conditions and metric isolation."""

    model = nn.Linear(1, 1)

    # Invalid patience
    try:
        EarlyStopping(patience=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError")

    # Restore before training
    stopper = EarlyStopping(patience=1)

    try:
        stopper.restore_best_model(model)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError")

    # First epoch should establish a checkpoint
    metrics = {
        "auc": 0.70,
        "logloss": 0.13,
    }

    assert stopper.step(model, 1, metrics) is False

    # Mutating original metrics must not change saved metrics
    metrics["auc"] = 0.99

    assert stopper.best_metrics is not None
    assert stopper.best_metrics["auc"] == 0.70

    # Equal AUC is not an improvement
    assert stopper.step(
        model,
        2,
        {"auc": 0.70, "logloss": 0.12},
    ) is True

    assert stopper.best_epoch == 1

    print("✅ Early stopping edge case tests passed")


# ============================================================
# TEST — Grid Search Results
# ============================================================

def test_grid_search_results(
    results: list[ExperimentResult],
) -> None:
    """Verify experiment coverage, ordering and checkpoints."""

    assert len(results) == len(WEIGHT_DECAYS)

    actual_weight_decays = {
        float(result["weight_decay"])
        for result in results
    }

    assert actual_weight_decays == set(WEIGHT_DECAYS)

    for i, result in enumerate(results):

        auc = float(result["val_auc"])
        loss = float(result["val_logloss"])
        pctr = float(result["val_pctr"])

        assert 0 <= auc <= 1
        assert np.isfinite(loss)
        assert loss >= 0
        assert 0 <= pctr <= 1

        assert 1 <= int(result["best_epoch"]) <= MAX_EPOCHS

        checkpoint_path = Path(str(result["checkpoint"]))

        assert checkpoint_path.exists()

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        assert checkpoint["val_auc"] == auc
        assert checkpoint["weight_decay"] == result["weight_decay"]

        if i > 0:
            previous_auc = float(results[i - 1]["val_auc"])
            assert previous_auc >= auc

    print("✅ Grid search integration tests passed")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run unit tests, grid search and integration tests."""

    print("===== Unit Tests =====")

    test_optimizer()
    test_early_stopping()
    test_early_stopping_edge_cases()

    print("\n===== Preparing Data =====")

    (
        train_dataset,
        val_dataset,
        test_dataset,
        cardinalities,
        initial_ctr,
    ) = prepare_datasets()

    print(f"Train samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Test samples: {len(test_dataset):,}")

    print("\n===== Grid Search =====")

    results = grid_search(
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        cardinalities=cardinalities,
        initial_ctr=initial_ctr,
    )

    test_grid_search_results(results)

    print("\n===== Grid Search Summary =====")

    print(
        f"{'Weight Decay':>15}"
        f"{'Best Epoch':>12}"
        f"{'Val AUC':>12}"
        f"{'Val Loss':>12}"
        f"{'Val pCTR':>12}"
    )

    for result in results:

        print(
            f"{result['weight_decay']:>15}"
            f"{result['best_epoch']:>12}"
            f"{result['val_auc']:>12.6f}"
            f"{result['val_logloss']:>12.6f}"
            f"{result['val_pctr']:>12.4%}"
        )

    best_result = results[0]

    print("\n===== Best Model =====")
    print(f"Weight decay: {best_result['weight_decay']}")
    print(f"Best epoch: {best_result['best_epoch']}")
    print(f"Validation AUC: {best_result['val_auc']}")
    print(f"Checkpoint: {best_result['checkpoint']}")

    print("\n✅ All experiments completed!")


if __name__ == "__main__":
    main()