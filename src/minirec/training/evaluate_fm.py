from logging import config
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from minirec.models.fm_model import FactorizationMachine
from minirec.models.lr import LogisticRegression

from minirec.training.train_lr import (
    DEVICE,
    BATCH_SIZE,
    evaluate,
)

from minirec.training.tune_lr import prepare_datasets

from minirec.training.train_fm import CHECKPOINT_DIR

from minirec.training.evaluate_lr import (
    load_model as load_lr_model,
    CHECKPOINT_PATH as LR_CHECKPOINT_PATH,
)


# ============================================================
# Configuration
# ============================================================

FM_CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "fm_k8_l2_0.003.pt"
)


# ============================================================
# CORE — Model Loading
# ============================================================

def load_fm_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[FactorizationMachine, dict[str, Any]]:
    """Restore a trained FM model from a checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    # TODO 1:
    # Reconstruct the FM architecture.
    #
    # checkpoint["config"] contains all constructor arguments.
    # Hint: FactorizationMachine(**config)
    model = FactorizationMachine(**checkpoint['config'])

    # TODO 2:
    # Restore trained parameters.
    # Move the model to the target device.
    # Switch to evaluation mode.
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(DEVICE)
    model.eval()

    return model, checkpoint


# ============================================================
# CORE — Interaction Ablation
# ============================================================

@torch.no_grad()
def evaluate_first_order_only(
    model: FactorizationMachine,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate FM with its interaction component disabled."""

    # TODO 3:
    # Evaluate only the first-order component of FM.
    #
    # Hint:
    # model.linear is a LogisticRegression instance.
    # Reuse the existing evaluate() function.
    #
    # Do not create or retrain a new model.

    #     @torch.no_grad()
    # def evaluate(
    #     model: nn.Module,
    #     loader: DataLoader,
    #     criterion: nn.Module,
    #     device: torch.device,
    # ) -> dict[str, float]:

    metrics = evaluate(model.linear, loader,  nn.BCEWithLogitsLoss(),
            DEVICE)

    return metrics


# ============================================================
# CORE — Metrics
# ============================================================

def calculate_pa_ratio(
    metrics: dict[str, float],
) -> float:
    """Calculate predicted CTR divided by actual CTR."""

    actual_ctr = metrics["actual_ctr"]

    if actual_ctr <= 0:
        raise ValueError("Actual CTR must be positive")

    return metrics["predicted_ctr"] / actual_ctr


def count_parameters(
    model: nn.Module,
) -> int:
    """Count all model parameters."""

    return sum(
        parameter.numel()
        for parameter in model.parameters()
    )


# ============================================================
# TEST — Checkpoint Verification
# ============================================================

def test_loaded_fm(
    model: FactorizationMachine,
    checkpoint: dict[str, Any],
    val_loader: DataLoader,
    device: torch.device,
) -> None:
    """Verify architecture and restored validation metrics."""

    config = checkpoint["config"]

    # Test 1: Evaluation mode
    assert not model.training
    assert not model.linear.training

    # Test 2: Device
    expected_device = torch.empty(
        0, device=device
    ).device

    for parameter in model.parameters():
        assert parameter.device == expected_device

    # Test 3: Parameter count
    num_dense = config["num_dense"]
    cardinalities = config["cardinalities"]
    embedding_dim = config["embedding_dim"]

    expected_params = (
        num_dense
        + 1
        + sum(cardinalities)
        + sum(cardinalities) * embedding_dim
    )

    assert count_parameters(model) == expected_params

    # Test 4: Selected hyperparameters
    assert embedding_dim == 8
    assert checkpoint["best_epoch"] == 5

    assert abs(
        checkpoint["second_l2"] - 0.003
    ) < 1e-10

    assert abs(
        checkpoint["first_l2"] - 0.0001
    ) < 1e-10

    # Test 5: Forward pass
    dense, sparse, labels = next(iter(val_loader))

    with torch.no_grad():
        logits = model(
            dense.to(device),
            sparse.to(device),
        )

        predictions = torch.sigmoid(logits)

    assert logits.shape == labels.shape
    assert torch.isfinite(logits).all()
    assert torch.isfinite(predictions).all()
    assert (predictions >= 0).all()
    assert (predictions <= 1).all()

    # Test 6: Batch size one
    with torch.no_grad():
        single_logit = model(
            dense[:1].to(device),
            sparse[:1].to(device),
        )

    assert single_logit.shape == (1,)

    # Test 7: Restore validation metrics
    metrics = evaluate(
        model,
        val_loader,
        nn.BCEWithLogitsLoss(),
        device,
    )

    assert abs(
        metrics["auc"] - checkpoint["val_auc"]
    ) < 1e-6

    assert abs(
        metrics["logloss"] - checkpoint["val_logloss"]
    ) < 1e-6

    print("✅ FM checkpoint verification passed")


def test_interaction_ablation(
    model: FactorizationMachine,
    val_loader: DataLoader,
    device: torch.device,
) -> None:
    """Verify that ablation evaluates the correct component."""

    actual = evaluate_first_order_only(
        model,
        val_loader,
        device,
    )

    expected = evaluate(
        model.linear,
        val_loader,
        nn.BCEWithLogitsLoss(),
        device,
    )

    for key in [
        "auc",
        "logloss",
        "predicted_ctr",
        "actual_ctr",
    ]:
        assert abs(
            actual[key] - expected[key]
        ) < 1e-7

    # Verify against previous experiment
    assert abs(
        actual["auc"] - 0.749339
    ) < 1e-5

    assert not model.training

    print("✅ Interaction ablation tests passed")


def test_pa_ratio() -> None:
    """Verify calibration ratio calculation."""

    metrics = {
        "predicted_ctr": 0.06,
        "actual_ctr": 0.03,
    }

    assert calculate_pa_ratio(metrics) == 2.0

    metrics["actual_ctr"] = 0.0

    try:
        calculate_pa_ratio(metrics)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Zero actual CTR should raise ValueError"
        )

    print("✅ P/A ratio tests passed")


# ============================================================
# REPORT — Experiment Comparison
# ============================================================

def print_comparison(
    lr_metrics: dict[str, float],
    fm_metrics: dict[str, float],
    linear_metrics: dict[str, float],
    lr_model: LogisticRegression,
    fm_model: FactorizationMachine,
) -> None:
    """Print the final held-out model comparison."""

    print("\n===== Final Test Comparison =====")

    print(
        f"{'Metric':<20}"
        f"{'LR':>14}"
        f"{'FM':>14}"
        f"{'FM Linear':>14}"
    )

    print("-" * 62)

    for name, key in [
        ("AUC", "auc"),
        ("LogLoss", "logloss"),
        ("Predicted CTR", "predicted_ctr"),
        ("Actual CTR", "actual_ctr"),
    ]:
        print(
            f"{name:<20}"
            f"{lr_metrics[key]:>14.6f}"
            f"{fm_metrics[key]:>14.6f}"
            f"{linear_metrics[key]:>14.6f}"
        )

    print(
        f"{'P/A Ratio':<20}"
        f"{calculate_pa_ratio(lr_metrics):>14.6f}"
        f"{calculate_pa_ratio(fm_metrics):>14.6f}"
        f"{calculate_pa_ratio(linear_metrics):>14.6f}"
    )

    print(
        f"{'Parameters':<20}"
        f"{count_parameters(lr_model):>14,}"
        f"{count_parameters(fm_model):>14,}"
        f"{count_parameters(fm_model.linear):>14,}"
    )

    print("\n===== Architecture Comparison =====")

    auc_delta = (
        fm_metrics["auc"] - lr_metrics["auc"]
    )

    logloss_delta = (
        fm_metrics["logloss"] - lr_metrics["logloss"]
    )

    relative_logloss_gain = (
        -logloss_delta / lr_metrics["logloss"]
    )

    print(f"FM - LR AUC: {auc_delta:+.6f}")

    print(
        f"FM - LR LogLoss: "
        f"{logloss_delta:+.6f}"
    )

    print(
        f"Relative LogLoss improvement: "
        f"{relative_logloss_gain:+.4%}"
    )

    print("\n===== Interaction Ablation =====")

    interaction_delta = (
        fm_metrics["auc"] - linear_metrics["auc"]
    )

    print(
        f"Interaction Delta AUC: "
        f"{interaction_delta:+.6f}"
    )


# ============================================================
# MAIN — Final Evaluation
# ============================================================

def main() -> None:
    """Evaluate locked LR and FM checkpoints."""

    print("===== Preparing Data =====")

    (
        train_dataset,
        val_dataset,
        test_dataset,
        cardinalities,
        initial_ctr,
    ) = prepare_datasets()

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    print(f"Train samples: {len(train_dataset):,}")
    print(f"Validation samples: {len(val_dataset):,}")
    print(f"Test samples: {len(test_dataset):,}")

    # Load FM
    fm_model, fm_checkpoint = load_fm_model(
        FM_CHECKPOINT_PATH,
        DEVICE,
    )

    # Load independently trained LR
    lr_model, lr_checkpoint = load_lr_model(
        LR_CHECKPOINT_PATH,
        DEVICE,
    )

    # Verify compatible data configurations
    assert (
        cardinalities
        == fm_checkpoint["config"]["cardinalities"]
        == lr_checkpoint["cardinalities"]
    )

    assert abs(
        initial_ctr
        - fm_checkpoint["config"]["initial_ctr"]
    ) < 1e-8

    assert abs(
        initial_ctr - lr_checkpoint["initial_ctr"]
    ) < 1e-8

    print("\n===== Verification =====")

    test_loaded_fm(
        fm_model,
        fm_checkpoint,
        val_loader,
        DEVICE,
    )

    test_interaction_ablation(
        fm_model,
        val_loader,
        DEVICE,
    )

    test_pa_ratio()

    # Final held-out evaluation
    criterion = nn.BCEWithLogitsLoss()

    lr_metrics = evaluate(
        lr_model,
        test_loader,
        criterion,
        DEVICE,
    )

    fm_metrics = evaluate(
        fm_model,
        test_loader,
        criterion,
        DEVICE,
    )

    linear_metrics = evaluate_first_order_only(
        fm_model,
        test_loader,
        DEVICE,
    )

    print_comparison(
        lr_metrics,
        fm_metrics,
        linear_metrics,
        lr_model,
        fm_model,
    )

    print("\n===== Generalization =====")

    print(
        f"LR Validation - Test AUC: "
        f"{lr_checkpoint['val_auc'] - lr_metrics['auc']:+.6f}"
    )

    print(
        f"FM Validation - Test AUC: "
        f"{fm_checkpoint['val_auc'] - fm_metrics['auc']:+.6f}"
    )

    print("\n✅ Final evaluation completed!")


if __name__ == "__main__":
    main()