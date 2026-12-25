import torch
import torch.nn as nn

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from minirec.models.lr import LogisticRegression

from minirec.training.train_lr import (
    evaluate,
    DEVICE,
    BATCH_SIZE,
)

from minirec.training.tune_lr import (
    prepare_datasets,
    CHECKPOINT_DIR,
)


# ============================================================
# Configuration
# ============================================================

CHECKPOINT_PATH = CHECKPOINT_DIR / "lr_wd_0.0001.pt"


# ============================================================
# CORE — Model Loading
# ============================================================


    # torch.save(
    #     {
    #         "model_state_dict": model.state_dict(),
    #         "num_dense": len(ALL_DENSE_COLS),
    #         "cardinalities": cardinalities,
    #         "initial_ctr": initial_ctr,
    #         "weight_decay": weight_decay,
    #         "best_epoch": early_stopping.best_epoch,
    #         "val_auc": early_stopping.best_auc,
    #         "val_logloss": best_metrics["logloss"],
    #     },
    #     checkpoint_path,
    # )
def load_model(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[LogisticRegression, dict[str, Any]]:
    """Reconstruct the LR model from a saved checkpoint."""

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # TODO 1:
    # Reconstruct the model architecture using
    # configuration stored in the checkpoint.
    model = LogisticRegression(
        num_dense=checkpoint['num_dense'],
        cardinalities=checkpoint['cardinalities'],
        initial_ctr=checkpoint['initial_ctr']
    )

    # TODO 2:
    # Restore trained model parameters.
    # Hint: model.load_state_dict(...)
    model.load_state_dict(checkpoint['model_state_dict'])

    # TODO 3:
    # Move the model to the target device
    # and switch to evaluation mode.
    model.to(device)
    model.eval()
    

    return model, checkpoint


# ============================================================
# TEST — Checkpoint Verification
# ============================================================

def test_loaded_model(
    model: LogisticRegression,
    checkpoint: dict[str, Any],
    val_loader: DataLoader,
) -> None:
    """Verify that the restored model matches training results."""

    # Test 1: Evaluation mode
    assert not model.training

    # Test 2: Correct device
    assert next(model.parameters()).device == DEVICE

    # Test 3: Parameter count
    expected_params = (
        checkpoint["num_dense"]
        + 1
        + sum(checkpoint["cardinalities"])
    )

    actual_params = sum(
        p.numel() for p in model.parameters()
    )

    assert actual_params == expected_params

    # Test 4: Restored validation metrics
    metrics = evaluate(
        model,
        val_loader,
        nn.BCEWithLogitsLoss(),
        DEVICE,
    )

    assert abs(
        metrics["auc"] - checkpoint["val_auc"]
    ) < 1e-6

    assert abs(
        metrics["logloss"] - checkpoint["val_logloss"]
    ) < 1e-6

    # Test 5: Valid prediction probabilities
    dense, sparse, labels = next(iter(val_loader))

    with torch.no_grad():

        logits = model(
            dense.to(DEVICE),
            sparse.to(DEVICE),
        )

        predictions = torch.sigmoid(logits)

    assert predictions.shape == labels.shape
    assert torch.isfinite(predictions).all()
    assert (predictions >= 0).all()
    assert (predictions <= 1).all()

    print("✅ Checkpoint verification passed")


# ============================================================
# MAIN — Final Evaluation
# ============================================================

def main() -> None:
    """Evaluate the selected LR checkpoint on held-out data."""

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

    # Load selected checkpoint
    model, checkpoint = load_model(
        CHECKPOINT_PATH,
        DEVICE,
    )

    print("===== Selected Model =====")
    print(f"Weight decay: {checkpoint['weight_decay']}")
    print(f"Best epoch: {checkpoint['best_epoch']}")
    print(f"Validation AUC: {checkpoint['val_auc']:.6f}")
    print(f"Validation Loss: {checkpoint['val_logloss']:.6f}")

    # Verify data configuration
    assert cardinalities == checkpoint["cardinalities"]
    assert abs(initial_ctr - checkpoint["initial_ctr"]) < 1e-8

    # Verify model restoration
    test_loaded_model(
        model,
        checkpoint,
        val_loader,
    )

    # Final test evaluation
    test_metrics = evaluate(
        model,
        test_loader,
        nn.BCEWithLogitsLoss(),
        DEVICE,
    )

    pa_ratio = (
        test_metrics["predicted_ctr"]
        / test_metrics["actual_ctr"]
    )

    print("\n===== Final Test Results =====")

    print(f"Test samples: {len(test_dataset):,}")
    print(f"Test AUC: {test_metrics['auc']:.6f}")
    print(f"Test LogLoss: {test_metrics['logloss']:.6f}")

    print(
        f"Predicted CTR: "
        f"{test_metrics['predicted_ctr']:.4%}"
    )

    print(
        f"Actual CTR: "
        f"{test_metrics['actual_ctr']:.4%}"
    )

    print(f"P/A Ratio: {pa_ratio:.4f}")

    print("\n===== Generalization =====")

    auc_difference = (
        checkpoint["val_auc"] - test_metrics["auc"]
    )

    print(f"Validation - Test AUC: {auc_difference:.6f}")

    print("\n✅ Final evaluation completed!")


if __name__ == "__main__":
    main()