import torch
import torch.nn as nn
import numpy as np

from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score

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

BATCH_SIZE = 1024
NUM_EPOCHS = 20
LEARNING_RATE = 0.01
RANDOM_SEED = 42

DEVICE = torch.device("cpu")


# ============================================================
# CORE — Training
# ============================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    """Train the model for one epoch."""

    model.train()

    total_loss = 0.0
    total_samples = 0

    for dense, sparse, labels in loader:

        dense = dense.to(device)
        sparse = sparse.to(device)
        labels = labels.to(device)

        # 1. Clear gradients
        optimizer.zero_grad()

        # 2. Forward pass
        logits = model(dense, sparse)

        # 3. Calculate loss
        loss = criterion(logits, labels)

        # 4. Backpropagation
        loss.backward()

        # 5. Update parameters
        optimizer.step()

        # 6. Accumulate loss
        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

    return total_loss / total_samples


# ============================================================
# CORE — Evaluation
# ============================================================

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate ranking and probability prediction quality."""

    model.eval()

    total_loss = 0.0
    total_samples = 0

    all_labels = []
    all_logits = []

    for dense, sparse, labels in loader:

        dense = dense.to(device)
        sparse = sparse.to(device)
        labels = labels.to(device)

        logits = model(dense, sparse)

        loss = criterion(logits, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_samples += batch_size

        all_labels.append(labels.cpu())
        all_logits.append(logits.cpu())

    labels = torch.cat(all_labels)
    logits = torch.cat(all_logits)

    predictions = torch.sigmoid(logits)

    auc = roc_auc_score(
        labels.numpy(),
        logits.numpy(),
    )

    return {
        "auc": float(auc),
        "logloss": total_loss / total_samples,
        "predicted_ctr": predictions.mean().item(),
        "actual_ctr": labels.mean().item(),
    }


# ============================================================
# CORE — Data Preparation
# ============================================================

def prepare_data() -> tuple[
    DataLoader,
    DataLoader,
    list[int],
    float,
]:
    """Prepare training and validation data."""

    # Load and split raw data
    df = load_criteo(DATA_PATH)

    train_df, val_df, _ = split_criteo(df)

    # Fit preprocessor on training data only
    preprocessor = CriteoPreprocessor(
        dense_cols=DENSE_COLS,
        sparse_cols=SPARSE_COLS,
    )

    preprocessor.fit(train_df)

    # Transform datasets
    train_processed = preprocessor.transform(train_df)
    val_processed = preprocessor.transform(val_df)

    # Create PyTorch datasets
    train_dataset = CriteoDataset(train_processed)
    val_dataset = CriteoDataset(val_processed)

    # Create DataLoaders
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

    # Calculate embedding table sizes
    assert preprocessor.vocabs is not None

    cardinalities = [
        len(preprocessor.vocabs[col]) + 2
        for col in SPARSE_COLS
    ]

    # Calculate initial CTR for bias initialization
    initial_ctr = float(train_df["label"].mean())

    return (
        train_loader,
        val_loader,
        cardinalities,
        initial_ctr,
    )


# ============================================================
# MAIN — Training Experiment
# ============================================================

def main() -> None:
    """Run the Criteo LR baseline experiment."""

    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    # --------------------------------------------------------
    # Step 1: Prepare data
    # --------------------------------------------------------

    (
        train_loader,
        val_loader,
        cardinalities,
        initial_ctr,
    ) = prepare_data()

    # --------------------------------------------------------
    # Step 2: Initialize model
    # --------------------------------------------------------

    model = LogisticRegression(
        num_dense=len(ALL_DENSE_COLS),
        cardinalities=cardinalities,
        initial_ctr=initial_ctr,
    ).to(DEVICE)

    # model.embeddings.requires_grad_(False) feature ablation

    criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        [
            {
                "params": model.dense_linear.parameters(),
                "weight_decay": 0.0,
            }, 
            {
                "params": model.embeddings.parameters(),
                "weight_decay": 1e-5
            }
        ],
        lr=LEARNING_RATE,
    )

    num_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("===== Model Information =====")
    print(f"Device: {DEVICE}")
    print(f"Parameters: {num_params:,}")
    print(f"Train samples: {len(train_loader.dataset):,}")
    print(f"Validation samples: {len(val_loader.dataset):,}")
    print(f"Initial CTR: {initial_ctr:.4%}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Steps per epoch: {len(train_loader)}")

    # --------------------------------------------------------
    # Step 3: Evaluate untrained baseline
    # --------------------------------------------------------

    baseline = evaluate(
        model,
        val_loader,
        criterion,
        DEVICE,
    )

    print("\n===== Untrained Baseline =====")
    print(f"AUC: {baseline['auc']:.6f}")
    print(f"LogLoss: {baseline['logloss']:.6f}")
    print(f"Predicted CTR: {baseline['predicted_ctr']:.4%}")
    print(f"Actual CTR: {baseline['actual_ctr']:.4%}")

    # Validate initialization
    assert abs(baseline["auc"] - 0.5) < 1e-6

    assert abs(
        baseline["predicted_ctr"] - initial_ctr
    ) < 1e-6

    # --------------------------------------------------------
    # Step 4: Training loop
    # --------------------------------------------------------

    print("\n===== Training =====")

    print(
        f"{'Epoch':>6}"
        f"{'Train AUC':>12}"
        f"{'Val AUC':>12}"
        f"{'Train Loss':>14}"
        f"{'Val Loss':>14}"
        f"{'Val pCTR':>12}"
    )

    best_auc = -float("inf")
    best_epoch = 0

    for epoch in range(1, NUM_EPOCHS + 1):

        # Train
        train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            DEVICE,
        )

        # Evaluate training set
        train_metrics = evaluate(
            model,
            train_loader,
            criterion,
            DEVICE,
        )

        # Evaluate validation set
        val_metrics = evaluate(
            model,
            val_loader,
            criterion,
            DEVICE,
        )

        # Track best validation AUC
        if val_metrics["auc"] > best_auc:
            best_auc = val_metrics["auc"]
            best_epoch = epoch

        # Print metrics
        print(
            f"{epoch:>6}"
            f"{train_metrics['auc']:>12.6f}"
            f"{val_metrics['auc']:>12.6f}"
            f"{train_metrics['logloss']:>14.6f}"
            f"{val_metrics['logloss']:>14.6f}"
            f"{val_metrics['predicted_ctr']:>12.4%}"
        )

    # --------------------------------------------------------
    # Step 5: Training summary
    # --------------------------------------------------------

    print("\n===== Training Summary =====")
    print(f"Best validation AUC: {best_auc:.6f}")
    print(f"Best epoch by AUC: {best_epoch}")


if __name__ == "__main__":
    main()