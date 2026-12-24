from pathlib import Path

import numpy as np
import pandas as pd

from minirec.data.preprocessing import CriteoPreprocessor
from minirec.data.categorical import OOV_IDX


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "criteo"
    / "criteo_100k.parquet"
)

DENSE_COLS = [f"I{i}" for i in range(1, 14)]
SPARSE_COLS = [f"C{i}" for i in range(1, 27)]


def load_criteo(path: Path) -> pd.DataFrame:
    """Load raw Criteo data from a parquet file."""

    df = pd.read_parquet(path)

    return df


def split_criteo(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split data into train, validation and test sets."""

    # TODO 1: Calculate split boundaries
    # Train 80%, Validation 10%, Test 10%

    train_end = int(len(df) * 0.8)
    val_end = int(len(df) * 0.9)

    # TODO 2: Split using iloc
    # Preserve the original row order

    train_df = df.iloc[:train_end]
    val_df = df.iloc[train_end:val_end]
    test_df = df.iloc[val_end:]

    return train_df, val_df, test_df



def test_criteo_pipeline() -> None:
    """Validate preprocessing on real Criteo data."""

    df = load_criteo(DATA_PATH)

    print("Raw shape:", df.shape)
    print("Columns:", df.columns.tolist())

    assert df.shape == (100_000, 40)

    train_df, val_df, test_df = split_criteo(df)

    assert len(train_df) == 80_000
    assert len(val_df) == 10_000
    assert len(test_df) == 10_000

    preprocessor = CriteoPreprocessor(
        dense_cols=DENSE_COLS,
        sparse_cols=SPARSE_COLS,
    )

    # TODO 3: Fit preprocessor
    preprocessor.fit(train_df)

    # TODO 4: Transform all three datasets
    train_processed = preprocessor.transform(train_df)
    val_processed = preprocessor.transform(val_df)
    test_processed = preprocessor.transform(test_df)

    # Validate shapes
    assert train_processed.shape == (80_000, 53)
    assert val_processed.shape == (10_000, 53)
    assert test_processed.shape == (10_000, 53)

    assert preprocessor.vocabs is not None

    for name, processed, raw in [
        ("Train", train_processed, train_df),
        ("Validation", val_processed, val_df),
        ("Test", test_processed, test_df),
    ]:
        print(f"\n===== {name} =====")

        print("Shape:", processed.shape)
        print("CTR:", processed["label"].mean())

        # No missing values
        assert not processed.isna().any().any()

        # No infinity
        assert np.isfinite(
            processed[DENSE_COLS].to_numpy()
        ).all()

        # Labels unchanged
        pd.testing.assert_series_equal(
            processed["label"],
            raw["label"],
        )

        # Validate embedding index boundaries
        for col in SPARSE_COLS:
            cardinality = len(preprocessor.vocabs[col]) + 2

            assert processed[col].min() >= 0
            assert processed[col].max() < cardinality

        # OOV rate
        oov_rate = (
            processed[SPARSE_COLS] == OOV_IDX
        ).mean()

        print("Top 5 OOV rates:")
        print(oov_rate.sort_values(ascending=False).head())

    # Training features should be standardized
    train_mean = train_processed[DENSE_COLS].mean()
    train_std = train_processed[DENSE_COLS].std(ddof=0)

    print("\nTraining feature statistics:")

    print(pd.DataFrame({
        "mean": train_mean,
        "std": train_std,
    }))

    np.testing.assert_allclose(
        train_mean.to_numpy(),
        0.0,
        atol=1e-5,
    )

    # Assumes these 13 features are nonconstant
    np.testing.assert_allclose(
        train_std.to_numpy(),
        1.0,
        atol=1e-4,
    )

    # Full training vocabulary should have no OOV
    assert not (
        train_processed[SPARSE_COLS] == OOV_IDX
    ).any().any()

    print("\n✅ Criteo integration test passed!")


def main() -> None:
    test_criteo_pipeline()


if __name__ == "__main__":
    main()