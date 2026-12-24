import pandas as pd
from minirec.data.numerical import transform_dense
from minirec.data.categorical import encode_all_categoricals

from minirec.data.numerical import (
    Vector,
    handle_missing_dense,
    fit_dense_normalizer,
)

from minirec.data.categorical import (
    Vocabs,
    build_all_vocabs,
)


class CriteoPreprocessor:

    def __init__(
        self,
        dense_cols: list[str],
        sparse_cols: list[str],
    ) -> None:
        """Initialize the preprocessor configuration."""

        self.dense_cols = dense_cols.copy()
        self.sparse_cols = sparse_cols.copy()

        self.mean: Vector | None = None
        self.std: Vector | None = None
        self.vocabs: Vocabs | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
    ) -> "CriteoPreprocessor":
        """Fit preprocessing parameters on training data."""

        # TODO 1: Handle missing numerical features
        train_df = handle_missing_dense(train_df, self.dense_cols)

        # TODO 2: Calculate and store mean and std
        self.mean, self.std = fit_dense_normalizer(train_df, self.dense_cols)

        # TODO 3: Build and store categorical vocabularies
        self.vocabs = build_all_vocabs(train_df, self.sparse_cols)

        # TODO 4: Return the fitted preprocessor
        return self
    

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform raw features using fitted parameters."""

        # TODO 1: Check whether the preprocessor is fitted
        # Raise RuntimeError if mean, std or vocabs is None
        if (self.mean is None or self.std is None or self.vocabs is None):
            raise RuntimeError("Not Fitted")

        # TODO 2: Handle missing numerical features
        df = handle_missing_dense(df, self.dense_cols)

        # TODO 3: Transform numerical features
        # Use existing mean and std
        df = transform_dense(df, self.dense_cols, self.mean, self.std)

        # TODO 4: Encode categorical features
        # Use existing vocabs
        df = encode_all_categoricals(df, self.sparse_cols, self.vocabs)

        # TODO 5: Return processed DataFrame
        return df






# ============================================================
# TEST
# ============================================================



import numpy as np


def test_fit() -> None:
    """Test the preprocessing fit method."""

    train_df = pd.DataFrame({
        "I1": [0.0, 1.0, 3.0, np.nan],
        "I2": [5.0, 5.0, 5.0, 5.0],
        "C1": ["a", "b", "a", None],
        "C2": ["x", "y", "z", "x"],
        "label": [1, 0, 1, 0],
    })

    original = train_df.copy(deep=True)

    preprocessor = CriteoPreprocessor(
        dense_cols=["I1", "I2"],
        sparse_cols=["C1", "C2"],
    )

    # Test 1: Initial state
    assert preprocessor.mean is None
    assert preprocessor.std is None
    assert preprocessor.vocabs is None

    # Test 2: Fit returns self
    result = preprocessor.fit(train_df)

    assert result is preprocessor

    # Test 3: Numerical statistics
    expected = np.log1p([0.0, 1.0, 3.0, 0.0])

    assert preprocessor.mean is not None
    assert preprocessor.std is not None

    assert preprocessor.mean.shape == (2,)
    assert preprocessor.std.shape == (2,)

    np.testing.assert_allclose(
        preprocessor.mean,
        [expected.mean(), np.log1p(5.0)],
    )

    np.testing.assert_allclose(
        preprocessor.std,
        [expected.std(), 1.0],
    )

    # Test 4: Vocabulary
    assert preprocessor.vocabs == {
        "C1": {"a": 2, "b": 3},
        "C2": {"x": 2, "y": 3, "z": 4},
    }

    # Test 5: Input DataFrame remains unchanged
    pd.testing.assert_frame_equal(train_df, original)

    # Test 6: Empty training data
    try:
        preprocessor.fit(train_df.iloc[:0])
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for empty data")

    # Test 7: Refit replaces old vocabulary
    new_df = train_df.copy()
    new_df["C1"] = ["new"] * 4

    preprocessor.fit(new_df)

    assert preprocessor.vocabs["C1"] == {"new": 2}

    print("✅ test_fit passed (7 checks)")

from copy import deepcopy


def test_transform() -> None:
    """Test preprocessing on unseen data."""

    train_df = pd.DataFrame({
        "I1": [0.0, 1.0, 3.0, np.nan],
        "I2": [5.0, 5.0, 5.0, 5.0],
        "C1": ["a", "b", "a", None],
        "C2": ["x", "y", "z", "x"],
        "label": [1, 0, 1, 0],
    })

    val_df = pd.DataFrame({
        "I1": [3.0, np.nan, 1.0],
        "I2": [5.0, 5.0, 5.0],
        "C1": ["a", "unknown", None],
        "C2": ["x", "y", "z"],
        "label": [1, 0, 1],
    })

    preprocessor = CriteoPreprocessor(
        dense_cols=["I1", "I2"],
        sparse_cols=["C1", "C2"],
    )

    # Test 1: Transform before fit
    try:
        preprocessor.transform(val_df)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError before fit")

    preprocessor.fit(train_df)

    assert preprocessor.mean is not None
    assert preprocessor.std is not None
    assert preprocessor.vocabs is not None

    original_mean = preprocessor.mean.copy()
    original_std = preprocessor.std.copy()
    original_vocabs = deepcopy(preprocessor.vocabs)
    original_df = val_df.copy(deep=True)

    result = preprocessor.transform(val_df)

    # Test 2: Output shape
    assert result.shape == (3, 7)

    # Test 3: Missing indicators
    np.testing.assert_array_equal(
        result["I1_missing"],
        [0, 1, 0],
    )

    np.testing.assert_array_equal(
        result["I2_missing"],
        [0, 0, 0],
    )

    # Test 4: Numerical standardization
    expected_train = np.log1p([0.0, 1.0, 3.0, 0.0])
    expected_val = np.log1p([3.0, 0.0, 1.0])

    expected_i1 = (
        (expected_val - expected_train.mean())
        / expected_train.std()
    )

    np.testing.assert_allclose(
        result["I1"],
        expected_i1,
        rtol=1e-5,
        atol=1e-6,
    )

    # Test 5: Constant numerical feature
    np.testing.assert_allclose(
        result["I2"],
        [0.0, 0.0, 0.0],
        atol=1e-6,
    )

    # Test 6: Known, OOV and missing categories
    np.testing.assert_array_equal(
        result["C1"],
        [2, 1, 0],
    )

    np.testing.assert_array_equal(
        result["C2"],
        [2, 3, 4],
    )

    # Test 7: Labels unchanged
    pd.testing.assert_series_equal(
        result["label"],
        val_df["label"],
    )

    # Test 8: No missing values
    assert not result.isna().any().any()

    # Test 9: Input remains unchanged
    pd.testing.assert_frame_equal(val_df, original_df)

    # Test 10: Fitted parameters remain unchanged
    np.testing.assert_array_equal(
        preprocessor.mean,
        original_mean,
    )

    np.testing.assert_array_equal(
        preprocessor.std,
        original_std,
    )

    assert preprocessor.vocabs == original_vocabs

    # Test 11: Data types
    assert result["I1"].dtype == np.float32
    assert result["C1"].dtype == np.int64

    # Test 12: Repeated calls produce identical results
    result_again = preprocessor.transform(val_df)

    pd.testing.assert_frame_equal(result, result_again)

    # Test 13: Online inference without labels
    request_df = val_df.drop(columns=["label"])

    inference_result = preprocessor.transform(request_df)

    pd.testing.assert_frame_equal(
        inference_result,
        result.drop(columns=["label"]),
    )

    print("✅ test_transform passed (13 checks)")

# ============================================================
# MAIN
# ============================================================

def main() -> None:
    test_fit()
    test_transform()
    print("✅ All tests passed!")


if __name__ == "__main__":
    main()
