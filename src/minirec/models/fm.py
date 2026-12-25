import torch
import torch.nn as nn


# ============================================================
# CORE — FM Interaction
# ============================================================

class FMInteraction(nn.Module):

    def __init__(self) -> None:
        """Initialize the FM interaction layer."""

        super().__init__()

    def forward_naive(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate explicit pairwise interactions.

        Args:
            embeddings: [B, N, K]

        Returns:
            interaction_score: [B]

        Complexity:
            O(N²K) per sample.
        """

        batch_size, num_features, embedding_dim = embeddings.shape

        score = embeddings.new_zeros(batch_size)

        for i in range(num_features):
            for j in range(i + 1, num_features):
                vi = embeddings[:, i, :] # [B, K]
                vj = embeddings[:, j, :] # [B, K]

                dot_product = (vi * vj).sum(dim=-1) # B

                score = score + dot_product

        return score

    def forward(
        self,
        embeddings: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate optimized FM interactions.

        Args:
            embeddings: [B, N, K]

        Returns:
            interaction_score: [B]

        Complexity:
            O(NK) per sample.
        """

        # TODO 2:
        # Calculate square of sum.
        # Output shape: [B, K]

        square_of_sum = embeddings.sum(dim=1).square()
        # TODO 3:
        # Calculate sum of squares.
        # Output shape: [B, K]

        sum_of_squares = embeddings.square().sum(dim=1)

        # TODO 4:
        # Remove self-interactions and duplicates.
        # Output shape: [B, K]

        interaction = (square_of_sum - sum_of_squares) / 2

        # TODO 5:
        # Reduce embedding dimension.
        # Output shape: [B]

        return interaction.sum(dim=-1)


# ============================================================
# TEST — Known Values
# ============================================================

def test_known_values() -> None:
    """Verify interaction scores using manually computed values."""

    layer = FMInteraction()

    embeddings = torch.tensor([
        [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ]
    ])

    # User × Author = 11
    # User × Device = 17
    # Author × Device = 39
    # Total = 67

    expected = torch.tensor([67.0])

    torch.testing.assert_close(
        layer.forward_naive(embeddings),
        expected,
    )

    torch.testing.assert_close(
        layer(embeddings),
        expected,
    )

    print("✅ Known-value test passed")


# ============================================================
# TEST — Forward Equivalence
# ============================================================

def test_forward_equivalence() -> None:
    """Verify equivalence for multiple tensor shapes."""

    torch.manual_seed(42)

    layer = FMInteraction()

    shapes = [
        (1, 2, 1),
        (1, 26, 8),
        (32, 5, 16),
        (128, 26, 8),
        (16, 50, 32),
    ]

    for shape in shapes:

        embeddings = torch.randn(
            shape,
            dtype=torch.float64,
        )

        naive = layer.forward_naive(embeddings)
        optimized = layer(embeddings)

        assert naive.shape == (shape[0],)
        assert optimized.shape == (shape[0],)

        torch.testing.assert_close(
            naive,
            optimized,
            rtol=1e-9,
            atol=1e-9,
        )

    print("✅ Forward equivalence test passed")


# ============================================================
# TEST — Gradient Equivalence
# ============================================================

def test_gradient_equivalence() -> None:
    """Verify that both algorithms produce identical gradients."""

    torch.manual_seed(42)

    layer = FMInteraction()

    x1 = torch.randn(
        16, 26, 8,
        dtype=torch.float64,
        requires_grad=True,
    )

    x2 = x1.detach().clone().requires_grad_(True)

    loss_naive = layer.forward_naive(x1).sum()
    loss_optimized = layer(x2).sum()

    loss_naive.backward()
    loss_optimized.backward()

    assert x1.grad is not None
    assert x2.grad is not None

    torch.testing.assert_close(
        x1.grad,
        x2.grad,
        rtol=1e-9,
        atol=1e-9,
    )

    print("✅ Gradient equivalence test passed")


# ============================================================
# TEST — Single Feature
# ============================================================

def test_single_feature() -> None:
    """A single feature cannot have pairwise interactions."""

    layer = FMInteraction()

    embeddings = torch.randn(8, 1, 16)

    expected = torch.zeros(8)

    torch.testing.assert_close(
        layer(embeddings),
        expected,
    )

    torch.testing.assert_close(
        layer.forward_naive(embeddings),
        expected,
    )

    print("✅ Single-feature test passed")


# ============================================================
# TEST — Zero Embeddings
# ============================================================

def test_zero_embeddings() -> None:
    """All-zero embeddings produce zero scores and gradients."""

    layer = FMInteraction()

    embeddings = torch.zeros(
        8, 26, 8,
        requires_grad=True,
    )

    result = layer(embeddings)

    torch.testing.assert_close(
        result,
        torch.zeros(8),
    )

    result.sum().backward()

    assert embeddings.grad is not None

    torch.testing.assert_close(
        embeddings.grad,
        torch.zeros_like(embeddings),
    )

    print("✅ Zero initialization test passed")


# ============================================================
# TEST — Feature Permutation
# ============================================================

def test_feature_permutation() -> None:
    """Changing feature order should preserve interaction sum."""

    torch.manual_seed(42)

    layer = FMInteraction()

    embeddings = torch.randn(
        32, 26, 8,
        dtype=torch.float64,
    )

    permutation = torch.randperm(26)

    original = layer(embeddings)

    permuted = layer(
        embeddings[:, permutation, :]
    )

    torch.testing.assert_close(
        original,
        permuted,
        rtol=1e-9,
        atol=1e-9,
    )

    print("✅ Feature permutation test passed")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run all FM interaction tests."""

    test_known_values()
    test_forward_equivalence()
    test_gradient_equivalence()
    test_single_feature()
    test_zero_embeddings()
    test_feature_permutation()

    print("\n✅ All FM interaction tests passed!")


if __name__ == "__main__":
    main()