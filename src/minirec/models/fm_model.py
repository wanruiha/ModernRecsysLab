import math

import torch
import torch.nn as nn

from minirec.models.lr import LogisticRegression
from minirec.models.fm import FMInteraction
from minirec.data.categorical import OOV_IDX


# ============================================================
# CORE — Factorization Machine
# ============================================================

class FactorizationMachine(nn.Module):

    def __init__(
        self,
        num_dense: int,
        cardinalities: list[int],
        initial_ctr: float,
        embedding_dim: int = 8,
        init_std: float = 0.01,
    ) -> None:
        """
        Initialize a Factorization Machine.

        Args:
            num_dense: Number of dense features.
            cardinalities: Vocabulary sizes including reserved IDs.
            initial_ctr: Training dataset CTR.
            embedding_dim: Second-order embedding dimension.
            init_std: Standard deviation for embedding initialization.
        """

        super().__init__()

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")

        if init_std <= 0:
            raise ValueError("init_std must be positive")

        self.embedding_dim = embedding_dim

        # TODO 1:
        # Reuse the existing LogisticRegression model.
        # It handles bias, dense features and first-order embeddings.
        self.linear = LogisticRegression(num_dense, cardinalities, initial_ctr)

        # TODO 2:
        # Create independent second-order embedding tables.
        #
        # Use nn.ModuleList and nn.Embedding.
        # Each table should have shape [cardinality, embedding_dim].
        # Set padding_idx=OOV_IDX.

        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=cardinality,
                embedding_dim=embedding_dim,
                padding_idx=OOV_IDX
            )
            for cardinality in cardinalities
        ])

        # FM interaction layer is already implemented
        self.interaction = FMInteraction()

        # TODO 3:
        # Initialize second-order embeddings using:
        # Normal(mean=0, std=init_std)
        #
        # Then explicitly reset the OOV row to zero.
        #
        # Hint:
        # nn.init.normal_(...)
        # with torch.no_grad():
        with torch.no_grad():
            for embedding in self.embeddings:

                nn.init.normal_(
                    embedding.weight,
                    mean=0.0,
                    std=init_std,
                )

                embedding.weight[OOV_IDX].zero_()

    def forward(
        self,
        dense: torch.Tensor,
        sparse: torch.Tensor,
    ) -> torch.Tensor:
        """
        Calculate FM logits.

        Args:
            dense: [B, num_dense]
            sparse: [B, num_sparse]

        Returns:
            logits: [B]
        """

        # TODO 4:
        # Calculate first-order LR score.
        # Shape: [B]

        linear_score = self.linear(dense, sparse)

        # TODO 5:
        # Lookup all second-order embeddings.
        #
        # Each lookup returns [B, K].
        # Stack them into [B, N, K].
        #
        # Hint:
        # torch.stack([...], dim=1)

        embeddings = torch.stack([
            embedding(sparse[:, i]) 
            for i, embedding in enumerate(self.embeddings) 
        ], dim=1)

        # TODO 6:
        # Calculate second-order interaction score.
        # Combine it with the first-order score.
        # Return logits without sigmoid.

        interaction_score = self.interaction(embeddings)

        return linear_score + interaction_score


# ============================================================
# TEST — Helper
# ============================================================

def create_test_model() -> FactorizationMachine:
    """Create a small FM model for testing."""

    torch.manual_seed(42)

    return FactorizationMachine(
        num_dense=2,
        cardinalities=[5, 6, 7],
        initial_ctr=0.03,
        embedding_dim=2,
        init_std=0.01,
    )


def create_test_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """Create synthetic dense and sparse inputs."""

    dense = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [0.0, 0.0],
    ])

    sparse = torch.tensor([
        [2, 3, 4],
        [3, 4, 5],
        [1, 1, 1],
    ])

    return dense, sparse


# ============================================================
# TEST 1 — Model Architecture
# ============================================================

def test_architecture() -> None:
    """Verify model components and embedding dimensions."""

    model = create_test_model()

    assert isinstance(model.linear, LogisticRegression)
    assert isinstance(model.embeddings, nn.ModuleList)
    assert isinstance(model.interaction, FMInteraction)

    assert len(model.embeddings) == 3

    assert model.embeddings[0].weight.shape == (5, 2)
    assert model.embeddings[1].weight.shape == (6, 2)
    assert model.embeddings[2].weight.shape == (7, 2)

    first_order_ids = {
        id(p) for p in model.linear.parameters()
    }

    second_order_ids = {
        id(p) for p in model.embeddings.parameters()
    }

    assert first_order_ids.isdisjoint(second_order_ids)

    print("✅ Architecture test passed")


# ============================================================
# TEST 2 — Parameter Count
# ============================================================

def test_parameter_count() -> None:
    """Verify the total number of trainable parameters."""

    model = create_test_model()

    # Dense weights + bias
    dense_params = 2 + 1

    # First-order embeddings
    first_order_params = 5 + 6 + 7

    # Second-order embeddings
    second_order_params = (5 + 6 + 7) * 2

    expected = (
        dense_params
        + first_order_params
        + second_order_params
    )

    actual = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert actual == expected

    print("✅ Parameter count test passed")


# ============================================================
# TEST 3 — Initialization
# ============================================================

def test_initialization() -> None:
    """Verify first-order and second-order initialization."""

    model = create_test_model()

    # First-order embeddings must start at zero
    for embedding in model.linear.embeddings:

        torch.testing.assert_close(
            embedding.weight,
            torch.zeros_like(embedding.weight),
        )

    # Second-order embeddings must not all be zero
    for embedding in model.embeddings:

        assert embedding.weight.abs().sum().item() > 0

        assert embedding.padding_idx == OOV_IDX

        torch.testing.assert_close(
            embedding.weight[OOV_IDX],
            torch.zeros(2),
        )

    # Global bias must reflect prior CTR
    expected_bias = math.log(0.03 / 0.97)

    torch.testing.assert_close(
        model.linear.dense_linear.bias,
        torch.tensor([expected_bias]),
    )

    print("✅ Initialization test passed")


# ============================================================
# TEST 4 — Forward Shape
# ============================================================

def test_forward_shape() -> None:
    """Verify output shape for different batch sizes."""

    model = create_test_model()

    dense, sparse = create_test_inputs()

    logits = model(dense, sparse)

    assert logits.shape == (3,)
    assert torch.isfinite(logits).all()

    single = model(dense[:1], sparse[:1])

    assert single.shape == (1,)

    print("✅ Forward shape test passed")


# ============================================================
# TEST 5 — Mathematical Correctness
# ============================================================

def test_known_values() -> None:
    """Verify FM scores using manually assigned weights."""

    model = create_test_model()

    with torch.no_grad():

        # Reset all parameters
        for param in model.parameters():
            param.zero_()

        # Dense features
        model.linear.dense_linear.weight.copy_(
            torch.tensor([[0.5, 1.0]])
        )

        model.linear.dense_linear.bias.fill_(-1.0)

        # First-order embeddings
        model.linear.embeddings[0].weight[2] = 0.2
        model.linear.embeddings[1].weight[3] = 0.4
        model.linear.embeddings[2].weight[4] = 0.6

        # Second-order embeddings
        model.embeddings[0].weight[2].copy_(
            torch.tensor([1.0, 2.0])
        )

        model.embeddings[1].weight[3].copy_(
            torch.tensor([3.0, 4.0])
        )

        model.embeddings[2].weight[4].copy_(
            torch.tensor([5.0, 6.0])
        )

    dense = torch.tensor([
        [1.0, 2.0],
    ])

    sparse = torch.tensor([
        [2, 3, 4],
    ])

    logits = model(dense, sparse)

    # Dense score:
    # 1 * 0.5 + 2 * 1.0 - 1 = 1.5
    #
    # First-order score:
    # 0.2 + 0.4 + 0.6 = 1.2
    #
    # Second-order score:
    # 11 + 17 + 39 = 67
    #
    # Total:
    # 1.5 + 1.2 + 67 = 69.7

    expected = torch.tensor([69.7])

    torch.testing.assert_close(
        logits,
        expected,
    )

    print("✅ Mathematical correctness test passed")


# ============================================================
# TEST 6 — FM Degenerates to LR
# ============================================================

def test_fm_reduces_to_lr() -> None:
    """Zero second-order embeddings should recover LR."""

    model = create_test_model()

    dense, sparse = create_test_inputs()

    with torch.no_grad():

        for embedding in model.embeddings:
            embedding.weight.zero_()

        # Give LR non-zero weights
        model.linear.dense_linear.weight.fill_(0.5)

    fm_logits = model(dense, sparse)
    lr_logits = model.linear(dense, sparse)

    torch.testing.assert_close(
        fm_logits,
        lr_logits,
    )

    print("✅ FM reduces to LR test passed")


# ============================================================
# TEST 7 — Gradient Flow
# ============================================================

def test_gradient_flow() -> None:
    """Verify that both model branches receive gradients."""

    model = create_test_model()

    dense, sparse = create_test_inputs()

    labels = torch.tensor([1.0, 0.0, 1.0])

    logits = model(dense, sparse)

    loss = nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
    )

    loss.backward()

    # Dense branch
    dense_grad = model.linear.dense_linear.weight.grad

    assert dense_grad is not None
    assert dense_grad.abs().sum().item() > 0

    # First-order embeddings
    for embedding in model.linear.embeddings:

        assert embedding.weight.grad is not None
        assert embedding.weight.grad.abs().sum().item() > 0

    # Second-order embeddings
    for embedding in model.embeddings:

        grad = embedding.weight.grad

        assert grad is not None
        assert grad.abs().sum().item() > 0

        # OOV should receive zero gradient
        torch.testing.assert_close(
            grad[OOV_IDX],
            torch.zeros(2),
        )

    print("✅ Gradient flow test passed")


# ============================================================
# TEST 8 — All OOV
# ============================================================

def test_all_oov() -> None:
    """All OOV inputs should contribute no sparse score."""

    model = create_test_model()

    dense = torch.zeros(2, 2)

    sparse = torch.full(
        (2, 3),
        OOV_IDX,
        dtype=torch.long,
    )

    logits = model(dense, sparse)

    predictions = torch.sigmoid(logits)

    torch.testing.assert_close(
        predictions,
        torch.full((2,), 0.03),
    )

    print("✅ All-OOV test passed")


# ============================================================
# TEST 9 — Invalid Configuration
# ============================================================

def test_invalid_configuration() -> None:
    """Reject invalid embedding dimensions and initializations."""

    for dim, std in [(0, 0.01), (-1, 0.01), (8, 0.0)]:

        try:
            FactorizationMachine(
                num_dense=2,
                cardinalities=[5, 6],
                initial_ctr=0.03,
                embedding_dim=dim,
                init_std=std,
            )

        except ValueError:
            pass

        else:
            raise AssertionError("Expected ValueError")

    print("✅ Invalid configuration test passed")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    """Run all Factorization Machine tests."""

    test_architecture()
    test_parameter_count()
    test_initialization()
    test_forward_shape()
    test_known_values()
    test_fm_reduces_to_lr()
    test_gradient_flow()
    test_all_oov()
    test_invalid_configuration()

    print("\n✅ All 9 FM model tests passed!")

if __name__ == "__main__":
    main()
