import math

import torch
import torch.nn as nn

from minirec.data.categorical import OOV_IDX

class LogisticRegression(nn.Module):

    def __init__(
        self, 
        num_dense: int, 
        cardinalities: list[int], 
        initial_ctr: float
    ) -> None:

        super().__init__()

        if not 0 < initial_ctr < 1:
            raise ValueError("initial_ctr must be between 0 and 1")

        self.dense_linear = nn.Linear(num_dense, 1)

        self.embeddings = nn.ModuleList([
            nn.Embedding(
                num_embeddings=cardinality,
                embedding_dim=1,
                padding_idx=OOV_IDX
            )
            for cardinality in cardinalities
        ])

        nn.init.zeros_(self.dense_linear.weight)

        for embedding in self.embeddings:
            nn.init.zeros_(embedding.weight)

        initial_bias = math.log(
            initial_ctr / (1 - initial_ctr)
        )

        nn.init.constant_(
            self.dense_linear.bias,
            initial_bias,
        )

    def forward(
        self,
        dense: torch.Tensor,
        sparse: torch.Tensor,
    ) -> torch.Tensor:
        dense_score = self.dense_linear(dense)

        feature_scores = [
            embedding(sparse[:, i])
            for i, embedding in enumerate(self.embeddings)
        ]

        sparse_score = sum(feature_scores)

        return (dense_score + sparse_score).squeeze(-1)




# ============================================================
# TEST
# ============================================================

def test_logistic_regression() -> None:
    """Validate LR architecture and mathematical correctness."""

    model = LogisticRegression(
        num_dense=2,
        cardinalities=[5, 6],
        initial_ctr=0.03,
    )

    dense = torch.tensor([
        [1.0, 2.0],
        [3.0, 4.0],
        [0.0, 0.0],
    ])

    sparse = torch.tensor([
        [2, 3],
        [3, 4],
        [1, 1],
    ])

    # Test 1: Output shape
    logits = model(dense, sparse)

    assert logits.shape == (3,)

    # Test 2: Initial prediction equals training CTR
    predictions = torch.sigmoid(logits)

    torch.testing.assert_close(
        predictions,
        torch.full((3,), 0.03),
    )

    # Test 3: Parameter count
    num_params = sum(
        p.numel() for p in model.parameters()
    )

    # Dense weights + bias + embedding tables
    assert num_params == 2 + 1 + 5 + 6

    # Test 4: Manually assign model parameters
    with torch.no_grad():
        model.dense_linear.weight.copy_(
            torch.tensor([[0.5, 1.0]])
        )

        model.dense_linear.bias.fill_(-1.0)

        model.embeddings[0].weight[2] = 0.2
        model.embeddings[0].weight[3] = 0.3

        model.embeddings[1].weight[3] = 0.4
        model.embeddings[1].weight[4] = 0.5

    logits = model(dense, sparse)

    # Sample 1:
    # 1*0.5 + 2*1.0 - 1 + 0.2 + 0.4 = 2.1

    # Sample 2:
    # 3*0.5 + 4*1.0 - 1 + 0.3 + 0.5 = 5.3

    # Sample 3:
    # 0 + 0 - 1 + 0 + 0 = -1.0

    expected = torch.tensor([2.1, 5.3, -1.0])

    torch.testing.assert_close(logits, expected)

    # Test 5: Batch size of one
    single_output = model(dense[:1], sparse[:1])

    assert single_output.shape == (1,)

    # Test 6: Backpropagation
    labels = torch.tensor([1., 0., 1.])

    loss = nn.functional.binary_cross_entropy_with_logits(
        logits,
        labels,
    )

    loss.backward()

    assert model.dense_linear.weight.grad is not None

    for embedding in model.embeddings:
        assert embedding.weight.grad is not None

        # OOV embedding must receive zero gradient
        torch.testing.assert_close(
            embedding.weight.grad[OOV_IDX],
            torch.zeros(1),
        )

    # Test 7: Known categories receive gradients
    assert model.embeddings[0].weight.grad[2].item() != 0

    # Test 8: Invalid initial CTR
    for invalid_ctr in [0.0, 1.0, -0.1, 1.1]:
        try:
            LogisticRegression(2, [5, 6], invalid_ctr)
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid CTR was accepted")

    print("✅ Logistic Regression passed all 8 checks")


def main() -> None:
    """Run model tests."""

    test_logistic_regression()

if __name__ == "__main__":
    main()
