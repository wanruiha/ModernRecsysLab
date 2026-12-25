import numpy as np
import pandas as pd
import torch

from torch.utils.data import Dataset

from minirec.data.criteo import DENSE_COLS, SPARSE_COLS


MISSING_COLS = [
    f"{col}_missing" for col in DENSE_COLS
]

ALL_DENSE_COLS = DENSE_COLS + MISSING_COLS


class CriteoDataset(Dataset):

    def __init__(self, df: pd.DataFrame) -> None:
        """Convert a processed DataFrame into tensors."""

        self.dense_features = torch.from_numpy(
            df[ALL_DENSE_COLS].to_numpy(dtype=np.float32, copy=True)
        )

        self.sparse_features = torch.from_numpy(
            df[SPARSE_COLS].to_numpy(dtype=np.int64, copy=True)
        )

        self.labels = torch.from_numpy(
            df["label"].to_numpy(dtype=np.float32, copy=True)
        )

    def __len__(self) -> int:
        """Return the number of samples."""

        # TODO 4
        return len(self.labels)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return dense features, sparse features and label."""

        return (
            self.dense_features[idx],
            self.sparse_features[idx],
            self.labels[idx],
        )