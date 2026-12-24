"""TEST — Vocabulary JSON persistence."""
from pathlib import Path

import pandas as pd
import pytest

from minirec.data.categorical import encode_categorical, load_vocabs, save_vocabs


def test_round_trip(tmp_path: Path) -> None:
    """Verify column order, independent indices, empty vocabulary and serving values."""
    path = tmp_path / "artifacts/vocabs.json"
    original = {"C2": {"小王": 2, "Alice": 3}, "C1": {"Alice": 2}, "C3": {}}
    save_vocabs(str(path), original)
    restored = load_vocabs(path)
    assert list(restored) == list(original)
    assert restored == original
    values = pd.Series(["Alice", "小王", None, "Bob"])
    assert encode_categorical(values, restored["C2"]).tolist() == [3, 2, 0, 1]


@pytest.mark.parametrize("data", ['{"version":2,"vocabs":{}}', '{"version":1}', '{'])
def test_invalid_file(tmp_path: Path, data: str) -> None:
    """Reject unsupported, incomplete or broken JSON."""
    path = tmp_path / "bad.json"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError):
        load_vocabs(str(path))


def test_numeric_key(tmp_path: Path) -> None:
    """Prevent silent conversion of integer category keys to strings."""
    with pytest.raises(ValueError):
        save_vocabs(tmp_path / "bad.json", {"C1": {42: 2}})  # type: ignore[dict-item]
