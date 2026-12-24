"""TEST — Standard library tests, also discoverable by pytest."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from minirec.data import categorical as cat
from minirec.data import numerical as num


class PipelineTests(unittest.TestCase):
    def setUp(self) -> None:
        self.cols = ["I1", "I2"]
        self.raw = pd.DataFrame({"I1": [-1, None, 1], "I2": [5]*3,
                                 "C1": ["B", "A", None], "label": [1, 0, 0]})
        self.train = num.handle_missing_dense(self.raw, self.cols)
        self.m, self.s = num.fit_dense_normalizer(self.train, self.cols)

    def test_missing(self) -> None:
        self.assertEqual(self.train.I1_missing.tolist(), [0, 1, 0])
        self.assertEqual(self.train.I1.tolist(), [-1, 0, 1])
        self.assertTrue(pd.isna(self.raw.I1.iloc[1]))
        with self.assertRaises(ValueError):
            num.handle_missing_dense(self.train, self.cols)

    def test_signed_log(self) -> None:
        np.testing.assert_allclose(num.signed_log_transform(np.array([-1., 0., 1.])),
                                   [-np.log(2), 0, np.log(2)])

    def test_fit(self) -> None:
        np.testing.assert_allclose(self.m, [0, np.log(6)])
        np.testing.assert_allclose(self.s, [np.log(2)*np.sqrt(2/3), 1])

    def test_transform(self) -> None:
        out = num.transform_dense(self.train, self.cols, self.m, self.s)
        np.testing.assert_allclose(out[self.cols].std(ddof=0), [1, 0], atol=1e-6)
        np.testing.assert_allclose(out[self.cols].mean(), 0, atol=1e-6)
        self.assertEqual(out.I1.dtype, np.float32)
        pd.testing.assert_series_equal(out.I1_missing, self.train.I1_missing)

    def test_no_refit(self) -> None:
        val = pd.DataFrame({"I1": [3., 7.], "I2": [5., 5.]})
        out = num.transform_dense(val, self.cols, self.m, self.s)
        self.assertAlmostEqual(out.I1.iloc[0], np.log(4)/self.s[0], places=5)
        single = num.transform_dense(val.iloc[:1], self.cols, self.m, self.s)
        pd.testing.assert_frame_equal(single, out.iloc[:1])

    def test_artifact(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"new"/"norm.json"
            num.save_dense_normalizer(path, self.cols, self.m, self.s)
            cols, mean, std = num.load_dense_normalizer(path)
            self.assertEqual(cols, self.cols)
            np.testing.assert_array_equal(mean, self.m)
            np.testing.assert_array_equal(std, self.s)
            data = json.loads(path.read_text())
            for key, value in [("version", 2), ("transform", "x"), ("std", [1, 0]),
                               ("mean", [np.inf, 2]), ("std", [-1, 2]), ("mean", [1]),
                               ("dense_cols", ["I1", "I1"])]:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    path.write_text(json.dumps({**data, key: value}))
                    num.load_dense_normalizer(path)

    def test_vocab(self) -> None:
        s = pd.Series(["B", None, "A", pd.NA, np.nan, "B"])
        self.assertEqual(cat.build_vocab(s), {"A": 2, "B": 3})
        self.assertEqual(cat.build_vocab(s), cat.build_vocab(s[::-1]))

    def test_empty(self) -> None:
        for values in ([], [pd.NA, None]):
            self.assertEqual(cat.build_vocab(pd.Series(values, dtype=object)), {})
        self.assertEqual(cat.encode_categorical(pd.Series(["A", None]), {}).tolist(), [1, 0])

    def test_independent(self) -> None:
        df = self.raw.assign(C2=["B", "C", "D"])
        vocab = cat.build_all_vocabs(df, ["C1", "C2"])
        self.assertEqual(cat.get_cardinalities(vocab), {"C1": 4, "C2": 5})
        self.assertEqual((vocab["C1"]["B"], vocab["C2"]["B"]), (3, 2))

    def test_encoding(self) -> None:
        val = self.train.assign(C1=["X", None, "A"]).set_axis([11, 22, 33])
        vocab = cat.build_all_vocabs(self.train, ["C1"])
        out = cat.encode_all_categoricals(val, ["C1"], vocab)
        self.assertEqual(out.C1.tolist(), [1, 0, 2])
        self.assertEqual(out.C1.dtype, np.int64)
        self.assertNotIn("X", vocab["C1"])
        self.assertEqual(val.C1.iloc[0], "X")
        pd.testing.assert_frame_equal(out.drop(columns="C1"), val.drop(columns="C1"))
