# 工程边界

| 文件 | 用途 |
|---|---|
| src/minirec/data/numerical.py | CORE — Data Pipeline，数值处理与 JSON 参数读写 |
| src/minirec/data/categorical.py | CORE — Data Pipeline，训练词表、表大小和编码 |
| tests/test_pipeline.py | TEST，合成数据回归测试 |
| pyproject.toml | 本地安装和测试依赖 |

原始 40 列包括 label、I1–I13 和 C1–C26。先切分，只有训练集可以 fit。对各 split 调用 handle_missing_dense 一次，先创建 13 个缺失标记再填零。fit_dense_normalizer 按列在 signed log1p 后计算均值和总体标准差，常数列用 1 作分母。transform_dense 接收填零后的原始数值和训练参数。只标准化原始 13 列，保留缺失标记。输出共 53 列。

每个 C 列独立建表，非缺失值转字符串后排序。此包约定 MISSING_IDX=0，OOV_IDX=1，已知值从 2 开始。表大小为已知类别数加 2。若旧 notebook 使用其他编号或排序，先核对再复用旧权重。词表、列顺序、normalizer 与模型权重应配套发布。

后续模型接口拟接收 float32 [B,26] 的 dense、int64 [B,26] 的 categorical，输出 logits [B]，标签为 float32 [B]。训练、评估、服务逐课添加。Notebook 用于 EDA 和 GPU 执行。
