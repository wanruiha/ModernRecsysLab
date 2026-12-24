# 本地迁移

在已有 Git 仓库根目录操作。先检查 git status 和压缩包路径，在临时目录解压。仅拷贝不存在的文件，同名文件先比较，保留原有内容并报告冲突。保留 .git 和 README。若已存在 AGENTS.md，优先保留本地规则并协调课程说明。

按需把下列缺失项追加到根目录 .gitignore。根路径 /data/ 可避免忽略 src/minirec/data。

```gitignore
/.venv/
/data/
/artifacts/
/checkpoints/
/experiments/
__pycache__/
*.py[cod]
*.egg-info/
.pytest_cache/
.env
```

使用 Python 3.10 以上。已有合适的虚拟环境时复用，跳过创建步骤。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,data]'
.venv/bin/python -m pytest -q
git status --short
```

在 VS Code 选择 .venv/bin/python。测试使用合成数据。data extra 提供 pyarrow，当前测试不依赖 GPU 或 PyTorch。后续模型课再安装 PyTorch。

若需要核对原始数据，先在 Drive 检查 MyDrive/ModernRecsysLab/data/raw/criteo/criteo_100k.parquet 或 notebook 的实际路径。数据和旧 artifacts 未打包，无需为迁移重新下载。GitHub 同步代码，Drive 保留数据和训练产物。登录同一账号后仍应让新的 Codex 会话读取交接文档。
