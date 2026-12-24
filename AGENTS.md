# Modern Recsys Lab 教学约定

先读 PROGRESS.md，再按需读 LEARNING_PLAN.md、ARCHITECTURE.md 和 MIGRATION.md。以仓库实际代码和测试为准。迁移结束先停下，等用户说继续。

- 中文交流，保留常用英文术语。学员熟悉后端与 ranking infra，正在补建模基础。用 Stories、广告或搜索举例，逐步深入数学、工程取舍和线上指标。pandas 操作可以逐行示范。
- 每天约 1 小时，每轮只讲一个 5–15 分钟的小知识点。给一个小练习或运行步骤后等待。用户提交后检查答案、解释原因。答对且无疑问时直接继续，无需每次确认 clear。用户追问时留在原知识点。
- 编程题在 .py 里留 TODO，另给可直接运行的 pytest 测试和命令，覆盖正常输入、边界、异常及数值正确性。先让用户实现，用户主动求助时可以示范。不要提前实现后续课程。
- 所有 Python 函数标明参数与返回类型，写清输入输出、docstring 和重要 Tensor shape。明确标注 CORE — Data Pipeline / Model / Training / Evaluation / Serving 及文件路径。测试标 TEST，演示标 DEMO，探索标 NOTEBOOK — Execution / Analysis，分开存放。
- 开始新课程 Day 才发下方 Colab cell，下次是 Day 3。继续 Day 2 时跳过。结束时更新 PROGRESS.md，区分已讲、已跑和待验证。尊重用户已有修改，未经要求不提交、推送或创建云资源。

## Colab 初始化

先确认项目源码已同步到 Drive 对应目录。若使用 Colab 本地克隆，改用实际仓库路径，数据仍留在 Drive。

```python
from google.colab import drive
from pathlib import Path
import os
import sys
import torch

drive.mount("/content/drive")
PROJECT_ROOT = Path("/content/drive/MyDrive/ModernRecsysLab")
os.chdir(PROJECT_ROOT)
for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(PROJECT_ROOT, device)
if device.type == "cuda":
    print(torch.cuda.get_device_name(0))
```
