# Day 2 · Step 2.6.4.3 已完成

**2.6.4.3 Save & Load Vocabulary Artifact 已完成。** 已讲训练与推理映射一致性，两个 ID 交换索引的练习三题均答对。已确认理解。已按学员请求示范 JSON 保存和加载。下一步串联 fit / transform。无需重发 Colab 初始化。

## 学习记录

- Day 1 已练习 CTR logistic regression、sigmoid、BCE with logits、手算梯度、autograd、SGD、batch shape、梯度累加与评估基础。
- Day 2 已练习 one-hot、Embedding、重复 ID 的梯度与 coalesce、toy CTRDataset / DataLoader / CTRModel、SparseAdam + Adam。按样本累计 epoch loss，用每批 mean loss 乘实际批大小，最后除总样本数。已讨论 train / validation / test、特征泄漏与冷启动。
- 已完成 Criteo EDA、缺失处理、signed log、标准化、保存与加载 dense normalizer、分列词表、编码及 OOV 分析。包内重建了这部分预处理代码和合成测试。早期 toy 练习留在 notebook。

## 先前 notebook 的观测值

课程使用 Hugging Face criteo/CriteoClickLogs 的 100,000 行样本。按原顺序切分 80,000 / 10,000 / 10,000，时间顺序未证实。全样本 CTR 3.078%，I4 缺失 44.554%，训练集 I8 最小值 −1。全量训练词表下训练 OOV 为 0%，验证集 C20 为 23.81%，C1 为 23.12%，C22 为 21.99%。复查时先核对数据版本和行序。

## 后续

词表持久化 → 串联 fit / transform → PyTorch Dataset → 真实 LR 训练与 AUC、LogLoss、Calibration → Day 3 FM → Day 4 AWS。OOV 行置零是待试验的 baseline。尚未在此包中验证真实数据、训练模型或部署服务。

## 本地迁移验证（课程仍停在 2.6.4.2）

- 已讲内容无变化。已在 Python 3.13.5 的 .venv 中运行全部合成测试，10 项测试及 7 个子测试通过，pip check 通过。
- 额外检查发现类别 ID 未按架构说明统一转字符串。整数与字符串混合排序会报错，训练与推理类型不一致可能误判 OOV。源码未改，待确认实际列类型及处理约定。
- 真实数据、旧 artifacts、模型训练与部署仍未在本地验证。
- 本地已跑 pytest，15 项和 7 个子测试全部通过，包含新增的 5 项词表测试。真实数据待验证。

- 已练习嵌套字典遍历，四组对应关系和顺序正确，已说明 print 的输出格式。后续代码只在聊天中给出，由学员粘贴运行，助手负责 review。

## Step 2.6.4.4 进行中
- 已讲 fit / transform。学员正确解释了 validation 应复用训练集统计量的原因。已给 pandas 标准化练习，待运行验证。
- 本地已跑 pandas 示例，train / validation 标准化均值分别为 0 和约 22.05。学员理解分布偏移，待复习取值范围与均值的区别。
- 已答对 Test 标准化均值约 −1.23，提醒 Python 运算优先级。下一练习为 categorical transform，待回答。
- Categorical 编码三题答对。加快节奏，合并重复练习。已给完整 fit / transform 示例，待学员运行。
