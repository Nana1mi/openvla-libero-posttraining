# OpenVLA post-training on LIBERO-Long

**2026-12-18 · 在线 GRPO 中期快照**　[实验索引](INDEX.md) · [逐回合复算](verify_results.py) · [最新权重](https://github.com/Nana1mi/openvla-libero-posttraining/releases/tag/results-20261217) · [文件校验](SHA256SUMS)

本仓库记录 OpenVLA-7B 在 LIBERO-Long 和 LIBERO-90 上的后训练实验，以及相应的基座筛查。重点考察样本路由、失败状态上的教师纠正、训练数据选择和组合任务中的信用分配。早期 SmolVLA 实验单列。所有机器人评测均在模拟器中进行。

## LIBERO-90 单示范初始化与在线 GRPO

**12 月 18 日 18:59 中期快照。** LIBERO-10 筛查未达到预设冷启动条件，转到 LIBERO-90 后选中任务 55。每轮采样 72 条后更新 300 步。基座起点 A 完成六轮，闭环评测从 2/24 到 4/24。SFT30 起点 C 从 4/24 到 1/24。B、D 正在第三轮采样，初步结果尚不足以判断初始化差异。[中期报告](horizon/p1_results.md) · [LIBERO-10 筛查](horizon/p0_results.md) · [LIBERO-90 筛查](horizon/p1_l90_results.md) · [复算](verify_p1.py)

## 加大更新力度后，单示范 EM + SRPO 能否在新布局上保持收益？

**独立确认中，EM10 + SRPO 成功 34/48，冻结基座 33/48。** 24 个新布局各测两次，两张噪声表分别净增 5 次、净减 4 次。合并后 8 胜、7 负、33 平，双侧精确 p=1。按布局重采样的 95% 区间为 −12.50 至 +18.75 个百分点。结果未通过预设确认标准，也不能据此认定两者等效。

| 评测 | 冻结 A | EM10 B | 单示范 SFT30 | EM10 + SRPO 300 步 |
|---|---:|---:|---:|---:|
| 开发集，+92 和 +93 | 31/48 | 31/48 | 34/48 | 34/48 |
| 新布局，+95 和 +96 | 33/48 | 31/48 | 32/48 | 34/48 |

EMR2 对每个起点复用该策略在 20 个训练布局上采集的 64 条轨迹，在固定池上进行 300 步优化。下节的原始试验则在每轮更新后重新采样。两项试验分别回答更新强度和多轮在线学习的问题。

- [完整报告](horizon/emr2/results.md) · [确认协议](horizon/emr2/protocol.md) · [初始化诊断](horizon/emr2/diagnostics.md) · [528 条新增闭环记录](horizon/emr2/episodes/) · [配对统计](horizon/emr2/paired.csv)
- [构造训练池](horizon/emr2_pool.py) · [初始化](horizon/emr2_warm.py) · [训练](horizon/emr2_fit.py) · [评测](horizon/emr2_roll.py) · [复算](verify_emr2.py)

## 一条示范做熵最小化，再接两轮原版 SRPO，有效吗？

**两组试验的预设终点均为 17/24，与冻结基座持平。** 同一条成功示范用于后训练。OpenVLA-7B 基座此前已在 LIBERO 上训练。EM 在自身动作前缀上最小化熵，只有 SFT 使用专家动作标签。随后按同一初始布局分组在线采样，每一轮都从该臂实际权重出发。

| 方法 | 每组 8 条 · 第 1 轮 | 第 2 轮 | 每组 2 条 · 第 1 轮 | 第 2 轮 |
|---|---:|---:|---:|---:|
| 冻结及仅 EM（各自固定参考） | 17 | 17 | 17 | 17 |
| GRPO | 16 | 16 | 16 | 19 |
| 原版 SRPO | 14 | 17 | 16 | 13 |
| EM + GRPO | 17 | 16 | 16 | 15 |
| **EM + 原版 SRPO** | **16** | **17** | **19** | **17** |
| 单示范 SFT + 原版 SRPO | 15 | 11 | 19 | 16 |

分母均为同一组 24 个布局。两组终轮相对冻结的配对胜负分别为 5 胜 5 负、4 胜 4 负。训练布局与每组采样量同时变化，不能单独归因于组大小。补充试验把每个训练起点限制为两次机会，冻结和 EM 首轮都成功 23/32，都有 1 个全失败组和 7 个混合组。没有观察到稳定的冷启动改善。

| 试验 | 协议与分析 | 主要代码 | 结果表 |
|---|---|---|---|
| 主试验 | [协议](horizon/oneshot_protocol.md) · [终验](horizon/oneshot_results.md) | [采样](horizon/oneshot_roll.py) · [训练](horizon/oneshot_fit.py) · [核验](horizon/oneshot_check.py) | [闭环](horizon/oneshot/round2_summary.csv) · [配对](horizon/oneshot/round2_pairs.csv) |
| 冷启动补充 | [协议](horizon/duo_protocol.md) · [冷启动](horizon/duo_support.md) · [终验](horizon/duo_results.md) | [采样](horizon/duo_roll.py) · [训练](horizon/duo_fit.py) · [核验](horizon/duo_check.py) | [闭环](horizon/duo/round2_summary.csv) · [配对](horizon/duo/round2_pairs.csv) |

主试验新增 256 条在线、312 条留出。补充试验新增 256 条在线、240 条留出，初始三臂的 72 条留出来自主试验。两组不能合并为独立复现。

## 原版 SRPO 的优势能否延续

**首轮相对完整 GRPO 多成功 5 个布局，第二轮少 2 个。** 两轮使用同一训练链的不同检查点，每轮在四项任务上各评测 8 个新布局。同一轮各臂共享起点和随机表。结果未支持稳定领先的假设。

| 方法 | 第 1 轮 /32 | 第 2 轮 /32 |
|---|---:|---:|
| 冻结基座 | 21 | 14 |
| 成功轨迹 SFT | 17 | 15 |
| 完整 GRPO | 18 | 17 |
| SDPO | 20 | 16 |
| SRPO 去掉教师熵权重 | 18 | 15 |
| SRPO 完整路由 | 23 | 15 |

[原论文与迁移边界](horizon/original_reading.md) · [第一轮](horizon/original_results.md) · [第二轮](horizon/online2_results.md) · [教师纠正实验](horizon/probe2_results.md)

在完整采样组内计算优势。成功轨迹进入 GRPO，失败且有同组教师时进入 SDPO，缺少教师则回退至 GRPO。教师根据学生访问的状态和动作前缀预测。教师熵用来分配监督强度。学生策略是否降熵需要另行测量。第二轮纠正检验中，EMA 教师在 26 条分叉中成功 3 次，集中于一个微波炉布局。该结果限于本次教师构造和参数适配范围。

## 其他已验收结果

| 研究问题 | 观察 | 证据 |
|---|---|---|
| 反向路由是否互补 | 416 回合中，组合 31/64，成功 SFT 40/64，单教师 34/64，失败项 29/64，完整 GRPO 30/64。冻结只跑一次，为 16/32 | [贡献拆解](horizon/isolate_results.md) |
| 子指令分歧能否改善样本选择 | 两个训练池均高于 GRPO、SFT 和错位对照。独立复测为 27/48，低于简单熵加权 29/48 | [首轮](horizon/clause_eval/summary.csv) · [复测](horizon/retest_eval/summary.csv) |
| 失败后是否值得原地重试 | 末四层 Q/V LoRA 的全新采集 30/48，失败重试 21/48，打乱 27/48，全重试 22/48，冻结 23/48。全新采集的增量集中在白杯与布丁 | [240 回合](horizon/retry_results.md) |
| 是否存在只改两步才能修复的失败 | 在固定后缀的 42 条失败中未观察到，仅能回答开环反事实问题 | [320 次回放](horizon/credit_results.md) |
| 委托任选时能否利用布局 | 同轮事后择优 23/24，独立噪声互选 19.75/24，固定较优分支和坐标回归均为 20/24 | [144 回合](horizon/option_results.md) |
| 白杯与布丁的复测能否重现增益 | 64 条训练采样和 72 条独立留出已验收。新旧权重各 13/24，冻结 11/24 | [Renew](horizon/renew_results.md) |
| 目标尚未明确时能否兼顾两种请求 | 192 条轨迹中，等待的联立成功为 8/24，动作均值为 0/24 | [Ready](horizon/ready_results.md) |

## 如何复核

在仓库根目录用 Python 3.10 或以上运行，无需下载模型或使用 GPU。

```bash
python -B verify_results.py
```

脚本校验公开文件摘要，按逐回合记录重算主要结果，检查配对、训练池规模及采样臂。不同试验共享部分布局与数据，不能把所有 CSV 的行数相加作为独立样本数。

- [实验索引](INDEX.md) 提供各目录的研究文档和 CSV。优先看各实验的终表、判据与结果报告。部分文件是较早的阶段快照，可能被后来的复测修订。
- [ARTIFACTS.csv](ARTIFACTS.csv) 记录各压缩包中的增量权重及 SHA-256。[发布包校验值](RELEASE_SHA256.txt) 用于下载校验。完整基座、数据集与原始大规模仿真缓存未收录。
- 训练和审计代码保留原实验相对目录。服务器标识和机器路径已替换，私有启动器、访问凭据、运行日志及调度状态已移除。部分脚本依赖原始轨迹、特定软件版本和设备设置，无法从公开文件直接重跑全量训练。单示范试验的 `lineage.csv` 中 `data` 字段指向路径替换后的公开采样表摘要，[原始与公开摘要对照](TRAINING_SOURCES.csv)保留两者。权重及原始轨迹的摘要保持不变。
- 本仓库属于探索性研究。单一训练池、单个任务或少数布局的正向结果均需独立验证。协议、机制诊断、仿真结果和合成检验在各自文档中区分。

## EMR2 检查点与复算

[12 月 17 日发布包](https://github.com/Nana1mi/openvla-libero-posttraining/releases/tag/results-20261217)含 [9 份新增权重](ARTIFACTS_20261217.csv)。合并程序核验 [21 个分卷](PARTS_20261217_SHA256.txt)、[整包摘要](RELEASE_20261217_SHA256.txt)以及包内各文件。A 和 B 沿用下方 12 月 16 日的检查点。仅复算表格时只需最后一条命令。

```bash
gh release download results-20261217 -R Nana1mi/openvla-libero-posttraining --dir downloads --skip-existing
python -B restore_artifacts.py downloads --snapshot 20261217
python -B verify_emr2.py
```

## 单示范试验的检查点

[2026-12-16 Release](https://github.com/Nana1mi/openvla-libero-posttraining/releases/tag/results-20261216) 提供两组各 13 份检查点，包含初始 A/B/S 和两轮 C–G。三份初始化在两组中重复保存。每个压缩包有 30 个分卷。文件见[清单](ARTIFACTS_20261216.csv)、[分卷摘要](PARTS_20261216_SHA256.txt)和[整包摘要](RELEASE_20261216_SHA256.txt)。

```bash
gh release download results-20261216 -R Nana1mi/openvla-libero-posttraining --dir downloads --skip-existing
python -B restore_artifacts.py downloads --snapshot 20261216
```

合并程序校验压缩包及各成员，不加载模型。需要复核权重来源时，可将校验后的两个 ZIP 按原目录结构解压到仓库根目录，使用 Python 3.11 或更高版本运行以下 CPU 检查。只复核统计表时直接执行上方的 verify_results.py 即可。

```bash
python -B horizon/oneshot_check.py --round 2
python -B horizon/oneshot_mechanism.py 2
python -B horizon/duo_check.py --round 2
python -B horizon/duo_mechanism.py 2
python -B horizon/duo_support_audit.py
```

## 训练代码入口

- [主试验布局与示范检查](horizon/oneshot_plan.py)生成采样计划。[训练模块](horizon/oneshot_fit.py)的 `warm` 构造冻结、EM 和 SFT 三个起点，`online` 使用每轮新数据更新。公共损失见 [original_fit.py](horizon/original_fit.py)。
- [补充试验计划](horizon/duo_plan.py)复用主试验初始化。[继续条件](horizon/duo_gate.py)仅读取两组在线采样，[路由核验](horizon/duo_support_audit.py)分别统计全成功、全失败和混合组。
- [Renew](horizon/renew_fit.py) 和 [Ready](horizon/ready_eval.py) 对应独立复测与延迟指令评测。原始策略推理见 [native/policy.py](native/policy.py)，模型版本与分片摘要见 [native/fetch.py](native/fetch.py)。

训练程序会检查已有目录并复用已完成的阶段。重新采样时应在单独的运行目录生成新计划，保留本仓库的归档表用于比对。需自行配置 LIBERO、模型、示范、设备及本地路径。依赖逐帧图像和隐状态的诊断需要原始仿真包。

## 早期试验的训练产物

在仓库根目录执行以下命令。也可以在 [GitHub Release](https://github.com/Nana1mi/openvla-libero-posttraining/releases/tag/results-20261215) 手动下载所有 `.partNNN` 分卷及 `openvla-lora.zip`，放入同一个 `downloads` 目录，再执行第二条命令。

```bash
gh release download results-20261215 -R Nana1mi/openvla-libero-posttraining --dir downloads --skip-existing
python -B restore_artifacts.py downloads
```

[合并脚本](restore_artifacts.py) 使用仓库中的[分卷摘要](PARTS_SHA256.txt)、[整包摘要](RELEASE_SHA256.txt)和[文件清单](ARTIFACTS.csv)逐级校验。脚本保留分卷，不解压或执行权重文件。已有整包只做校验。下载和合并共需约 650 MB 空间。

| 压缩包 | 内容 | 文件数 |
|---|---|---:|
| `openvla-srpo-round1.zip` | 第一轮在线训练的五个非冻结对照 | 5 |
| `openvla-srpo-round2.zip` | 第二轮在线训练的五个非冻结对照 | 5 |
| `openvla-lora.zip` | LoRA 增量权重，含 Renew 复测 | 11 |
| `early-heads.zip` | 早期动作头与选择器 | 93 |
