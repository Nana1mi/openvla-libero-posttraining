# OpenVLA post-training on LIBERO-Long

**2026-12-15 · 研究快照**　[实验索引](INDEX.md) · [逐回合复算](verify_results.py) · [增量权重](https://github.com/Nana1mi/openvla-libero-posttraining/releases/tag/results-20261215) · [文件校验](SHA256SUMS)

本仓库记录 OpenVLA-7B 在 LIBERO-Long 上的后训练实验。重点考察样本路由、失败状态上的教师纠正、训练数据选择和组合任务中的信用分配。早期 SmolVLA 实验单列。所有机器人评测均在模拟器中进行。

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

**独立复测进度**　[Renew](horizon/renew_protocol.md) 已独立采集 64 条训练轨迹，得到 40 条成功轨迹，并完成 [48 步 LoRA 训练](horizon/renew/fits.csv)。截至本快照，72 条独立留出评测尚未验收。训练数据的成功率不代表新模型在测试集的表现。

## 如何复核

在仓库根目录用 Python 3.10 或以上运行，无需下载模型或使用 GPU。

```bash
python -B verify_results.py
```

脚本校验公开文件摘要，按逐回合记录重算主要结果，检查配对、训练池规模及采样臂。不同试验共享部分布局与数据，不能把所有 CSV 的行数相加作为独立样本数。

- [实验索引](INDEX.md) 提供各目录的研究文档和 CSV。优先看各实验的终表、判据与结果报告。部分文件是较早的阶段快照，可能被后来的复测修订。
- [ARTIFACTS.csv](ARTIFACTS.csv) 记录各压缩包中的增量权重及 SHA-256。[发布包校验值](RELEASE_SHA256.txt) 用于下载校验。完整基座、数据集与原始大规模仿真缓存未收录。
- 训练和审计代码保留原实验相对目录。服务器标识和机器路径已替换，私有启动器、访问凭据、运行日志及调度状态已移除。部分脚本依赖原始轨迹、特定软件版本和设备设置，无法从公开文件直接重跑全量训练。源表中原始哈希对应采集时的文件，公开副本以 SHA256SUMS 为准。
- 本仓库属于探索性研究。单一训练池、单个任务或少数布局的正向结果均需独立验证。协议、机制诊断、仿真结果和合成检验在各自文档中区分。

## 下载并校验训练产物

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
