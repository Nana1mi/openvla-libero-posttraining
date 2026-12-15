# 复核入口

[结论](report.md) · [预设](protocol.md) · [原文与边界](reading.md) · [上一轮模型环境](../native/README.md)

实验根目录 `/opt/vla-study`。使用同一份 `native/model`、`native/openvla`、`native/deps`、`demo0.npz` 和指定的单卡保护脚本。模型 OpenVLA-7B finetuned libero-10，revision `80970322773f81baa2e22fe495d0487b93a05cfa`，7,541,237,184 参数全冻结。`start.sh` 读取 `native/launch.sh` 的前置检查，包括指定 UUID、占用、单卡锁、EGL 和离线权重验证。禁止在原结果目录覆盖重跑。以下命令用于包含相同依赖的独立空输出副本，当前结果不需要重新采集。

```bash
bash teacher/start.sh collect 0 1 2 >teacher/collect.log 2>&1
bash teacher/start.sh branches >teacher/resume.log 2>&1
```

以下核验仅使用 CPU 和 NumPy，在含 `teacher/raw/` 的副本执行。重新计算会刷新同名汇总表。`paired.csv` 与 `loc*.csv` 由模拟器写出，不能仅用空文件夹执行分析。

```bash
../vla_restart_1212/env/bin/python -B teacher/analyze.py baseline branch
../vla_restart_1212/env/bin/python -B teacher/diagnostic.py ci contrast
```

## 表格与原始文件

- `entropy_steps.csv` 是逐步预动作观测，步号从 1 起。`entropy_episodes.csv` 每条轨迹按窗口和物理阶段聚合；`entropy.csv` 以轨迹等权，`pool` 汇总全部样本，单任务另报。`intervals.csv` 用 5000 次任务×结局分层布局重抽样，仅对已有样本条件化，第三任务唯一失败必然被重复抽中。`crossfit.csv` 的预测目标为失败；按种子末两位分 12 折，每折每任务留出一个布局，正则逻辑回归 L2=4，训练折标准化。未在同一折调参。
- `paired.csv` 每布局每臂一行。`t` 为从零开始的控制步，`target` 为未完成目标索引；`rgb_exact` 比较原采集与重渲染图像，不是组内图像是否相同。`length` 包含包装和起始 token；`kl` 是首步在共同基座前缀上的 KL(q‖base)，`base_nll` 是基座采样动作的负对数似然，二者按七个 token 取均值。`dx/dr/dg` 是首步平移、旋转、夹爪相对基座动作的差异，不是专家误差。`lift40` 为前 40 步目标最大正向抬升，单位 m，`contact40/wrong40` 是对剩余物体及已入篮物体是否曾接触，`lost40` 是已完成目标是否曾丢失。`summary.csv`、`gate.csv` 保存分组与判定。
- `aligned.csv`、`expert.csv` 为单示范对齐诊断。`contrast.csv` 用概率向量差而非参数梯度算余弦；`tv_pm` 是正负间总变差，`tv_neutral` 是中性与基座的总变差。`localization.csv` 首动作候选的打分一致率按每状态内可区分的动作对算，`top_gain` 是按对数比选取后相对基座的物理评分差。并非闭环成功率。
- `manifest.csv` 列原始 NPZ 的大小与 SHA-256；`audit.csv` 列分叉文件、采样边界和首次变化步，-1 表示 12 步接管均相同。`raw/b` 开头是基线，`c` 候选，`p` 同前缀，`f` 自由闭环，`loc` 首动作反事实，`a` 专家对齐。大文件以服务器原件为准。`b/f` 保存原始动作、状态、采样噪声、动作 logits 和成功奖励；非全程 RGB 视频。基座原生 BF16 logits 经原包装 FP16 转存后扩展为 FP32，不能据此宣称模型用了 FP32 推理。

## 审计细节

动作 ID `[31744,32000)`，T=1、不截 top-p；自回归条件基于本步前面实际采样的 token。原生解码 255 个中心，末端裁剪，夹爪反向二值化：解码值大于 0.5 发执行命令 −1，否则 +1。对应合法区间内行号 0 至 64 开。记录逐步合法质量；由 logits 复算归一化、采样 CDF、夹爪方向和环境谓词。每组共同状态、重渲染图像、夹爪积分、求解器 warmstart 使用同一摘要，另逐像素检查输入图；未声称恢复了原在线环境的所有历史缓存。首动作回放基座控制序列须重现原 12 步位置和谓词。

第一次分叉脚本为 `branches_initial.py`，日志 `branches.log`。试跑完成后 91204 单条与批量采样差异触发断言，当时尚未对验证集执行评测动作。`branches.py` 在相同 batch 形状下复核原生 logits 和动作，另记录单条采样差异；`resume.log` 为续跑日志。前面已写入的 28 条保留。91204/5 的候选重复计算，断言 token 和偏置逐项相同。另将 FP32 对 FP64 的 KL 重算检查从仅绝对 2e−6 改为绝对与相对各 2e−6（原一项在 KL=20.47 的绝对差 7.89e−6）。不影响决策或结果。
