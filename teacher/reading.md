# 六篇原文与本实验的关系

以下根据 arXiv HTML 全文中方法、公式和相应消融整理。固定版本在各条标题中给出。链接按论文编号指向相应原文，以下分析不等于复现实验。

## 1. 动作教师与文本特权

**Kejing Wang 等，ROAD-VLA: Robust Online Adaptation via Self-Distillation for Vision-Language-Action Models，[2606.25800v1](https://arxiv.org/html/2606.25800v1)，§4.2、§5.5、附录理论部分。** 作者对示范、检索、高层计划等特权形式提出局限。VR-UnseenTable 消融中，文本版 75.8%，PPO 87.2%，完整方法 91.5%。这是特定仿真设置和训练流程下的结果，并不说明每种文本提示都对控制无用。

原方法先把冻结参考 critic 的优势校准到在线 critic 的尺度，符号一致才混合，否则用在线估计。标准化并裁剪后得到 ω，在已采动作每个 token 的对应 logit 上加 ηω，得到 q*=softmax(z+ηωe_a)。最终 AGD 用 KL(q*‖π)，不要把前文通用自蒸馏介绍中的 JSD 当成最终配置。理论下界依赖优势校准与教师拟合误差，并不保证任意短期分数都能改善长期回报。

本轮只借鉴 logit 修正。用独立仿真候选代替双 critic，把多条候选的权重累加到对应位置，随后对新状态按相对时间施加固定修正。该变体具有额外环境预算、短视和分支偏离后信息过期的风险，不能称作复现 ROAD-VLA。即使有效，仍需与等交互预算的候选选择、把同样权重直接用于 RL、打乱位置的修正作比较。

**Gorjan Radevski 等，On-Policy Self-Distillation Does Not Require Verified Privileged Information，[2611.35936v1](https://arxiv.org/html/2611.35936v1)，§2、§3.1 至 3.3、限制。** 在有正确也有错误专家解的同一批题上训练，文本正确与错误上下文均为 +1.95，视觉语言为 +3.69 与 +2.98。冻结模型，对同一学生前缀比较上下文改变后的 token 信号。跨题错配削弱信号，视觉语言尤其明显；不能据此把任意误导提示当成合格的负教师。最终答案错的推理链仍可能含大量正确中间步骤，论文也特别指出近似正确样本和筛题的限制。

与机械臂有关的可证伪解释是：语言能指明目标，但未必精确标定闭合时刻、相对位姿和接触后修正。另一个解释是提示格式偏离微调分布，所有续写都会扰动同一批 token。区分二者要看同模板语义互换、中性扰动、同前缀差分和同状态执行，不能仅看提示后的 KL。本文未直接检验机器人。

## 2. 对比、蒸馏和路由

**Leyi Pan 等，RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation，[2606.11709v1](https://arxiv.org/html/2606.11709v1)，§3 至 4、附录 A。** 从同一问题的组内兄弟轨迹取正负参考，排除自己，用相同模板；负侧先平均概率再取对数。信号是实际采样 token 上的 log q+ 减 log q−，而不是两个完整 KL 的无界相减。阈值筛选、保持优势方向的截断调制及两路独立归一化使结果奖励仍决定方向。原文也有对比信号与 OPSD 的组合实验。故不能把“双教师”“正负 log 比”“共同模板抵消提示风格”本身当原创。机器人任务的关键未决条件是：这个差分能否在固定物理状态下定位更好或更坏的具体控制动作。

**Siyan Zhao 等，Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models，[2601.18734v4](https://arxiv.org/html/2601.18734v4)，OPSD 目标与实验。** 学生自行生成，教师和学生共享参数，教师多见参考答案；二者始终在学生已经走到的同一前缀上比较完整分布。目标允许一般散度，包括广义 JSD。教师自行滚出的另一条轨迹不能直接按时间索引当成学生所在状态的分布标签。这里固定专家前缀只作示范诊断，在线前缀另报。

**Jonas Hübotter 等，Reinforcement Learning via Self-Distillation，[2601.20802v2](https://arxiv.org/html/2601.20802v2)，主目标与梯度推导。** 反馈条件自教师 stop-gradient，主式 KL(学生‖教师)，采样近似中出现教师相对学生的 log 比。前轮 [fit.py](../native/fit.py) 实际计算 KL(教师‖学生)，应称成功侧前向 KL 蒸馏变体，不宜标成严格原式 SDPO；教师构造也不是完整反馈重提示。

**Gengsheng Li 等，Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing，[2604.02288v1](https://arxiv.org/html/2604.02288v1)，路由规则及表 6、7。** 原版正确走 GRPO，错误且有教师走 SDPO，缺少教师回退 GRPO，并有熵权重。先前研究者方案反向，成功走 SDPO、失败走 GRPO；完整组算优势后才能筛失败。路由决定哪个样本用什么损失，双教师决定同一前缀的监督信息，两个问题分别检验。

## 3. 若物理准入通过才运行的学生对照

单教师与双教师先固定学生采样数据、批次和停止梯度教师。候选受限对比目标为 q_c ∝ q+ · exp(0.25 clip(log q+ − log q−, −2, 2))；单教师令系数为 0。均用每动作七维平均 KL(sg(q_c)‖π) 加 0.1 KL(sg(π旧)‖π)，实测旧策略 KL 超过 0.01 nat/token 则回退该步并减半步长。它是候选设计，不是 RLCSD 实现，也没有在本轮据此宣称训练收益。直接最小化 KL(q+‖π)−λKL(q−‖π) 可能靠压低负侧有质量的动作概率令损失趋向负无穷。

独立保留原反向路由的成功侧 KL(π‖sg(q+))、失败侧全组优势 GRPO。统一报告基座、GRPO、普通 OPSD、反向路由、双教师、成功 SFT、单条新增示范 EM 的有效环境步数（含教师额外分支）、训练 token、算力、参数位移和旧策略 KL；先在验证集按策略位移匹配再做盲测。输出头增量只改变已有隐藏特征到 logits 的线性映射，不能验证视觉或语言特征重组能力；若教师已可靠而学生拟合受限，再做低秩适配对照。未通过准入时，这些比较不启动。
