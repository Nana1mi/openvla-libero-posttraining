# S 与 T 的近邻审查

2026-12-14，按[检索清单](transport_search.json)查看原文相关段落或摘要。以下仅界定重合范围，预印本不视为复现或正式录用。

[RoCoDA](https://arxiv.org/html/2411.16959) §3 已按因果不变性重采不影响动作的状态成分。[WorldAug](https://arxiv.org/html/2611.40282) 包含物理场景随机化、抓放轨迹记录和重放。[What Matters, When?](https://arxiv.org/html/2609.05376) 检查阶段或条件变化下视觉落点是否合适。[SynthDemo-RL](https://arxiv.org/html/2609.21650) 使用合成示范引导稀疏奖励适配。[Auditing Instruction–Trajectory Mismatches](https://arxiv.org/html/2608.07895) 核查示范与指令的错配和重标。S 只考察一个更窄的问题，即改变策略发现动作的概率后，用物理重放筛出仍可行的动作，是否值得把示范重渲染到原条件。换背景、重放和再模仿本身没有足够原创性。真实适配未通过，取消本轮扩大。

[CMA](https://arxiv.org/html/2609.27247) 对齐当前输入后交叉历史和决策。[GiT](https://arxiv.org/html/2610.04255) 研究如何依据过去事件做出操作决定。[ESM-VLA](https://arxiv.org/html/2612.08651) 将事件和物体历史位置连接到当前操作。[HeLM](https://arxiv.org/html/2611.02660) 研究显式语言记忆。[WorldLines](https://arxiv.org/html/2606.18847) 涉及持续变化的环境和用户交互。T 固定物理历史，仅改变追问时间窗，不能声称复现了 CMA 的历史交叉。若时间戳和接触表解决了问题，继续训练记忆模块缺乏依据。U 的四篇近邻和可证伪问题见[方案](value_protocol.md)。
