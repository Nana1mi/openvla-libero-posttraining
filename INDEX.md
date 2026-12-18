# 实验索引

[回到总览](README.md) · [82 项实验记录](horizon/EXPERIMENT_REGISTRY.json) · [EMR2 权重](ARTIFACTS_20261217.csv) · [两轮在线权重](ARTIFACTS_20261216.csv) · [早期权重](ARTIFACTS.csv)

## 报告、协议与文献核查

- [Phase 0　困难任务筛选：标准贪心评测、温度扫描与 G=8 全失败组统计](horizon/p0_protocol.md)
- [Phase 0 结果　LIBERO-10 标准贪心、温度扫描与 G=8 全失败组](horizon/p0_results.md)
- [路线 B　LIBERO-90 粗筛（2026-12-18）](horizon/p1_l90_results.md)
- [Phase 1 协议　单示范初始化 + 多轮在线 GRPO（路线 B，任务 55）](horizon/p1_protocol.md)
- [Phase 1 初始化评测（2026-12-18）](horizon/p1_init_eval.md)
- [单示范初始化与在线 GRPO · 18:59 中期结果](horizon/p1_results.md)

- [阶段起点与子任务技能的重叠审计](horizon/access_literature.md)
- [Q　同一请求下，第二个动作技能何时可用？](horizon/access_protocol.md)
- [同一请求在不同物理起点的可执行性](horizon/access_results.md)
- [末四层注意力能否在当前模型上做可核验的小更新？](horizon/attention_check.md)
- [已完成物品如何约束二选一任务](horizon/binding_neighbors.md)
- [完成哪一对？已完成动作对后续语言选择的约束](horizon/binding_protocol.md)
- [关系重配开发筛查验收](horizon/binding_results.md)
- [命名非目标物的约束与证据](horizon/bystander_neighbors.md)
- [被要求保护的物品，禁触与限制位移需要不同证据吗？](horizon/bystander_protocol.md)
- [检查四帧能否判断旁物是否受到影响？](horizon/bystander_results.md)
- [V　用户中途改变要求时，取消剩余动作与恢复先前状态](horizon/cancel_protocol.md)
- [V　暂停可以防止关到底，通常不能让容器重新敞开](horizon/cancel_results.md)
- [子指令分歧能定位终局奖励应重点更新的时刻吗？](horizon/clause_protocol.md)
- [反事实监督与相邻动作的作用](horizon/credit_neighbors.md)
- [相邻控制共同造成的失败，单步反事实能否看出](horizon/credit_protocol.md)
- [相邻夹爪动作的干预验收](horizon/credit_results.md)
- [OpenVLA 的失败轨迹在什么时候表现出高熵？](horizon/DEC13_FINDINGS.md)
- [Delay 盲态权重核查](horizon/delay_geometry.md)
- [缺失的成功样本与训练价值](horizon/delay_neighbors.md)
- [早期进展筛选会漏掉更有训练价值的成功吗？](horizon/delay_protocol.md)
- [早进展与晚进展成功轨迹的留出比较](horizon/delay_results.md)
- [早期进展筛选与成功样本价值](horizon/delay_training.md)
- [单示范后训练补充试验　每个起点只有两次机会](horizon/duo_protocol.md)
- [单示范后训练最终报告　每个训练起点两次机会](horizon/duo_results.md)
- [两次机会的冷启动检验　EM 没有净增加成功同伴](horizon/duo_support.md)
- [EMR2 下一步实验：单示范 EM+SRPO 的诊断与再检验（2026-12-17）](horizon/emr2/diagnostics.md)
- [EMR2 开发与确认协议（2026-12-17）](horizon/emr2/protocol.md)
- [EMR2 · 增加单示范 EM + SRPO 的更新步数后，收益能否在新布局上保持？](horizon/emr2/results.md)
- [起点、语言与任务完成证据](horizon/entry_literature.md)
- [R　把已完成的白杯和机械臂的位置分开](horizon/entry_protocol.md)
- [R　白杯起点影响新动作的采样](horizon/entry_results.md)
- [任务交接与指令切换的最近邻](horizon/handoff_neighbors.md)
- [Handoff　“放好并松手离开”与“放到指定位置”给出相同的成功反馈吗？](horizon/handoff_protocol.md)
- [Handoff　交出控制后的目标保持](horizon/handoff_results.md)
- [416 回合拆分实验的补充分析](horizon/isolate_diagnostics.md)
- [拆分成功蒸馏和失败强化的作用](horizon/isolate_protocol.md)
- [成功蒸馏与失败强化的贡献拆分](horizon/isolate_results.md)
- [近邻阅读记录](horizon/LITERATURE.md)
- [已归档问题](horizon/NEGATIVE_RESULTS.md)
- [原创性对照](horizon/NOVELTY_MATRIX.md)
- [单示范后训练第一阶段验收](horizon/oneshot_init.md)
- [单示范后训练　OpenVLA-7B → EM → 原版 SRPO](horizon/oneshot_protocol.md)
- [单示范后训练终验　EM 接原版 SRPO 与冻结基座持平](horizon/oneshot_results.md)
- [单示范后训练　在线更新之前的配对结果](horizon/oneshot_round0.md)
- [单示范后训练第一轮　EM 没有增加成功同伴的覆盖率](horizon/oneshot_round1.md)
- [共享随机数和成功保留的解释边界](horizon/online2_pairing.md)
- [原版 SRPO 第二轮在线确认方案](horizon/online2_protocol.md)
- [原版 SRPO 第二轮闭环终点](horizon/online2_results.md)
- [第二轮训练验收与路由机制](horizon/online2_training.md)
- [如何区分多解的选择价值和抽样运气](horizon/option_estimand.md)
- [授权选择、指令改写和技能可行性](horizon/option_neighbors.md)
- [选项实验的最近邻判别标准](horizon/option_overlap.md)
- [当用户允许二选一，执行一次有多大选择余地](horizon/option_protocol.md)
- [委托选择的独立复试](horizon/option_results.md)
- [原版基线的教师纠正核查](horizon/original_correction.md)
- [原版 SRPO 在相同动作前缀上的采样差异](horizon/original_coupling.md)
- [六臂留出闭环的首次动作分歧](horizon/original_divergence.md)
- [同伴提示和失败干预的最近邻证据](horizon/original_neighbors.md)
- [首次在线采样和教师可辨识性](horizon/original_pool_results.md)
- [夹爪词元精度核查](horizon/original_precision.md)
- [原版 SRPO 首轮，OpenVLA‑7B / LIBERO‑Long](horizon/original_protocol.md)
- [原版 SRPO 核对与迁移边界](horizon/original_reading.md)
- [原版 SRPO 首轮闭环结果](horizon/original_results.md)
- [原版 SRPO 迁移首轮训练记录](horizon/original_training.md)
- [统计对象草稿，非论文结论](horizon/paper/estimands.md)
- [失败轨迹中持续完成的子目标](horizon/persist_protocol.md)
- [放置谓词中断的物理回放](horizon/physical_notes.md)
- [哪些动作经历能为另一条指令提供监督？](horizon/priority_review.md)
- [第二轮结束后的有限归因检验](horizon/probe2.md)
- [原版 SRPO 最后一次教师纠正检验](horizon/probe2_results.md)
- [第二批提示交换闭环复核](horizon/prompt_protocol.md)
- [未知指令下的联立终点如何解释](horizon/ready_estimand.md)
- [准备动作与等待的研究边界](horizon/ready_neighbors.md)
- [Ready　答案尚未到达，能否先完成两种后续请求都受益的准备动作](horizon/ready_protocol.md)
- [延迟明确目标的模拟评测](horizon/ready_results.md)
- [禁令何时解除，目标是否必须持续成立？](horizon/release_notes.md)
- [复测与已有数据研究的边界](horizon/renew_neighbors.md)
- [白杯与布丁的独立复测](horizon/renew_protocol.md)
- [白杯与布丁的独立复测](horizon/renew_results.md)
- [独立训练池的监督差别](horizon/renew_training_audit.md)
- [W　同一物理状态下的新指令与回退近邻](horizon/reopen_literature.md)
- [W　中途改变主意时，短指令能否让策略重新打开容器](horizon/reopen_protocol.md)
- [W　从半关闭状态重新打开](horizon/reopen_results.md)
- [结果与证据等级](horizon/RESULTS_SUMMARY.md)
- [子指令分歧加权的独立训练复测](horizon/retest_protocol.md)
- [重试是否扩大成功反馈的覆盖面](horizon/retry_coverage.md)
- [有限反馈下把下一回合给谁](horizon/retry_neighbors.md)
- [固定回合预算下重试失败起点还是采新布局](horizon/retry_protocol.md)
- [固定反馈预算下的重试试验](horizon/retry_results.md)
- [T 事后指定时段的接触条件](horizon/revision_protocol.md)
- [T　简单接触记录已足以回答固定窗口问题](horizon/revision_results.md)
- [先放对和先动手的区别](horizon/scope_protocol.md)
- [单项提示能碰对目标，却未必能完成操作](horizon/scope_results.md)
- [P 的独立核验和恢复](horizon/scope_review.md)
- [成败优势拆分实验](horizon/sign_plan.md)
- [仅惩罚失败动作能提高终局成功率吗？](horizon/sign_protocol.md)
- [成败优势拆分实验](horizon/sign_split/plan.md)
- [Switch64　帮助机器人开始操作 B 的动作，会妨碍它接受改为 A 的新请求吗？](horizon/switch64_protocol.md)
- [Switch64　同一开局对原请求和新请求的影响](horizon/switch64_results.md)
- [放置顺序能否作为动作顺序的训练标签？](horizon/temporal_results.md)
- [S 与 T 的近邻审查](horizon/transport_literature.md)
- [S　把成功动作带回原场景](horizon/transport_protocol.md)
- [S　可重放的动作未转化为策略收益](horizon/transport_results.md)
- [U　同一组控制序列能否支持不同指令下的选择](horizon/value_protocol.md)
- [U　位置预测改善，放置偏好缺少可辨别的候选](horizon/value_results.md)
- [禁触约束的证据足够吗？](horizon/witness_notes.md)
- [方法、复现与证据索引](methods.md)
- [复现入口](native/README.md)
- [OpenVLA 原生动作熵和反向路由实验](native/report.md)
- [相关工作与原创性边界](pcsd/literature.md)
- [OpenVLA 物理校准实验  /  2026-12-13](pcsd/README.md)
- [语言对比能否提供环境优势之外的监督？](pcsd/report.md)
- [失败时动作更分散，能提前判断吗？](report.md)
- [夹爪熵能否提前预警？](teacher/entropy.md)
- [冻结教师预设与准入标准](teacher/protocol.md)
- [六篇原文与本实验的关系](teacher/reading.md)
- [复核入口](teacher/README.md)
- [正确的子目标能否产生更好的动作？](teacher/report.md)

## 数据表目录

同目录下可能同时保存阶段快照、合成测试与终表。各目录计数表示 CSV 文件数。

| 路径 | 表数 |
|---|---:|
| [.](./) | 21 |
| [horizon](horizon/) | 37 |
| [horizon/access_eval](horizon/access_eval/) | 14 |
| [horizon/attention_check](horizon/attention_check/) | 2 |
| [horizon/balance](horizon/balance/) | 18 |
| [horizon/basket_order](horizon/basket_order/) | 3 |
| [horizon/binding](horizon/binding/) | 8 |
| [horizon/block31](horizon/block31/) | 5 |
| [horizon/block31/expand](horizon/block31/expand/) | 3 |
| [horizon/block31/internal](horizon/block31/internal/) | 4 |
| [horizon/block31/rows](horizon/block31/rows/) | 4 |
| [horizon/block_eval](horizon/block_eval/) | 9 |
| [horizon/branch](horizon/branch/) | 31 |
| [horizon/breadth](horizon/breadth/) | 4 |
| [horizon/breadth_eval](horizon/breadth_eval/) | 9 |
| [horizon/breadth_eval/batches](horizon/breadth_eval/batches/) | 24 |
| [horizon/breadth_heads/new](horizon/breadth_heads/new/) | 6 |
| [horizon/breadth_heads/new/d2_0](horizon/breadth_heads/new/d2_0/) | 1 |
| [horizon/breadth_heads/new/d2_1](horizon/breadth_heads/new/d2_1/) | 1 |
| [horizon/breadth_heads/new/d4_0](horizon/breadth_heads/new/d4_0/) | 1 |
| [horizon/breadth_heads/new/d4_1](horizon/breadth_heads/new/d4_1/) | 1 |
| [horizon/breadth_heads/new/ds_0](horizon/breadth_heads/new/ds_0/) | 1 |
| [horizon/breadth_heads/new/ds_1](horizon/breadth_heads/new/ds_1/) | 1 |
| [horizon/breadth_heads/new/w2_0](horizon/breadth_heads/new/w2_0/) | 1 |
| [horizon/breadth_heads/new/w2_1](horizon/breadth_heads/new/w2_1/) | 1 |
| [horizon/breadth_heads/new/ws_0](horizon/breadth_heads/new/ws_0/) | 1 |
| [horizon/breadth_heads/new/ws_1](horizon/breadth_heads/new/ws_1/) | 1 |
| [horizon/breadth_heads/rehearsal](horizon/breadth_heads/rehearsal/) | 6 |
| [horizon/breadth_heads/rehearsal/d2_0](horizon/breadth_heads/rehearsal/d2_0/) | 1 |
| [horizon/breadth_heads/rehearsal/d2_1](horizon/breadth_heads/rehearsal/d2_1/) | 1 |
| [horizon/breadth_heads/rehearsal/d4_0](horizon/breadth_heads/rehearsal/d4_0/) | 1 |
| [horizon/breadth_heads/rehearsal/d4_1](horizon/breadth_heads/rehearsal/d4_1/) | 1 |
| [horizon/breadth_heads/rehearsal/ds_0](horizon/breadth_heads/rehearsal/ds_0/) | 1 |
| [horizon/breadth_heads/rehearsal/ds_1](horizon/breadth_heads/rehearsal/ds_1/) | 1 |
| [horizon/breadth_heads/rehearsal/w2_0](horizon/breadth_heads/rehearsal/w2_0/) | 1 |
| [horizon/breadth_heads/rehearsal/w2_1](horizon/breadth_heads/rehearsal/w2_1/) | 1 |
| [horizon/breadth_heads/rehearsal/ws_0](horizon/breadth_heads/rehearsal/ws_0/) | 1 |
| [horizon/breadth_heads/rehearsal/ws_1](horizon/breadth_heads/rehearsal/ws_1/) | 1 |
| [horizon/bystander](horizon/bystander/) | 6 |
| [horizon/cancel](horizon/cancel/) | 5 |
| [horizon/cancel/failure1](horizon/cancel/failure1/) | 1 |
| [horizon/check](horizon/check/) | 12 |
| [horizon/clause_eval](horizon/clause_eval/) | 13 |
| [horizon/clause_fit](horizon/clause_fit/) | 5 |
| [horizon/clause_fit/entropy_0](horizon/clause_fit/entropy_0/) | 1 |
| [horizon/clause_fit/entropy_1](horizon/clause_fit/entropy_1/) | 1 |
| [horizon/clause_fit/js_0](horizon/clause_fit/js_0/) | 1 |
| [horizon/clause_fit/js_1](horizon/clause_fit/js_1/) | 1 |
| [horizon/clause_fit/shift_0](horizon/clause_fit/shift_0/) | 1 |
| [horizon/clause_fit/shift_1](horizon/clause_fit/shift_1/) | 1 |
| [horizon/clause_precheck01](horizon/clause_precheck01/) | 3 |
| [horizon/complement](horizon/complement/) | 13 |
| [horizon/credit](horizon/credit/) | 5 |
| [horizon/curve](horizon/curve/) | 27 |
| [horizon/delay](horizon/delay/) | 9 |
| [horizon/delay/eval](horizon/delay/eval/) | 13 |
| [horizon/draw_check](horizon/draw_check/) | 44 |
| [horizon/duo](horizon/duo/) | 34 |
| [horizon/duo/A](horizon/duo/A/) | 2 |
| [horizon/duo/B](horizon/duo/B/) | 3 |
| [horizon/duo/C1](horizon/duo/C1/) | 4 |
| [horizon/duo/C2](horizon/duo/C2/) | 4 |
| [horizon/duo/D1](horizon/duo/D1/) | 5 |
| [horizon/duo/D2](horizon/duo/D2/) | 5 |
| [horizon/duo/E1](horizon/duo/E1/) | 4 |
| [horizon/duo/E2](horizon/duo/E2/) | 4 |
| [horizon/duo/F1](horizon/duo/F1/) | 5 |
| [horizon/duo/F2](horizon/duo/F2/) | 5 |
| [horizon/duo/G1](horizon/duo/G1/) | 5 |
| [horizon/duo/G2](horizon/duo/G2/) | 5 |
| [horizon/duo/S](horizon/duo/S/) | 3 |
| [horizon/duo/eval_A](horizon/duo/eval_A/) | 2 |
| [horizon/duo/eval_A/block00](horizon/duo/eval_A/block00/) | 1 |
| [horizon/duo/eval_A/block12](horizon/duo/eval_A/block12/) | 1 |
| [horizon/duo/eval_B](horizon/duo/eval_B/) | 2 |
| [horizon/duo/eval_B/block00](horizon/duo/eval_B/block00/) | 1 |
| [horizon/duo/eval_B/block12](horizon/duo/eval_B/block12/) | 1 |
| [horizon/duo/eval_C1](horizon/duo/eval_C1/) | 2 |
| [horizon/duo/eval_C1/block00](horizon/duo/eval_C1/block00/) | 1 |
| [horizon/duo/eval_C1/block12](horizon/duo/eval_C1/block12/) | 1 |
| [horizon/duo/eval_C2](horizon/duo/eval_C2/) | 2 |
| [horizon/duo/eval_C2/block00](horizon/duo/eval_C2/block00/) | 1 |
| [horizon/duo/eval_C2/block12](horizon/duo/eval_C2/block12/) | 1 |
| [horizon/duo/eval_D1](horizon/duo/eval_D1/) | 2 |
| [horizon/duo/eval_D1/block00](horizon/duo/eval_D1/block00/) | 1 |
| [horizon/duo/eval_D1/block12](horizon/duo/eval_D1/block12/) | 1 |
| [horizon/duo/eval_D2](horizon/duo/eval_D2/) | 2 |
| [horizon/duo/eval_D2/block00](horizon/duo/eval_D2/block00/) | 1 |
| [horizon/duo/eval_D2/block12](horizon/duo/eval_D2/block12/) | 1 |
| [horizon/duo/eval_E1](horizon/duo/eval_E1/) | 2 |
| [horizon/duo/eval_E1/block00](horizon/duo/eval_E1/block00/) | 1 |
| [horizon/duo/eval_E1/block12](horizon/duo/eval_E1/block12/) | 1 |
| [horizon/duo/eval_E2](horizon/duo/eval_E2/) | 2 |
| [horizon/duo/eval_E2/block00](horizon/duo/eval_E2/block00/) | 1 |
| [horizon/duo/eval_E2/block12](horizon/duo/eval_E2/block12/) | 1 |
| [horizon/duo/eval_F1](horizon/duo/eval_F1/) | 2 |
| [horizon/duo/eval_F1/block00](horizon/duo/eval_F1/block00/) | 1 |
| [horizon/duo/eval_F1/block12](horizon/duo/eval_F1/block12/) | 1 |
| [horizon/duo/eval_F2](horizon/duo/eval_F2/) | 2 |
| [horizon/duo/eval_F2/block00](horizon/duo/eval_F2/block00/) | 1 |
| [horizon/duo/eval_F2/block12](horizon/duo/eval_F2/block12/) | 1 |
| [horizon/duo/eval_G1](horizon/duo/eval_G1/) | 2 |
| [horizon/duo/eval_G1/block00](horizon/duo/eval_G1/block00/) | 1 |
| [horizon/duo/eval_G1/block12](horizon/duo/eval_G1/block12/) | 1 |
| [horizon/duo/eval_G2](horizon/duo/eval_G2/) | 2 |
| [horizon/duo/eval_G2/block00](horizon/duo/eval_G2/block00/) | 1 |
| [horizon/duo/eval_G2/block12](horizon/duo/eval_G2/block12/) | 1 |
| [horizon/duo/eval_S](horizon/duo/eval_S/) | 2 |
| [horizon/duo/eval_S/block00](horizon/duo/eval_S/block00/) | 1 |
| [horizon/duo/eval_S/block12](horizon/duo/eval_S/block12/) | 1 |
| [horizon/duo/p1A](horizon/duo/p1A/) | 2 |
| [horizon/duo/p1A/block00](horizon/duo/p1A/block00/) | 1 |
| [horizon/duo/p1A/block08](horizon/duo/p1A/block08/) | 1 |
| [horizon/duo/p1A/block16](horizon/duo/p1A/block16/) | 1 |
| [horizon/duo/p1A/block24](horizon/duo/p1A/block24/) | 1 |
| [horizon/duo/p1B](horizon/duo/p1B/) | 2 |
| [horizon/duo/p1B/block00](horizon/duo/p1B/block00/) | 1 |
| [horizon/duo/p1B/block08](horizon/duo/p1B/block08/) | 1 |
| [horizon/duo/p1B/block16](horizon/duo/p1B/block16/) | 1 |
| [horizon/duo/p1B/block24](horizon/duo/p1B/block24/) | 1 |
| [horizon/duo/p1S](horizon/duo/p1S/) | 2 |
| [horizon/duo/p1S/block00](horizon/duo/p1S/block00/) | 1 |
| [horizon/duo/p1S/block08](horizon/duo/p1S/block08/) | 1 |
| [horizon/duo/p1S/block16](horizon/duo/p1S/block16/) | 1 |
| [horizon/duo/p1S/block24](horizon/duo/p1S/block24/) | 1 |
| [horizon/duo/p2C](horizon/duo/p2C/) | 2 |
| [horizon/duo/p2C/block00](horizon/duo/p2C/block00/) | 1 |
| [horizon/duo/p2C/block08](horizon/duo/p2C/block08/) | 1 |
| [horizon/duo/p2C/block16](horizon/duo/p2C/block16/) | 1 |
| [horizon/duo/p2C/block24](horizon/duo/p2C/block24/) | 1 |
| [horizon/duo/p2D](horizon/duo/p2D/) | 2 |
| [horizon/duo/p2D/block00](horizon/duo/p2D/block00/) | 1 |
| [horizon/duo/p2D/block08](horizon/duo/p2D/block08/) | 1 |
| [horizon/duo/p2D/block16](horizon/duo/p2D/block16/) | 1 |
| [horizon/duo/p2D/block24](horizon/duo/p2D/block24/) | 1 |
| [horizon/duo/p2E](horizon/duo/p2E/) | 2 |
| [horizon/duo/p2E/block00](horizon/duo/p2E/block00/) | 1 |
| [horizon/duo/p2E/block08](horizon/duo/p2E/block08/) | 1 |
| [horizon/duo/p2E/block16](horizon/duo/p2E/block16/) | 1 |
| [horizon/duo/p2E/block24](horizon/duo/p2E/block24/) | 1 |
| [horizon/duo/p2F](horizon/duo/p2F/) | 2 |
| [horizon/duo/p2F/block00](horizon/duo/p2F/block00/) | 1 |
| [horizon/duo/p2F/block08](horizon/duo/p2F/block08/) | 1 |
| [horizon/duo/p2F/block16](horizon/duo/p2F/block16/) | 1 |
| [horizon/duo/p2F/block24](horizon/duo/p2F/block24/) | 1 |
| [horizon/duo/p2G](horizon/duo/p2G/) | 2 |
| [horizon/duo/p2G/block00](horizon/duo/p2G/block00/) | 1 |
| [horizon/duo/p2G/block08](horizon/duo/p2G/block08/) | 1 |
| [horizon/duo/p2G/block16](horizon/duo/p2G/block16/) | 1 |
| [horizon/duo/p2G/block24](horizon/duo/p2G/block24/) | 1 |
| [horizon/duration](horizon/duration/) | 7 |
| [horizon/duration/allocation_0](horizon/duration/allocation_0/) | 1 |
| [horizon/duration/allocation_1](horizon/duration/allocation_1/) | 1 |
| [horizon/duration/episode_0](horizon/duration/episode_0/) | 1 |
| [horizon/duration/episode_1](horizon/duration/episode_1/) | 1 |
| [horizon/duration/fixed](horizon/duration/fixed/) | 4 |
| [horizon/duration/horizon_0](horizon/duration/horizon_0/) | 1 |
| [horizon/duration/horizon_1](horizon/duration/horizon_1/) | 1 |
| [horizon/duration/mass_0](horizon/duration/mass_0/) | 1 |
| [horizon/duration/mass_1](horizon/duration/mass_1/) | 1 |
| [horizon/duration/scale](horizon/duration/scale/) | 7 |
| [horizon/duration/scale/restore_0](horizon/duration/scale/restore_0/) | 1 |
| [horizon/duration/scale/restore_1](horizon/duration/scale/restore_1/) | 1 |
| [horizon/duration/scale/shrink_0](horizon/duration/scale/shrink_0/) | 1 |
| [horizon/duration/scale/shrink_1](horizon/duration/scale/shrink_1/) | 1 |
| [horizon/eight](horizon/eight/) | 29 |
| [horizon/emr2](horizon/emr2/) | 4 |
| [horizon/emr2/episodes](horizon/emr2/episodes/) | 22 |
| [horizon/emr2/traces/em_exp10](horizon/emr2/traces/em_exp10/) | 1 |
| [horizon/emr2/traces/em_exp30](horizon/emr2/traces/em_exp30/) | 1 |
| [horizon/emr2/traces/em_self100](horizon/emr2/traces/em_self100/) | 1 |
| [horizon/emr2/traces/em_self30](horizon/emr2/traces/em_self30/) | 1 |
| [horizon/emr2/traces/grpoA300](horizon/emr2/traces/grpoA300/) | 1 |
| [horizon/emr2/traces/grpoB300](horizon/emr2/traces/grpoB300/) | 1 |
| [horizon/emr2/traces/peerB](horizon/emr2/traces/peerB/) | 1 |
| [horizon/emr2/traces/sft30](horizon/emr2/traces/sft30/) | 1 |
| [horizon/emr2/traces/srpoA](horizon/emr2/traces/srpoA/) | 1 |
| [horizon/emr2/traces/srpoB](horizon/emr2/traces/srpoB/) | 1 |
| [horizon/emr2/traces/srpoBs](horizon/emr2/traces/srpoBs/) | 1 |
| [horizon/entropy_pools](horizon/entropy_pools/) | 6 |
| [horizon/entry_eval](horizon/entry_eval/) | 11 |
| [horizon/event_sampling/16](horizon/event_sampling/16/) | 3 |
| [horizon/event_sampling/32](horizon/event_sampling/32/) | 3 |
| [horizon/event_sampling/48](horizon/event_sampling/48/) | 5 |
| [horizon/event_sampling/64](horizon/event_sampling/64/) | 5 |
| [horizon/expand](horizon/expand/) | 4 |
| [horizon/fixed_panel/105](horizon/fixed_panel/105/) | 4 |
| [horizon/fixed_panel/126](horizon/fixed_panel/126/) | 4 |
| [horizon/fixed_panel/63](horizon/fixed_panel/63/) | 4 |
| [horizon/fixed_panel/84](horizon/fixed_panel/84/) | 4 |
| [horizon/grip_partition](horizon/grip_partition/) | 3 |
| [horizon/grip_partition/control](horizon/grip_partition/control/) | 4 |
| [horizon/grip_partition/cross](horizon/grip_partition/cross/) | 4 |
| [horizon/grip_partition/factor](horizon/grip_partition/factor/) | 7 |
| [horizon/grip_partition/factor/effects](horizon/grip_partition/factor/effects/) | 4 |
| [horizon/grip_partition/sign](horizon/grip_partition/sign/) | 3 |
| [horizon/handoff](horizon/handoff/) | 4 |
| [horizon/held_direction/fixed](horizon/held_direction/fixed/) | 5 |
| [horizon/held_direction/new](horizon/held_direction/new/) | 6 |
| [horizon/held_direction/rehearsal](horizon/held_direction/rehearsal/) | 6 |
| [horizon/isolate_eval](horizon/isolate_eval/) | 19 |
| [horizon/isolate_fit](horizon/isolate_fit/) | 2 |
| [horizon/isolate_fit/neg_0](horizon/isolate_fit/neg_0/) | 1 |
| [horizon/isolate_fit/neg_1](horizon/isolate_fit/neg_1/) | 1 |
| [horizon/isolate_fit/other_0](horizon/isolate_fit/other_0/) | 1 |
| [horizon/isolate_fit/other_1](horizon/isolate_fit/other_1/) | 1 |
| [horizon/isolate_fit/teach_0](horizon/isolate_fit/teach_0/) | 1 |
| [horizon/isolate_fit/teach_1](horizon/isolate_fit/teach_1/) | 1 |
| [horizon/kitchen_events/16](horizon/kitchen_events/16/) | 2 |
| [horizon/kitchen_events/32](horizon/kitchen_events/32/) | 2 |
| [horizon/layout_cv](horizon/layout_cv/) | 33 |
| [horizon/marginal](horizon/marginal/) | 8 |
| [horizon/mass_suffix](horizon/mass_suffix/) | 5 |
| [horizon/noise_design](horizon/noise_design/) | 2 |
| [horizon/oneshot](horizon/oneshot/) | 32 |
| [horizon/oneshot/A](horizon/oneshot/A/) | 2 |
| [horizon/oneshot/B](horizon/oneshot/B/) | 3 |
| [horizon/oneshot/C1](horizon/oneshot/C1/) | 4 |
| [horizon/oneshot/C2](horizon/oneshot/C2/) | 4 |
| [horizon/oneshot/D1](horizon/oneshot/D1/) | 5 |
| [horizon/oneshot/D2](horizon/oneshot/D2/) | 5 |
| [horizon/oneshot/E1](horizon/oneshot/E1/) | 4 |
| [horizon/oneshot/E2](horizon/oneshot/E2/) | 4 |
| [horizon/oneshot/F1](horizon/oneshot/F1/) | 5 |
| [horizon/oneshot/F2](horizon/oneshot/F2/) | 5 |
| [horizon/oneshot/G1](horizon/oneshot/G1/) | 5 |
| [horizon/oneshot/G2](horizon/oneshot/G2/) | 5 |
| [horizon/oneshot/S](horizon/oneshot/S/) | 3 |
| [horizon/oneshot/eval_A](horizon/oneshot/eval_A/) | 2 |
| [horizon/oneshot/eval_A/block00](horizon/oneshot/eval_A/block00/) | 1 |
| [horizon/oneshot/eval_A/block12](horizon/oneshot/eval_A/block12/) | 1 |
| [horizon/oneshot/eval_B](horizon/oneshot/eval_B/) | 2 |
| [horizon/oneshot/eval_B/block00](horizon/oneshot/eval_B/block00/) | 1 |
| [horizon/oneshot/eval_B/block12](horizon/oneshot/eval_B/block12/) | 1 |
| [horizon/oneshot/eval_C1](horizon/oneshot/eval_C1/) | 2 |
| [horizon/oneshot/eval_C1/block00](horizon/oneshot/eval_C1/block00/) | 1 |
| [horizon/oneshot/eval_C1/block12](horizon/oneshot/eval_C1/block12/) | 1 |
| [horizon/oneshot/eval_C2](horizon/oneshot/eval_C2/) | 2 |
| [horizon/oneshot/eval_C2/block00](horizon/oneshot/eval_C2/block00/) | 1 |
| [horizon/oneshot/eval_C2/block12](horizon/oneshot/eval_C2/block12/) | 1 |
| [horizon/oneshot/eval_D1](horizon/oneshot/eval_D1/) | 2 |
| [horizon/oneshot/eval_D1/block00](horizon/oneshot/eval_D1/block00/) | 1 |
| [horizon/oneshot/eval_D1/block12](horizon/oneshot/eval_D1/block12/) | 1 |
| [horizon/oneshot/eval_D2](horizon/oneshot/eval_D2/) | 2 |
| [horizon/oneshot/eval_D2/block00](horizon/oneshot/eval_D2/block00/) | 1 |
| [horizon/oneshot/eval_D2/block12](horizon/oneshot/eval_D2/block12/) | 1 |
| [horizon/oneshot/eval_E1](horizon/oneshot/eval_E1/) | 2 |
| [horizon/oneshot/eval_E1/block00](horizon/oneshot/eval_E1/block00/) | 1 |
| [horizon/oneshot/eval_E1/block12](horizon/oneshot/eval_E1/block12/) | 1 |
| [horizon/oneshot/eval_E2](horizon/oneshot/eval_E2/) | 2 |
| [horizon/oneshot/eval_E2/block00](horizon/oneshot/eval_E2/block00/) | 1 |
| [horizon/oneshot/eval_E2/block12](horizon/oneshot/eval_E2/block12/) | 1 |
| [horizon/oneshot/eval_F1](horizon/oneshot/eval_F1/) | 2 |
| [horizon/oneshot/eval_F1/block00](horizon/oneshot/eval_F1/block00/) | 1 |
| [horizon/oneshot/eval_F1/block12](horizon/oneshot/eval_F1/block12/) | 1 |
| [horizon/oneshot/eval_F2](horizon/oneshot/eval_F2/) | 2 |
| [horizon/oneshot/eval_F2/block00](horizon/oneshot/eval_F2/block00/) | 1 |
| [horizon/oneshot/eval_F2/block12](horizon/oneshot/eval_F2/block12/) | 1 |
| [horizon/oneshot/eval_G1](horizon/oneshot/eval_G1/) | 2 |
| [horizon/oneshot/eval_G1/block00](horizon/oneshot/eval_G1/block00/) | 1 |
| [horizon/oneshot/eval_G1/block12](horizon/oneshot/eval_G1/block12/) | 1 |
| [horizon/oneshot/eval_G2](horizon/oneshot/eval_G2/) | 2 |
| [horizon/oneshot/eval_G2/block00](horizon/oneshot/eval_G2/block00/) | 1 |
| [horizon/oneshot/eval_G2/block12](horizon/oneshot/eval_G2/block12/) | 1 |
| [horizon/oneshot/eval_S](horizon/oneshot/eval_S/) | 2 |
| [horizon/oneshot/eval_S/block00](horizon/oneshot/eval_S/block00/) | 1 |
| [horizon/oneshot/eval_S/block12](horizon/oneshot/eval_S/block12/) | 1 |
| [horizon/oneshot/p1A](horizon/oneshot/p1A/) | 2 |
| [horizon/oneshot/p1A/block00](horizon/oneshot/p1A/block00/) | 1 |
| [horizon/oneshot/p1A/block08](horizon/oneshot/p1A/block08/) | 1 |
| [horizon/oneshot/p1A/block16](horizon/oneshot/p1A/block16/) | 1 |
| [horizon/oneshot/p1A/block24](horizon/oneshot/p1A/block24/) | 1 |
| [horizon/oneshot/p1B](horizon/oneshot/p1B/) | 2 |
| [horizon/oneshot/p1B/block00](horizon/oneshot/p1B/block00/) | 1 |
| [horizon/oneshot/p1B/block08](horizon/oneshot/p1B/block08/) | 1 |
| [horizon/oneshot/p1B/block16](horizon/oneshot/p1B/block16/) | 1 |
| [horizon/oneshot/p1B/block24](horizon/oneshot/p1B/block24/) | 1 |
| [horizon/oneshot/p1S](horizon/oneshot/p1S/) | 2 |
| [horizon/oneshot/p1S/block00](horizon/oneshot/p1S/block00/) | 1 |
| [horizon/oneshot/p1S/block08](horizon/oneshot/p1S/block08/) | 1 |
| [horizon/oneshot/p1S/block16](horizon/oneshot/p1S/block16/) | 1 |
| [horizon/oneshot/p1S/block24](horizon/oneshot/p1S/block24/) | 1 |
| [horizon/oneshot/p2C](horizon/oneshot/p2C/) | 2 |
| [horizon/oneshot/p2C/block00](horizon/oneshot/p2C/block00/) | 1 |
| [horizon/oneshot/p2C/block08](horizon/oneshot/p2C/block08/) | 1 |
| [horizon/oneshot/p2C/block16](horizon/oneshot/p2C/block16/) | 1 |
| [horizon/oneshot/p2C/block24](horizon/oneshot/p2C/block24/) | 1 |
| [horizon/oneshot/p2D](horizon/oneshot/p2D/) | 2 |
| [horizon/oneshot/p2D/block00](horizon/oneshot/p2D/block00/) | 1 |
| [horizon/oneshot/p2D/block08](horizon/oneshot/p2D/block08/) | 1 |
| [horizon/oneshot/p2D/block16](horizon/oneshot/p2D/block16/) | 1 |
| [horizon/oneshot/p2D/block24](horizon/oneshot/p2D/block24/) | 1 |
| [horizon/oneshot/p2E](horizon/oneshot/p2E/) | 2 |
| [horizon/oneshot/p2E/block00](horizon/oneshot/p2E/block00/) | 1 |
| [horizon/oneshot/p2E/block08](horizon/oneshot/p2E/block08/) | 1 |
| [horizon/oneshot/p2E/block16](horizon/oneshot/p2E/block16/) | 1 |
| [horizon/oneshot/p2E/block24](horizon/oneshot/p2E/block24/) | 1 |
| [horizon/oneshot/p2F](horizon/oneshot/p2F/) | 2 |
| [horizon/oneshot/p2F/block00](horizon/oneshot/p2F/block00/) | 1 |
| [horizon/oneshot/p2F/block08](horizon/oneshot/p2F/block08/) | 1 |
| [horizon/oneshot/p2F/block16](horizon/oneshot/p2F/block16/) | 1 |
| [horizon/oneshot/p2F/block24](horizon/oneshot/p2F/block24/) | 1 |
| [horizon/oneshot/p2G](horizon/oneshot/p2G/) | 2 |
| [horizon/oneshot/p2G/block00](horizon/oneshot/p2G/block00/) | 1 |
| [horizon/oneshot/p2G/block08](horizon/oneshot/p2G/block08/) | 1 |
| [horizon/oneshot/p2G/block16](horizon/oneshot/p2G/block16/) | 1 |
| [horizon/oneshot/p2G/block24](horizon/oneshot/p2G/block24/) | 1 |
| [horizon/online2](horizon/online2/) | 14 |
| [horizon/online2/eval](horizon/online2/eval/) | 14 |
| [horizon/online2/grpo/fit](horizon/online2/grpo/fit/) | 3 |
| [horizon/online2/grpo/pool](horizon/online2/grpo/pool/) | 4 |
| [horizon/online2/grpo/teacher](horizon/online2/grpo/teacher/) | 4 |
| [horizon/online2/route/fit](horizon/online2/route/fit/) | 4 |
| [horizon/online2/route/pool](horizon/online2/route/pool/) | 6 |
| [horizon/online2/route/teacher](horizon/online2/route/teacher/) | 4 |
| [horizon/online2/sdpo/fit](horizon/online2/sdpo/fit/) | 4 |
| [horizon/online2/sdpo/pool](horizon/online2/sdpo/pool/) | 4 |
| [horizon/online2/sdpo/teacher](horizon/online2/sdpo/teacher/) | 4 |
| [horizon/online2/sft/fit](horizon/online2/sft/fit/) | 3 |
| [horizon/online2/sft/pool](horizon/online2/sft/pool/) | 6 |
| [horizon/online2/sft/teacher](horizon/online2/sft/teacher/) | 4 |
| [horizon/online2/srpo/fit](horizon/online2/srpo/fit/) | 4 |
| [horizon/online2/srpo/pool](horizon/online2/srpo/pool/) | 4 |
| [horizon/online2/srpo/teacher](horizon/online2/srpo/teacher/) | 4 |
| [horizon/option](horizon/option/) | 9 |
| [horizon/original_correction](horizon/original_correction/) | 5 |
| [horizon/original_eval](horizon/original_eval/) | 14 |
| [horizon/original_evidence](horizon/original_evidence/) | 22 |
| [horizon/original_fit](horizon/original_fit/) | 10 |
| [horizon/original_pool](horizon/original_pool/) | 12 |
| [horizon/original_precision](horizon/original_precision/) | 3 |
| [horizon/original_teacher](horizon/original_teacher/) | 4 |
| [horizon/p0/greedy](horizon/p0/greedy/) | 2 |
| [horizon/p0/groups](horizon/p0/groups/) | 4 |
| [horizon/p0/probe](horizon/p0/probe/) | 1 |
| [horizon/p0/sweep](horizon/p0/sweep/) | 2 |
| [horizon/p1](horizon/p1/) | 1 |
| [horizon/p1/fit/A_r1](horizon/p1/fit/A_r1/) | 1 |
| [horizon/p1/fit/A_r2](horizon/p1/fit/A_r2/) | 1 |
| [horizon/p1/fit/A_r3](horizon/p1/fit/A_r3/) | 1 |
| [horizon/p1/fit/A_r4](horizon/p1/fit/A_r4/) | 1 |
| [horizon/p1/fit/A_r5](horizon/p1/fit/A_r5/) | 1 |
| [horizon/p1/fit/A_r6](horizon/p1/fit/A_r6/) | 1 |
| [horizon/p1/fit/B_r1](horizon/p1/fit/B_r1/) | 1 |
| [horizon/p1/fit/B_r2](horizon/p1/fit/B_r2/) | 1 |
| [horizon/p1/fit/C_r1](horizon/p1/fit/C_r1/) | 1 |
| [horizon/p1/fit/C_r2](horizon/p1/fit/C_r2/) | 1 |
| [horizon/p1/fit/C_r3](horizon/p1/fit/C_r3/) | 1 |
| [horizon/p1/fit/C_r4](horizon/p1/fit/C_r4/) | 1 |
| [horizon/p1/fit/C_r5](horizon/p1/fit/C_r5/) | 1 |
| [horizon/p1/fit/C_r6](horizon/p1/fit/C_r6/) | 1 |
| [horizon/p1/fit/D_r1](horizon/p1/fit/D_r1/) | 1 |
| [horizon/p1/fit/D_r2](horizon/p1/fit/D_r2/) | 1 |
| [horizon/p1/fit/probeA300](horizon/p1/fit/probeA300/) | 1 |
| [horizon/p1/l90](horizon/p1/l90/) | 1 |
| [horizon/p1/rolls/A_r1_pool](horizon/p1/rolls/A_r1_pool/) | 2 |
| [horizon/p1/rolls/A_r2_pool](horizon/p1/rolls/A_r2_pool/) | 2 |
| [horizon/p1/rolls/A_r3_pool](horizon/p1/rolls/A_r3_pool/) | 2 |
| [horizon/p1/rolls/A_r4_pool](horizon/p1/rolls/A_r4_pool/) | 2 |
| [horizon/p1/rolls/A_r5_pool](horizon/p1/rolls/A_r5_pool/) | 2 |
| [horizon/p1/rolls/A_r6_pool](horizon/p1/rolls/A_r6_pool/) | 2 |
| [horizon/p1/rolls/B_r1_pool](horizon/p1/rolls/B_r1_pool/) | 2 |
| [horizon/p1/rolls/B_r2_pool](horizon/p1/rolls/B_r2_pool/) | 2 |
| [horizon/p1/rolls/B_r3_pool](horizon/p1/rolls/B_r3_pool/) | 2 |
| [horizon/p1/rolls/C_r1_pool](horizon/p1/rolls/C_r1_pool/) | 2 |
| [horizon/p1/rolls/C_r2_pool](horizon/p1/rolls/C_r2_pool/) | 2 |
| [horizon/p1/rolls/C_r3_pool](horizon/p1/rolls/C_r3_pool/) | 2 |
| [horizon/p1/rolls/C_r4_pool](horizon/p1/rolls/C_r4_pool/) | 2 |
| [horizon/p1/rolls/C_r5_pool](horizon/p1/rolls/C_r5_pool/) | 2 |
| [horizon/p1/rolls/C_r6_pool](horizon/p1/rolls/C_r6_pool/) | 2 |
| [horizon/p1/rolls/D_r1_pool](horizon/p1/rolls/D_r1_pool/) | 2 |
| [horizon/p1/rolls/D_r2_pool](horizon/p1/rolls/D_r2_pool/) | 2 |
| [horizon/p1/rolls/D_r3_pool](horizon/p1/rolls/D_r3_pool/) | 2 |
| [horizon/p1/rolls/ev_55_A_r3](horizon/p1/rolls/ev_55_A_r3/) | 2 |
| [horizon/p1/rolls/ev_55_A_r6](horizon/p1/rolls/ev_55_A_r6/) | 2 |
| [horizon/p1/rolls/ev_55_C_r3](horizon/p1/rolls/ev_55_C_r3/) | 2 |
| [horizon/p1/rolls/ev_55_C_r6](horizon/p1/rolls/ev_55_C_r6/) | 2 |
| [horizon/p1/rolls/ev_55_base](horizon/p1/rolls/ev_55_base/) | 2 |
| [horizon/p1/rolls/ev_55_t55_EM10](horizon/p1/rolls/ev_55_t55_EM10/) | 2 |
| [horizon/p1/rolls/ev_55_t55_SFT10](horizon/p1/rolls/ev_55_t55_SFT10/) | 2 |
| [horizon/p1/rolls/ev_55_t55_SFT30](horizon/p1/rolls/ev_55_t55_SFT30/) | 2 |
| [horizon/p1/rolls/ev_55_t55_SFT30_EM10](horizon/p1/rolls/ev_55_t55_SFT30_EM10/) | 2 |
| [horizon/p1/rolls/ev_70_base](horizon/p1/rolls/ev_70_base/) | 2 |
| [horizon/p1/rolls/ev_70_t70_EM10](horizon/p1/rolls/ev_70_t70_EM10/) | 2 |
| [horizon/p1/rolls/ev_70_t70_SFT10](horizon/p1/rolls/ev_70_t70_SFT10/) | 2 |
| [horizon/p1/rolls/ev_70_t70_SFT30](horizon/p1/rolls/ev_70_t70_SFT30/) | 2 |
| [horizon/p1/rolls/ev_70_t70_SFT30_EM10](horizon/p1/rolls/ev_70_t70_SFT30_EM10/) | 2 |
| [horizon/p1/rolls/l90c_t38](horizon/p1/rolls/l90c_t38/) | 2 |
| [horizon/p1/rolls/l90c_t51](horizon/p1/rolls/l90c_t51/) | 2 |
| [horizon/p1/rolls/l90c_t55](horizon/p1/rolls/l90c_t55/) | 2 |
| [horizon/p1/rolls/l90c_t56](horizon/p1/rolls/l90c_t56/) | 2 |
| [horizon/p1/rolls/l90c_t57](horizon/p1/rolls/l90c_t57/) | 2 |
| [horizon/p1/rolls/l90c_t61](horizon/p1/rolls/l90c_t61/) | 2 |
| [horizon/p1/rolls/l90c_t67](horizon/p1/rolls/l90c_t67/) | 2 |
| [horizon/p1/rolls/l90c_t70](horizon/p1/rolls/l90c_t70/) | 2 |
| [horizon/p1/rolls/l90c_t77](horizon/p1/rolls/l90c_t77/) | 2 |
| [horizon/p1/rolls/l90c_t78](horizon/p1/rolls/l90c_t78/) | 2 |
| [horizon/p1/rolls/sw_task0_T1](horizon/p1/rolls/sw_task0_T1/) | 2 |
| [horizon/p1/warm/t55_EM10](horizon/p1/warm/t55_EM10/) | 1 |
| [horizon/p1/warm/t55_SFT10](horizon/p1/warm/t55_SFT10/) | 1 |
| [horizon/p1/warm/t55_SFT30](horizon/p1/warm/t55_SFT30/) | 1 |
| [horizon/p1/warm/t55_SFT30_EM10](horizon/p1/warm/t55_SFT30_EM10/) | 1 |
| [horizon/p1/warm/t70_EM10](horizon/p1/warm/t70_EM10/) | 1 |
| [horizon/p1/warm/t70_SFT10](horizon/p1/warm/t70_SFT10/) | 1 |
| [horizon/p1/warm/t70_SFT30](horizon/p1/warm/t70_SFT30/) | 1 |
| [horizon/p1/warm/t70_SFT30_EM10](horizon/p1/warm/t70_SFT30_EM10/) | 1 |
| [horizon/packet](horizon/packet/) | 1 |
| [horizon/packet/regression](horizon/packet/regression/) | 8 |
| [horizon/pair_eval](horizon/pair_eval/) | 6 |
| [horizon/pair_mass](horizon/pair_mass/) | 10 |
| [horizon/paired_prefix](horizon/paired_prefix/) | 4 |
| [horizon/pairing](horizon/pairing/) | 6 |
| [horizon/pairing/cross1_0](horizon/pairing/cross1_0/) | 1 |
| [horizon/pairing/cross1_1](horizon/pairing/cross1_1/) | 1 |
| [horizon/pairing/cross2_0](horizon/pairing/cross2_0/) | 1 |
| [horizon/pairing/cross2_1](horizon/pairing/cross2_1/) | 1 |
| [horizon/pairing/fixed](horizon/pairing/fixed/) | 4 |
| [horizon/pairing/mean_0](horizon/pairing/mean_0/) | 1 |
| [horizon/pairing/mean_1](horizon/pairing/mean_1/) | 1 |
| [horizon/pairing/rms_0](horizon/pairing/rms_0/) | 1 |
| [horizon/pairing/rms_1](horizon/pairing/rms_1/) | 1 |
| [horizon/path_support](horizon/path_support/) | 2 |
| [horizon/persist_eval](horizon/persist_eval/) | 11 |
| [horizon/persist_fit](horizon/persist_fit/) | 3 |
| [horizon/persist_fit/mask_0](horizon/persist_fit/mask_0/) | 1 |
| [horizon/persist_fit/mask_1](horizon/persist_fit/mask_1/) | 1 |
| [horizon/persist_fit/persist_0](horizon/persist_fit/persist_0/) | 1 |
| [horizon/persist_fit/persist_1](horizon/persist_fit/persist_1/) | 1 |
| [horizon/persist_fit/route_0](horizon/persist_fit/route_0/) | 1 |
| [horizon/persist_fit/route_1](horizon/persist_fit/route_1/) | 1 |
| [horizon/persist_preflight_1047](horizon/persist_preflight_1047/) | 1 |
| [horizon/persist_preflight_1047/persist_fit](horizon/persist_preflight_1047/persist_fit/) | 1 |
| [horizon/prefix_guard](horizon/prefix_guard/) | 25 |
| [horizon/prefix_overlap](horizon/prefix_overlap/) | 4 |
| [horizon/prefix_paths](horizon/prefix_paths/) | 20 |
| [horizon/prefix_paths/batches](horizon/prefix_paths/batches/) | 16 |
| [horizon/prefix_paths/external](horizon/prefix_paths/external/) | 6 |
| [horizon/prefix_paths/regression](horizon/prefix_paths/regression/) | 4 |
| [horizon/probe2](horizon/probe2/) | 8 |
| [horizon/prompt_eval](horizon/prompt_eval/) | 15 |
| [horizon/prompt_repeat](horizon/prompt_repeat/) | 8 |
| [horizon/readout](horizon/readout/) | 16 |
| [horizon/readout/cv](horizon/readout/cv/) | 19 |
| [horizon/ready](horizon/ready/) | 13 |
| [horizon/renew](horizon/renew/) | 12 |
| [horizon/renew/eval](horizon/renew/eval/) | 14 |
| [horizon/reopen](horizon/reopen/) | 14 |
| [horizon/rep](horizon/rep/) | 22 |
| [horizon/replica_signal](horizon/replica_signal/) | 3 |
| [horizon/retention](horizon/retention/) | 6 |
| [horizon/retest_eval](horizon/retest_eval/) | 11 |
| [horizon/retest_fit](horizon/retest_fit/) | 5 |
| [horizon/retest_fit/d4_0](horizon/retest_fit/d4_0/) | 1 |
| [horizon/retest_fit/d4_1](horizon/retest_fit/d4_1/) | 1 |
| [horizon/retest_fit/ds_0](horizon/retest_fit/ds_0/) | 1 |
| [horizon/retest_fit/ds_1](horizon/retest_fit/ds_1/) | 1 |
| [horizon/retest_fit/entropy_0](horizon/retest_fit/entropy_0/) | 1 |
| [horizon/retest_fit/entropy_1](horizon/retest_fit/entropy_1/) | 1 |
| [horizon/retest_fit/js_0](horizon/retest_fit/js_0/) | 1 |
| [horizon/retest_fit/js_1](horizon/retest_fit/js_1/) | 1 |
| [horizon/retest_fit/shift_0](horizon/retest_fit/shift_0/) | 1 |
| [horizon/retest_fit/shift_1](horizon/retest_fit/shift_1/) | 1 |
| [horizon/retest_pool](horizon/retest_pool/) | 5 |
| [horizon/retry](horizon/retry/) | 8 |
| [horizon/retry/eval](horizon/retry/eval/) | 19 |
| [horizon/revision](horizon/revision/) | 3 |
| [horizon/risk_audit](horizon/risk_audit/) | 2 |
| [horizon/risk_back](horizon/risk_back/) | 2 |
| [horizon/risk_train/kitchen](horizon/risk_train/kitchen/) | 14 |
| [horizon/risk_train/rehearsal](horizon/risk_train/rehearsal/) | 14 |
| [horizon/scope_eval](horizon/scope_eval/) | 6 |
| [horizon/scope_review](horizon/scope_review/) | 6 |
| [horizon/settle](horizon/settle/) | 3 |
| [horizon/sign_eval](horizon/sign_eval/) | 9 |
| [horizon/sign_split/new](horizon/sign_split/new/) | 8 |
| [horizon/sign_split/new/fail_0](horizon/sign_split/new/fail_0/) | 1 |
| [horizon/sign_split/new/fail_1](horizon/sign_split/new/fail_1/) | 1 |
| [horizon/sign_split/new/win_0](horizon/sign_split/new/win_0/) | 1 |
| [horizon/sign_split/new/win_1](horizon/sign_split/new/win_1/) | 1 |
| [horizon/sign_split/rehearsal](horizon/sign_split/rehearsal/) | 8 |
| [horizon/sign_split/rehearsal/fail_0](horizon/sign_split/rehearsal/fail_0/) | 1 |
| [horizon/sign_split/rehearsal/fail_1](horizon/sign_split/rehearsal/fail_1/) | 1 |
| [horizon/sign_split/rehearsal/win_0](horizon/sign_split/rehearsal/win_0/) | 1 |
| [horizon/sign_split/rehearsal/win_1](horizon/sign_split/rehearsal/win_1/) | 1 |
| [horizon/stage_controls/16](horizon/stage_controls/16/) | 6 |
| [horizon/stage_controls/16/closure_only_change](horizon/stage_controls/16/closure_only_change/) | 1 |
| [horizon/stage_controls/16/phase](horizon/stage_controls/16/phase/) | 1 |
| [horizon/stage_controls/16/placement_only_change](horizon/stage_controls/16/placement_only_change/) | 1 |
| [horizon/stage_controls/16/sft](horizon/stage_controls/16/sft/) | 1 |
| [horizon/stage_controls/16/terminal](horizon/stage_controls/16/terminal/) | 1 |
| [horizon/stage_controls/32](horizon/stage_controls/32/) | 6 |
| [horizon/stage_controls/32/closure_only_change](horizon/stage_controls/32/closure_only_change/) | 1 |
| [horizon/stage_controls/32/phase](horizon/stage_controls/32/phase/) | 1 |
| [horizon/stage_controls/32/placement_only_change](horizon/stage_controls/32/placement_only_change/) | 1 |
| [horizon/stage_eval](horizon/stage_eval/) | 6 |
| [horizon/stage_outcomes/96](horizon/stage_outcomes/96/) | 3 |
| [horizon/stage_outcomes/train](horizon/stage_outcomes/train/) | 2 |
| [horizon/stride_anchor](horizon/stride_anchor/) | 7 |
| [horizon/stride_audit](horizon/stride_audit/) | 2 |
| [horizon/stride_train](horizon/stride_train/) | 3 |
| [horizon/stride_train/blocks](horizon/stride_train/blocks/) | 3 |
| [horizon/stride_train/dense](horizon/stride_train/dense/) | 3 |
| [horizon/stride_train/phase0](horizon/stride_train/phase0/) | 3 |
| [horizon/stride_train/phase4](horizon/stride_train/phase4/) | 3 |
| [horizon/swap](horizon/swap/) | 13 |
| [horizon/swap/cv](horizon/swap/cv/) | 37 |
| [horizon/swap_eval](horizon/swap_eval/) | 11 |
| [horizon/switch64](horizon/switch64/) | 8 |
| [horizon/temporal_probe](horizon/temporal_probe/) | 7 |
| [horizon/tilt](horizon/tilt/) | 9 |
| [horizon/tilt_eval](horizon/tilt_eval/) | 7 |
| [horizon/transfer](horizon/transfer/) | 18 |
| [horizon/transport](horizon/transport/) | 8 |
| [horizon/transport/failure1](horizon/transport/failure1/) | 1 |
| [horizon/transport_eval](horizon/transport_eval/) | 6 |
| [horizon/value](horizon/value/) | 5 |
| [horizon/witness](horizon/witness/) | 9 |
| [native](native/) | 16 |
| [pcsd](pcsd/) | 19 |
| [pcsd/segment](pcsd/segment/) | 25 |
| [pcsd/segment/dense_base_only](pcsd/segment/dense_base_only/) | 3 |
| [pcsd/segment/dense_contrast_only](pcsd/segment/dense_contrast_only/) | 3 |
| [pcsd/segment/dense_cv](pcsd/segment/dense_cv/) | 3 |
| [teacher](teacher/) | 25 |
