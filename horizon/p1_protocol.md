# Phase 1 协议　单示范初始化 + 多轮在线 GRPO（路线 B，任务 55）

2026-12-18。Phase 0 判定 LIBERO-10 没有冷启动设定后，转到 LIBERO-90 粗筛（见 [p1_l90_results.md](p1_l90_results.md)）并选定任务 55。本阶段固定优化器/算法为 **GRPO（无教师、无 SRPO）**，只比较“一条示范怎样初始化”对在线 RL 的影响。

## 1. 任务与示范

- 任务：LIBERO-90 任务 55，`LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray` —— “pick up the alphabet soup and put it in the tray”。基座 `openvla/openvla-7b-finetuned-libero-10`。
- 选择依据：官方初始状态 0–3 贪心 1/4；确认评测（新布局 `311000+100*55+j`，j=0..11，两噪声 91/92，T=1.0）**2/24 = 0.083**（2 个布局各 1 次成功，其余 10 个 0/2）。G=8 独立近似全失败组比例 (1−0.083)^8 ≈ 0.50：基座偶有成功，全失败组占比仍需实际 rollout 估计。备选任务 70（采样 0/24）。
- 单条示范：LIBERO 数据 `libero_90/LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray_demo.hdf5` 的 `data/demo_0`，111 步、末步 reward=1；提取为 `horizon/p1/demo_t55.npz`（sha256 `e716f7e1d1f208126a616b56b51eaf7b80d50fbce6c9b0ca7459ab3b7dabe4a4`），训练对 110 帧动作前图 + 对应 7 维动作。备选 `demo_t70.npz`（77 步，sha256 `99d489bbcb22da13a53784d9e5bde952e09b8450695eee479b3e3ce986d4567f`）。

## 2. 参数化与示范初始化

- 与 oneshot/EMR2 相同：只更新原生动作输出行（lm_head 的 256 个动作 token 行）的残差 Δ∈R^{256×4096}；logits_256 = base + Δ·h（h 为 lm_head 前隐状态）。初始化的 Adam lr 2e-5、全批步数如下；在线更新的 AdamW lr 5e-6、weight_decay 0.01、warmup 全局 10 步、梯度裁剪 1.0、原定每轮 10 步，正式运行前改为 300 步，见下方修订。
- 初始化（`p1_warm.py`，已在两任务上运行完毕，权重在 `horizon/p1/weights/`）：
  - `EM10`：在基座自采前缀上最小化 7 维动作平均条件熵 10 步（自前缀固定，无动作标签）；
  - `SFT10` / `SFT30`：专家动作交叉熵 10 / 30 步；
  - `SFT30_EM10`：从 `SFT30` 权重出发、按该策略自采前缀做熵最小化 10 步。
  - 观测：EM10 把平均熵从 ~0.42 降到 ~0.28（KL 0.04）；SFT30 升熵到 ~0.60（KL 0.10）；SFT30_EM10 把熵从 0.48 拉回 0.34。

## 3. 臂与选择规则

在 Phase 1 主评估面板上先评测基座与四个初始化（`p1_roll.py --eval`，每臂 24 回合）。携带进入 GRPO 的初始化按以下规则选择（在看 GRPO 结果前固定）：

- **A**：无示范，基座（Δ=0）→ GRPO。
- **B**：`EM10` → GRPO（原假设的熵最小化初始化）。
- **C**：`SFT10` 与 `SFT30` 中初始化评测成功数较高者（平手取 SFT30）→ GRPO。
- **D**：选中 SFT 初始化再经 EM10 → GRPO（`SFT30_EM10` 或 `SFT10→EM`；本协议先按 `SFT30_EM10`，如选中 SFT10 再补一个 `SFT10→EM`）。
- 若算力允许再加 **F**：基座 + 高温采样 T=1.6 的 GRPO（不做动态采样）。

## 4. 在线训练与评测

- **轮次**：每臂 6 轮。第 r 轮（r=1..6）用 9 个全新布局种子 `s = 412000 + 1000(r−1) + j`（j=0..8），每布局 G=8 条 T=1.0 采样（`noise = 100 s + rep`，rep=0..7），共 72 条/轮；每轮数据在正式运行中做 300 步 GRPO 更新；跨轮保留优化器状态与权重（标签 `<臂>_r<轮>`）。
- **GRPO**：按布局成组（8 条），二值成功奖励；组内优势 =(y−mean)/(std(ddof=1)+1e-6)；全失败/全成功组优势为 0；裁剪替代目标 [0.8, 1.28]，按全部动作词元归一（除以总词元数），重要性比用采样策略 log-prob。记录每轮全失败组/混合组/全成功组数量、有效词元占比、loss/KL/熵/参数范数（`p1_fit.py` trace）。
- **评估面板**：任务 55 的留出布局 `s = 321000 + 100*55 + j → 326500–326511`（12 个）× 两噪声（`100 s + 91 + r`，r=0,1）= 24 回合/臂/检查点，T=1.0 采样，全部臂同布局同噪声；评测点：轮 0（初始化）、轮 3、轮 6。贪心/其他温度只作描述性补充。
- **指标**：面板成功数/24（主要）；训练轮次 rollout 中的全失败组比例（9 组/轮）、平均成功率；达到某成功率的面板曲线。报告配对（同布局同噪声）胜负与描述统计；n 很小，不宣称显著性。
- 本阶段不进行 SRPO 教师蒸馏；不因中期结果换臂或改评估面板。

### 剂量修订（2026-12-18 13:30，看到测试结果后、正式轮次开始前）

- 先跑了 10 步/轮的短测试：第 1 轮 10 步后训练 KL 仅 6.8e-5（A_r1）/ 8.5e-5（C_r1）、更新范数 0.028，与旧 oneshot 首轮同量级，策略几乎不动；因此把**每轮更新步数改为 300 步**（lr/warmup/其他不变；训练本身只要约 24 秒，rollout 才是瓶颈）。
- 依据：在 `A_r1_pool` 上从 base 直接拟合 300 步得到 KL 0.00726、更新范数 0.689、H 0.4131→0.4212（与 EMR2 池上 300 步的 KL≈0.008 同量级）。
- 旧的 10 步权重 A_r1/C_r1 作废并被覆盖；A、C 臂从第 1 轮以 300 步/轮重跑（第 1 轮 rollout 池复用；已采样的旧 A_r2_pool/C_r2_pool 删除）。

## 5. 输入与复算

公开表与复算命令见 [18:59 中期快照](p1_results.md)。下面的示范文件和原始轨迹是运行时输入，保留在实验环境中。

- 代码：`p1_common.py`、`p1_roll.py`、`p1_fit.py`、`p1_warm.py`、`p1_l90_screen.py`、`p1_l90_report.py`、`p1_warm_inits.sh`、`p1_eval_inits.sh`、`run_p0.sh`（双卡锁与 GPU 空闲检查）。
- 数据：`horizon/p1/demo_t55.npz`、`demo_t70.npz`、`horizon/p1/rolls/<tag>/{plan.csv,raw/*.npz,episodes.csv}`、`horizon/p1/weights/<label>.pt`、`horizon/p1/fit/<name>/trace.csv`。
- 一致性检查：`p1_roll.py` 在任务 0（LIBERO-10）布局 301000–301011、T=1.0 的 12 条结果与 Phase 0 温度扫描逐布局成功/步数完全一致。
