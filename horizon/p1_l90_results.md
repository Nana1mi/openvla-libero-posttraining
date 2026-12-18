# 路线 B　LIBERO-90 粗筛（2026-12-18）

Phase 0 判定 LIBERO-10 没有冷启动设定后，转到路线 B。本页只做粗筛，无训练。

## 协议

- 任务：LIBERO-90 全部 90 个任务（`benchmark.get_benchmark_dict()['libero_90']()`，顺序 0–89）。
- 每任务官方初始状态索引 0–3（`.pruned_init`），贪心解码（同 Phase 0 标准贪心），等待 10 步，上限 520 步。
- 90 × 4 = 360 回合；a 分片任务 0–44，b 分片任务 45–89。脚本 `p1_l90_screen.py`（复用 `p0_lib.run_batch` 的 `l90` 批处理分支）；合并与汇总 `p1_l90_report.py`。
- 结果文件 `horizon/p1/l90/{a,b}/episodes.csv` → 合并 `horizon/p1/l90/episodes.csv`（360 行，已验 sha256 与 4 条/任务）。

## 结果：按每任务成功数（/4）分组

| 成功数 | 任务数 | 任务编号 |
|---|---:|---|
| 0/4 | 73 | 其余 73 个任务（见上表文件） |
| 1/4 | 9 | 38, 51, 55, 56, 61, 67, 70, 77, 78 |
| 2/4 | 1 | 57 |
| 3/4 | 4 | 20, 54, 68, 72 |
| 4/4 | 3 | 24, 46, 47 |

非零成功任务的指令与名称：

| 任务 | 指令 | ok/4 |
|---|---|---:|
| 20 | turn on the stove（KITCHEN_SCENE3） | 3 |
| 24 | put the black bowl in the bottom drawer of the cabinet（KITCHEN_SCENE4） | 4 |
| 38 | put the right moka pot on the stove（KITCHEN_SCENE8） | 1 |
| 46 | pick up the alphabet soup and put it in the basket（LIVING_ROOM_SCENE1） | 4 |
| 47 | pick up the cream cheese box and put it in the basket（LIVING_ROOM_SCENE1） | 4 |
| 51 | pick up the butter and put it in the basket（LIVING_ROOM_SCENE2） | 1 |
| 54 | pick up the tomato sauce and put it in the basket（LIVING_ROOM_SCENE2） | 3 |
| 55 | pick up the alphabet soup and put it in the tray（LIVING_ROOM_SCENE3） | 1 |
| 56 | pick up the butter and put it in the tray（LIVING_ROOM_SCENE3） | 1 |
| 57 | pick up the cream cheese and put it in the tray（LIVING_ROOM_SCENE3） | 2 |
| 61 | pick up the chocolate pudding and put it in the tray（LIVING_ROOM_SCENE4） | 1 |
| 67 | put the white mug on the left plate（LIVING_ROOM_SCENE5） | 1 |
| 68 | put the yellow and white mug on the right plate（LIVING_ROOM_SCENE5） | 3 |
| 70 | put the chocolate pudding to the right of the plate（LIVING_ROOM_SCENE6） | 1 |
| 72 | put the white mug on the plate（LIVING_ROOM_SCENE6） | 3 |
| 77 | pick up the book and place it in the back compartment of the caddy（STUDY_SCENE2） | 1 |
| 78 | pick up the book and place it in the front compartment of the caddy（STUDY_SCENE2） | 1 |

## 确认评测：1/4 与 2/4 的 10 个任务（T=1.0 采样，实际在线条件）

对粗筛非零的 10 个任务，用新布局种子 `s = 311000 + 100 t + j`（j=0..11，12 布局），两套噪声 `noise=100 s + 91 + r`（r=0,1，共 24 回合/任务），T=1.0 采样，`p1_roll.py --eval`（与 Phase 0 温度扫描同协议，冒烟已逐条复现）。

| 任务 | 成功/24 | 比例 | 每布局成功数（0–2）的汇总 |
|---|---:|---:|---|
| 38 | 8 | 0.333 | 8 个布局各 1 |
| 51 | 13 | 0.542 | |
| **55** | **2** | **0.083** | 2 个布局各 1，其余 10 个 0 |
| 56 | 6 | 0.250 | |
| 57 | 8 | 0.333 | |
| 61 | 6 | 0.250 | |
| 67 | 15 | 0.625 | |
| **70** | **0** | 0.000 | 12 布局全 0 |
| **77** | **0** | 0.000 | 12 布局全 0 |
| 78 | 1 | 0.042 | 1 个布局 1 |

- 粗筛（官方初始状态 0–3 的贪心）与 T=1.0 新布局采样成功率排序相关不高（例如任务 67 粗筛 1/4 但采样 0.625；任务 55 粗筛 1/4 且采样 0.083）。与 Phase 0 的教训一致：以少量布局估计任务难度噪声很大。
- **选中任务 55**（`pick up the alphabet soup and put it in the tray`，LIVING_ROOM_SCENE3）作为 Phase 1 主任务：T=1.0 下 p≈0.083 且非零（2/24，两个布局各有 1 次成功）。按 G=8 独立近似，全失败组比例约 (1-0.083)^8≈0.50，既有失败空间也偶有成功信号。
- **任务 70**（`put the chocolate pudding to the right of the plate`）作为“基座采样 0/24”的备用任务；其示范已提取（77 步）。

## 判读

- 基座在 LIBERO-90 上呈两极化：73/90 个任务 4 个官方初始状态全失败（每任务只测了 4 个起点），17/90 有至少一次成功；4/4 的 46、47 与 LIBERO-10 任务 0/7 同场景同物体（字母汤、奶油奶酪盒→篮子），说明同一技能的近邻迁移；但同场景其它任务（如 50、52、53）却是 0/4。
- 确认阶段每任务只测 12 个布局、每布局两次。任务 55 的约 50% 全失败组比例为独立采样近似，实际分组结果见 [Phase 1 快照](p1_results.md)。

## 复算

```
python -B horizon/p1_l90_report.py horizon/p1/l90
```
