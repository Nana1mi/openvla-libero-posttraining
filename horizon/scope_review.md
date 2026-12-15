# P 的独立核验和恢复

冻结后补充的审计工具，不更改提示、模型、初态、原指标、采样或排队脚本。P 为最多 192 步的前缀，不能报告为完整任务成功率。运行时用 Research host 项目根目录。保留 O 和 P 的原始证据。

## 何时核验

1. 运行中只核验已提交的完整八条批次。沿用原始 scope_eval.py --audit --partial。对照 episodes.csv 的前后 SHA-256。若批次在审计时提交，重新核验最新的稳定版本，勿按作业崩溃处理。保存 episodes_N.csv、checked_N.csv。若清单与检查文件的行数均为 N，用下方 verify 命令传 N。不要根据部分结果筛选提示或修改方案。
2. 到 128 条等待 after_isolate 的 verified scope_eval、ledger、exit=0。检查 episodes.csv、checked_128.csv、summary.csv、pairs.csv 和 128 个原始文件。执行下方独立审计，按主比较核对以下条件。单项 B 先触至少 12 个布局，相对禁触 B 指令净多至少 4 个布局，两个任务差值均严格为正，并在 guardB 中看到实际提前接触 A 的证据。实质性仍需核对接触轨迹。门槛只筛选下一步机制验证。不能凭借 P 自身宣称训练收益。
3. 仅完整验收后运行 --primary，按原初态无渲染回放 16 个布局的 onlyB 与 guardB 两臂，共 32 条、至多 6,144 步。核对物理轨迹和接触，完成后应见 verified replay 32。若命令连接可能超时，按 CPU 限制用独立日志和文件锁在后台运行并追踪，已有进程时不重复启动。脚本按完整轨迹写入 primary_replay.csv，可续跑。保留任何不一致并先定位原因。
4. 下载 scope_review 的 events_N.csv。满批另取 primary.csv 与 primary_replay.csv，和原始清单、原始配对统计一起核哈希。独立审计与原判定不一致时保留全部证据，暂停相关结论。

## 命令

以下为 Research host 项目目录内的命令。--verify 128 仅在完整审计后使用，部分审计时替换为相应 N。--primary 在 128 条全部复核后另行执行。

```bash
export CUDA_VISIBLE_DEVICES=-1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PYTHONPATH=$PWD/native/deps:$PWD/native PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH=/opt/vla-runtime/config MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
cpu() { nice -n 10 /opt/vla-runtime/env/bin/python -Bu "$@"; }
cpu horizon/scope_audit.py --verify 128
cpu horizon/scope_replay.py --primary
```

## 预检结论和限制

- [scope_audit.py](scope_audit.py) 复查两任务八提示的文字、目标、完整 tokenizer ID 序列与来源哈希。独立逐步判断时间关系，先接触被禁物记违例，先放好目标后接触允许，同步单列，均未见记未知；未知与未完成均不能直接记合规成功。仅 guardA、guardB 含禁触约束，其他提示的严格标签是反事实诊断。主比较按布局穷举符号翻转，并重算 24 行汇总及 3 行比较。
- 预检 --test 通过 8,192 个二元事件组合、5 厘米边界、反转、损坏输入和配对测试。已核对 [16 个提示序列](scope_review/prompt_ids.csv) 唯一，保存[输入哈希](scope_review/input_hashes.csv)。验证磁盘上存储的提示与预期相符，无法单独证明推理内部每个操作正确。
- [queue_fixtures.py](queue_fixtures.py) 在临时目录完整跑过合成的 O 次比较、P 部分与整批数据。故意改动中间提示 token 并同步更新原始文件哈希后，独立检查拒绝该记录。合成数据不进真实清单。
- [scope_replay.py](scope_replay.py) 的 --legacy 已在 98100 和 98200 各回放 192 步，核对历史动作前接触。P 实际记录为同一动作执行后的接触与位置，脚本分别处理。该检查只证明控制步边界的事件可复核，不保证检测子步内的瞬时接触。P 尚未运行时的预检不算 P 实测。
