# 复现入口

先看 [研究报告](report.md) 和 [逐样本图](entropy.png)。上一轮 SmolVLA 在父目录，和本轮不混合计算。目录名中的 `native` 指原生动作 Token，不是全参数训练。

## 数据与环境

服务器实验根目录 `/opt/vla-study`，所有命令从这里的独立副本启动。共享解释器 `/opt/vla-runtime/env/bin/python`，Python 3.12、PyTorch 2.10、hf-libero 0.1.6、robosuite 1.4.0。`native/deps` 隔离安装 transformers 4.40.1、tokenizers 0.19.1、timm 0.9.16、huggingface-hub 0.24.7、sentencepiece 0.2.0。`native/openvla` 是配套的原始实现。`launch.sh` 依赖父目录的 `check_device.py`、共享单卡锁及 LIBERO 配置。仅授权的 Research host RTX 4090，核对 CUDA 与 EGL 映射。

- `demo0.npz` 在父目录。模型分片已在远程 `native/model` 验证，无需再下载；如需在新目录重建，`fetch.py` 写入该相对目录，必须把验证日志保留为 `native/fetch.log`。本地仅收录配置，不含 15 GB 权重。
- `native/traces` 含 32 份全程观测、模拟器状态、采样随机数、动作 logits、隐藏态和环境回报。`native/forks` 含 36 条分叉轨迹和起始图，`native/test` 为配对测试轨迹。原始数据留在服务器，CSV 包含逐文件 SHA-256。`native/ck` 有路由批次、EM 前缀、模型增量。`heads.tgz` 本地保留 15 个 FP32 输出层增量，不包含整个模型或优化器断点；SHA-256 为 `56e348723c8cd2c7dfb289067177b9ccec53469d992092695fefae20a636d715`。
- `first.log`、`fork_initial.log`、`fork.log`、`fit.log`、`test.log` 是各阶段日志；首次分叉中断后的修复见报告。首次 12 条只校正时间对齐指标，未替换动作或终局结果。`recheck.py` 和 `recheck.json` 是上一轮 SmolVLA 复核。

## 复跑顺序

不要在已有数据目录覆盖运行。用独立目录保留代码、配置、环境指向、模型、示教和校验日志，清空的输出位置不应预置 `fork.csv`。若只审核，可直接在已有服务器根目录运行下方的分析命令，不需要 GPU。CPU 分析需要 NumPy。

```bash
bash native/launch.sh run 8 83200 83201 83202 83203 >native/first.log 2>&1
bash native/sequence.sh fork fit test
../vla_restart_1212/env/bin/python -B native/audit.py
../vla_restart_1212/env/bin/python -B native/verify.py fork test
```

`events.py` 从 CSV 计算事件对齐结果，`figure.py` 在 Windows 用 Pillow 和微软雅黑重绘。`audit.py` 的 `H_early` 为前 150 步，`H_150` 为第 101 至 150 步，`h6` 是夹爪 Token 熵，`binary` 是开关二元熵。`verify.py` 给出存储半精度 logits 对在线量的舍入区间相容性检查，不能从半精度唯一复原原始浮点值。`test.csv` 是在线统计，`test_audit.csv` 中二元熵来自归档 logits，主平均熵来自在线记录。逐步训练表中的 `sd`、`gr` 是两分支诊断值，不代表每个臂都更新了两个目标。
