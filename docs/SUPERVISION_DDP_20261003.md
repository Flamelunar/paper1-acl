# 双卡 GRPO 接续核验与待执行加载

本记录补充 `TRAINING_AND_MAIN_RUN_20261003.md` 和 `SUPERVISION_FIXES_20261003.md`。正式实验配置哈希仍为 `0eb75fe76238dee4f48bf6593b7b870ed0019bc8a8b56547277b6d93762326b3`。训练预算、三骨干、五方法、500 场景、三个完整重复及 Qwen3-14B 本地裁判范围均未修改。

## 已复现的问题

原训练监督器的双卡分支使用 `torchrun --standalone`。两进程 CPU 验证中，启动器不断报告对 `pd182` 的 TCP 连接失败，实际两个训练 worker 尚未启动。服务器将自己的主机名解析为 `192.180.18.20`，该地址在本机不可达。原始日志保存在结果目录 `supervisor/verification/grpo_ddp_runtime/llama.before-loopback.log`。

发现问题后仅停止了本次 CPU 验证的 `torchrun` 进程；正式 SFT、两个正式监督器及其他 GPU 任务继续运行。

## 已部署并验证的修复

- 新增 `AAAIpersuasion-codedata/utils/distributed_launch.py`：单机 DDP 使用静态 rendezvous、`127.0.0.1` 和系统分配的空闲端口，不依赖服务器主机名的网络路由。
- 更新 `AAAIpersuasion-codedata/scripts/train_supervisor.py` 的双卡命令构造。每卡 batch 1、累积 4，全局优化 batch 仍为 8；单卡路径、GPU 门槛和正式 GRPO 400 步、8 个生成、`512→256→0` 预算均未改动。
- 更新只读 `scripts/check_run_status.py`：新作业准备数据、尚未写出 training contract 时显示启动阶段；缺失启动日志也有明确状态。报告额外显示监督器加载修复的待办，不把这些启动状态当作训练失败。

验证使用正式代码中的公共提示渲染、生成前预算绑定、LoRA 配置及安装的 TRL Trainer。Qwen2、Llama 和 Gemma2 三个 tiny 架构各完成两进程 CPU 训练：每进程累积 4、总生成数 8、全局 batch 8、共 6 个优化步，两进程的阶段序列均为 `1,1,2,2,3,3`。每次生成的 8 个反应样本属于同一动作对应的同一场景，分布式分组得到核验。

这些验证证明单机启动、数据分组和预算切换的运行兼容性。它们没有使用正式模型权重，没有占用 GPU，也不证明正式显存足够或模型预测效果更好。正式 GPU 训练仍须在资源门槛满足后观察实际运行。

证据目录：`AAAI_main_results_qwen3_14b/supervisor/verification/grpo_ddp_runtime/`。

| 文件 | 证据 |
| --- | --- |
| `llama.json/.log`、`qwen.json/.log`、`gemma.json/.log` | 三架构两进程、六步 CPU Trainer 的实际记录 |
| `*_launch.json` | 实际 loopback 静态 rendezvous 命令 |
| `check_grpo_ddp_runtime.py` | 完整可复现验证脚本 |
| `status_startup_verification.json` | 缺失日志、尚无 contract 及有进度日志三种状态处理 |
| `train_supervisor.before-loopback.py` | 原监督器源码备份 |
| `check_run_status.before-startup-guard.py` | 原只读核对脚本备份 |
| `deployment.json` | 部署哈希、验证信息及当前加载状态 |

`utils/distributed_launch.py` SHA-256：`8c7751b20f88ec164bdeab10f801bc7984569b0b05d3fcf3ade36ae68ae9713e`。

`scripts/train_supervisor.py` 部署后 SHA-256：`4c584052581c473ff61e01ef87f8a6c07b3cbc4db1f86139b48fe0ffc5cab151`。

## 已完成的安全接续

**安全接续已于 2026-10-03 23:10:57 +0800 完成。** 原训练监督器 PID `1104531` 已在当前 SFT 自然退出、合并验收通过后被替换；新训练监督器 PID `2096322` 已加载 loopback 双卡启动修复。原 SFT worker 退出码为 0，训练步数为 1419，合并模型的九个分片通过 payload 尺寸核验。主实验监督器 PID `1116370` 保持运行。实际证据见 `supervisor/maintenance/handoff_verified.json` 与 `controller_reload_status.json`。

已安排一次性接续进程在当前 SFT 完成的边界加载新监督器：它先等完整训练预算对应的 `trainer_metrics.json` 写出，再暂时冻结控制器的下一作业调度；现有子进程继续完成模型合并。只有原训练子进程退出、合并权重与 contract 验收通过、且没有活动子进程时，才替换训练控制器。无需等待九项 SFT 全部结束。操作核对真实 PID、进程启动时间、命令行、工作目录及 `/proc` 状态；不能只根据旧状态文件操作。

接续操作要求：

1. 核对目标只为当前训练监督器。短暂停止该监督器的调度，重新检查其直接子进程和状态文件，防止在读状态与替换之间刚好启动新作业。
2. 若存在任何活动训练或已启动但尚未写入状态的子进程，立即恢复监督器调度并继续等待，不替换它，不再启动第二个监督器。
3. 确认没有活动子进程后，仅替换训练监督器；等待原 PID 终止、训练锁释放，再按同一配置启动新版。主实验监督器继续等待原训练状态文件，不需要替换。
4. 验证新监督器读取相同配置哈希、识别已完成的完整合并 checkpoint，并继续原计划中下一项训练；不能重新训练已完成任务或修改其输出目录。
5. 记录原/新 PID、时间、实际命令与源码哈希，更新 `deployment.json` 的加载状态，重新执行只读核对脚本。

若资源提前满足而旧监督器已经进入双卡 GRPO，先查看真实 launcher/worker 与日志。只有确认命中上述主机名故障、训练 worker 未启动、没有正式训练产物时，才处理该失败启动并在相同配置下接续。若单卡 GRPO 正常运行则让它完成，不能因为观察超时或待办文件而重启。

### 一次性自动接续的实际句柄

接续脚本已完成并退出。历史启动记录：`supervisor/verification/grpo_ddp_runtime/reload_train_controller.py` 于 **2026-10-03 22:26:33 +08:00** 启动，PID **2023018**，启动 tick **131210729**。它等到原训练监督器 PID `1104531`（启动 tick `124782084`）的 SFT 自然完成，未重启训练 worker。最新阶段与替换证据应读取下列记录；已完成的接续进程退出属于预期状态：

- `supervisor/maintenance/controller_reload_status.json`：等待、合并验收、控制器替换或失败阶段及真实 PID。
- `supervisor/maintenance/controller_reload_launch.json`：实际命令、配置哈希、开始时间。
- `supervisor/maintenance/controller_reload.log`：接续脚本日志。
- `supervisor/maintenance/train_status.before_controller_reload.json`：替换边界的原状态备份，只有替换阶段到达后才会生成。

接续流程已在临时 CPU 进程中验证三种情形：成功接续、原训练 worker 退出码 7、合并权重 payload 损坏。成功情形中原 worker 只启动一次并自然退出，旧控制器未调度第二个作业；失败情形保留故障、恢复原控制器，不启动替换控制器。核对脚本也验证了按项目工作目录过滤监督器，不会把临时 fixture 的同名进程计入正式监督进程。

证据：`supervisor/verification/grpo_ddp_runtime/controller_reload_runtime_tests.json`。接续脚本 SHA-256：`0dee9e07cac2f9984effe3bfd3246648181c0dc64980fe0fa62f4e8da3efa031`。这些是控制流程兼容性验证，不是模型性能实验。

### Gemma 下一阶段数据核验

真实 Gemma tokenizer 对三类 SFT 的全部训练、验证数据进行了 CPU 核验，共 **25,515** 条记录。每类为 7,560 条训练、945 条验证；各类最大总 token 数为 Strategy **452**、Transition **562**、Structured **720**，均在冻结的 4,096-token 上限内。完整提示被保留，提示标签全部被屏蔽，BOS 仅加入一次。

证据：`supervisor/verification/gemma_sft_data_audit.json`，可复现脚本 `supervisor/verification/check_gemma_sft_data.py`。没有加载权重、占用 GPU 或读取最终 500 条测试场景。

## 本轮实际进度的读取

本记录不固定当前步数；实际进度由 `SUPERVISION_LATEST.md`、`supervisor/current_health.json` 及真实进程/日志提供。执行只读核对：

```bash
/app/hzj/anaconda3/envs/ljj/bin/python \
  /app/hzj/liujianjian/ljj-1-paper/AAAIpersuasion-codedata/scripts/check_run_status.py
```

完整任务仍须完成 12 个正式训练作业、7 个验证联通任务、39 个生成任务、39 个本地评估任务及最终表格核验。API 评估继续暂缓，验证目录中的排版预览和 tiny 训练日志均不能作为主实验结果。
