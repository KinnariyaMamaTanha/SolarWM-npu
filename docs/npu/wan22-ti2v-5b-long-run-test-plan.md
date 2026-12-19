# Wan2.2 TI2V-5B 双后端测试计划（Stage1 TF-FM 与 Stage2 SGF-DMD）

**待真机执行。默认跑 6 次训练，共 1,200 步。** 8×H800、8×910B2C、16×910B2C 三种单机配置各做一次 Teacher Forcing 训练和一次 SGF-DMD 蒸馏。沿用 [P5 操作指南](wan22-ti2v-5b-npu-guide.md)和[验证总结](wan22-ti2v-5b-implementation-and-verification-summary.md)的环境。每次用同一段 200 步同时观察 loss、内存、性能、offload 传输和非 tmpfs 读写。200 步可以识别早期异常，无法验证最终收敛或排除慢性泄漏。

## 1. 实验矩阵与启动

| 训练任务 | 配方 | H800 单机 8 卡 | 910B2C 单机 8 卡 | 910B2C 单机 16 卡 |
| --- | --- | --- | --- | --- |
| Stage1 Teacher Forcing（TF-FM） | `train_stage1_tf_fm_81f.yaml` | 200 次优化器更新 | 200 次优化器更新 | 200 次优化器更新 |
| Stage2 SGF-DMD 蒸馏 | `train_stage2_sgf_81f.yaml` | 200 个外层步 | 200 个外层步 | 200 个外层步 |

**两阶段独立初始化。** 直接使用已有发布权重，跳过 Stage0.5 双向相机预训练和 AnyFlow 训练，也不做预编码或独立推理实验。Stage1 读取已有 153f Stage0.5 EMA。按 [Stage2 配方](../../configs/solar_wm/wan22_ti2v_5b/train_stage2_sgf_81f.yaml)的角色契约，student 加载已发布的 Stage1 AnyFlow v1.5 EMA（`anyflow_forward_map:v1_5`），teacher 和 critic 加载已有 81f Stage0.5 live。不能把本轮 TF-FM 产物直接用作该 student 的初始权重。上游权重缺失时标记相应实验受阻。

1. 在两台机器上按第 5 节探测实际非 tmpfs 挂载点。按调度器实际分配设置 `SOLAR_ACCELERATOR` 和 `NPROC`，保留分配的可见设备。核对三组初始权重和 raw-WDS 数据清单摘要。16 卡启动前用 `torchrun --standalone --nproc-per-node=16 -m tools.accelerator_smoke` 确认 HCCL 正常且本地 rank 0–15 各绑定一张不同的 NPU。
2. 每种配置分别执行下方两条训练命令。910B2C 在同一节点先跑 8 卡再跑 16 卡，避免资源争用。前 20 步用于运行时预热和采集检查，计入 200 步。第 100、200 步保存，第 200 步做一次训练内验证。第 161–180 步采集传输 trace。
3. 复用上述运行完成第 2–5 节的检查。只在需要量化开关净影响或验证断点恢复时追加对应短测。环境探测、日志分析和只读评测不增加训练步数。

- **8×H800 对 8×910B2C** 比较同卡数性能，**8×910B2C 对 16×910B2C** 测量固定每卡负载的扩展效率。三组均用 SP=1，micro batch=1，grad_accum=1，81f raw-WDS，480×864，BF16，沿用各配方 FSDP/EMA，开启激活检查点。全局批量与验证样本数均设为卡数（8 或 16），保证每个逻辑 DP rank 验证时各处理一个样本。预先确认验证集至少有 16 个合格样本。
- 固定代码提交、权重和索引摘要、训练/测试集划分、采样策略、数据种子、每 rank 的 worker 与预取数、缓存冷热状态、保存与验证频率。记录 CPU/NUMA、内存限额、卡拓扑、驱动、Torch、FA/CANN、通信库、分配器、`SOLAR_NPU_SYNC_PATHS` 及实际生效的编译选项。两个阶段均核查 CUDA Flex 与 NPU 分段注意力，发现意外 dense 回退先排障。
- 每次独立启动、使用新输出目录，按 [5B 指南](../solar_wm/backends/wan22-ti2v-5b.md)准备绝对路径。以下 Bash 模板从仓库根目录执行，默认只解析配置。设 `LAUNCH=1` 才启动训练。将代码块保存为 `wan5-plan.sh`，按对应分配分别用 `SOLAR_ACCELERATOR=cuda NPROC=8 bash wan5-plan.sh`、`SOLAR_ACCELERATOR=npu NPROC=8 bash wan5-plan.sh` 和 `SOLAR_ACCELERATOR=npu NPROC=16 bash wan5-plan.sh`。每次依次运行两个阶段。脚本负责启动训练，第 2–4 节标明的额外采集需在启动前准备。

```bash
set -euo pipefail
: "${SOLAR_MODEL_ROOT:?}" "${SOLAR_DATA_ROOT:?}" "${SOLAR_OUTPUT_ROOT:?}" "${SOLAR_ACCELERATOR:?}" "${NPROC:?}"
case "$SOLAR_ACCELERATOR/$NPROC" in
  cuda/8|npu/8|npu/16) ;;
  *) echo "Expected cuda/8, npu/8 or npu/16" >&2; exit 2 ;;
esac
mkdir -p "$SOLAR_OUTPUT_ROOT"
wan5_plan_run() {
  local id=$1 offload=$2 steps=$3 save=$4 validate=$5 recipe out
  local base="$SOLAR_MODEL_ROOT/SolarWM-5B" cfg=configs/solar_wm/wan22_ti2v_5b
  local -a init=() args
  case "$id" in
    tf_fm) recipe=train_stage1_tf_fm_81f
       init=(--set "checkpoint.path=$base-bid-stage0p5-153f/model.pt") ;;
    sgf_dmd) recipe=train_stage2_sgf_81f
       init=(--set "checkpoint.roles.student.path=$base-tf-stage1-81f/model.pt"
             --set "checkpoint.roles.teacher.path=$base-bid-stage0p5-81f/model.pt"
             --set "checkpoint.roles.critic.path=$base-bid-stage0p5-81f/model.pt") ;;
    *) return 2 ;;
  esac
  out=$(mktemp -d "$SOLAR_OUTPUT_ROOT/$SOLAR_ACCELERATOR-${NPROC}cards-$id-$offload-XXXXXX")
  args=(--config "$cfg/$recipe.yaml" "${init[@]}" --set "model.base_path=$base-base"
        --set "data.index_root=$SOLAR_DATA_ROOT" --set "data.transport.root=$SOLAR_DATA_ROOT"
        --set "distributed.world_size=$NPROC" --set "train.global_batch_size=$NPROC"
        --set train.fsdp.activation_checkpointing=true --set "validation.sample_count=$NPROC"
        --set "runtime.offload_frozen_components=$offload" --set "runtime.output_dir=$out/run"
        --set "runtime.max_steps_override=$steps" --set "runtime.save_every=$save"
        --set "runtime.validate_every=$validate")
  echo "$out"
  python -m solar config resolve "${args[@]}" > "$out/config.json"
  if [[ "${LAUNCH:-0}" == 1 ]]; then
    torchrun --standalone --nproc-per-node="$NPROC" -m solar train "${args[@]}" 2>&1 | tee "$out/console.log"
  fi
}
wan5_plan_run tf_fm true 200 100 200
wan5_plan_run sgf_dmd true 200 100 200
```

## 2. Loss 早期趋势

- 用 `runtime.max_steps_override=200` 控制停止点，保留各配方原有的学习率计划。Stage1 的 500 步学习率预热覆盖整段测试，记录实际学习率。Stage2 按角色分别统计。
- 读取全部 `events/rank-*.jsonl`，按运行、step、rank 核对每步的 8 或 16 份记录。缺失、重复冲突或恢复分叉单列，禁止补零。按逻辑 DP 样本数加权，保留原始曲线和滑动均值，关联梯度、学习率和保存/验证点。Stage1 学习率需从调度器补采，Stage2 逐批样本身份需额外记录。

| 任务 | 事件与主指标 | 比较窗口 |
| --- | --- | --- |
| Stage1 TF-FM | `optimizer_step` → `losses.flow_matching`、`gradient_norm` | 20 步滑动均值，比较首尾各 40 步 |
| Stage2 critic | `outer_step` → `metrics.loss_critic`、`critic_grad_norm`，每步更新 | 200 次更新，窗口同上 |
| Stage2 student | 只在 `metrics.student_updated=1` 时取 `loss_student`、`dmdtrain_gradient_norm`，排除占位零和混合字段 `metrics.loss` | 第 6、11、16…196 步共 39 次，按 `student_step` 画 5 次更新滑动均值，比较首尾各 8 次 |

**固定测试集复核。** 训练内验证生成视频，测试集 loss 需另做只读评测。三组共用与训练无重叠的 16 个窗口、提示、相机、CPU 生成的噪声、时间步、条件丢弃及 SGF 退出步，保存摘要。用初始权重和第 100、200 步 live 权重计算每样本 loss，Stage2 配套加载 critic 和固定 teacher，分角色汇总。禁用更新且不消耗训练 RNG。离线评测未实现时明确标记缺测。

**判读。** 两端同 seed 的设备 RNG 不同，比较窗口均值、相对变化及固定样本表现。任一非有限值立即失败。仅对两组 8 卡实验，若连续两个保存点的测试集 loss 相对 H800 偏差超过 10%（建议排查线），复查权重、窗口、采样分布和固定输入前反向。基准近零时改报绝对差。16 卡的全局批量翻倍，单列其 loss 与梯度，按累计样本数辅助比较趋势，避免将批量差异归因于硬件。短跑中曲线平坦或振荡不足以判定训练不收敛。

## 3. 显存碎片与主机内存

每次主跑连续采集 200 步，重点看在线编码、Stage2 多角色驻留、CPU 换入换出和首次保存后的回落。每次预留两个检查点、临时副本、视频及日志的空间。16 卡运行前依据 8 卡实测估算主机余量，特别检查多进程加载、冻结组件 CPU 副本、DataLoader 预取和保存峰值。对比两组 NPU 的节点总 PSS 和最差卡显存。

| 采样位置 | 数据 | 用途 |
| --- | --- | --- |
| 各 rank 每步，在更新结束后、保存前 | allocated、reserved、峰值，若提供则取 `inactive_split_bytes.all.current`、分配重试、OOM 计数 | 比较同形状、同更新类型的低水位，记录最差卡和 rank |
| 节点每 5 s，启动、保存、验证及恢复期间改为每 1 s 采样 | `nvidia-smi` / `npu-smi` 设备占用，训练与 DataLoader 进程树 RSS/PSS、线程及 worker 数 | 区分框架分配、设备总占用、共享页及 worker 增长 |
| 主机和作业 cgroup 同步采集 | MemAvailable、Swap、Shmem、页缓存、`memory.current`、`memory.max`、`memory.stat` 中 anon/file/shmem、`memory.events` | 区分匿名内存、文件缓存、tmpfs、换页和 OOM kill，避免直接累加共享 RSS |

1. 标记模型加载、优化器首次分配、编译、EMA 建立、保存/验证前后及恢复峰值。按第 21–60、61–100、111–150 步比较中位数、P95 和低水位。检查第 100 步保存后 10 步内的回落情况。Stage2 分开统计两类更新。第 196 步首次建立 student EMA，单列其常驻增量。末步保存和验证只报峰值，无法判断后续回落。
2. `(reserved - allocated) / reserved` 只表示缓存余量。结合 `inactive_split_bytes / reserved`、重试增量、分配失败时剩余空间和可用分配器快照判定碎片嫌疑。分母为零、后端缺字段或分配器不适用时填 N/A，保留原始计数与采样限制。禁止为测量额外调用 `empty_cache()`，记录 offload 自带的清缓存。
3. **短测通过条件**为无 OOM、SIGKILL、挂起或持续换页。若三个窗口低水位持续上升且累计超过卡容量或作业内存限额的 5%，或碎片代理增加 10 个百分点并伴随重试，标记待定位，保存逐 rank 曲线与快照。接近内存硬限额时安全中止。本轮只报告实际覆盖时长与增长趋势。

## 4. H800 与 910B2C 端到端性能

### 4.1 计时和峰值

- **计时窗口**。主跑先看第 21–60 步，再用第 61–100 步（截至保存前）和第 111–150 步交叉检查，每窗均为 40 步。包含数据读取、传输、前反向、通信、优化器、EMA 及事件写入。若编译仍在进行，标记受影响窗口，只比较两端均完成预热的相同窗口。Stage2 每窗有 8 次 student 更新，另列 critic-only 和 student+critic 耗时。Stage2 窗口结果代表 student EMA 建立前的性能。
- **端到端**。记录启动到首步、保存、验证、启动至进程退出总墙钟及总墙钟/200。标注 profiler 开销，双端使用相同采集方式。
- **计划补采**。现有 JSONL 无完整耗时与显存序列。计时位置为 [TrainingEngine._step](../../solar/training/engine.py) 和 [Stage2 外层循环](../../solar/backends/wan22/runtime/stage2.py)。用 [accel](../../solar/runtime/accel.py) 在窗口起点同步设备并对齐 rank，记录起始占用、重置峰值。窗口末同步后停表，各 rank 单调时钟耗时取最大值除以 40，得到 sec/step。避免逐步强制同步。报有效窗口中位数、范围及同阶段 8 卡的 `T_910B2C / T_H800`，注明单次运行内波动。
- **显存**分别报告预热、计时窗口、保存/验证和全程各卡峰值最大值与卡号（GiB），重置前保存旧峰值。主指标为 `max_memory_allocated`，同时列峰值 reserved 和设备工具采样峰值，注明后者可能漏掉尖峰。

### 4.2 910B2C 从 8 卡扩至 16 卡

每个阶段按相同的 40 步计时窗口计算全机吞吐量 `Q = 实际训练样本数 / 窗口墙钟秒数`。Stage1 每窗消耗 `40 × NPROC` 个样本。Stage2 的 40 次 critic 更新和 8 次 student 更新分别取批，合计 `48 × NPROC` 个样本，按实际事件复核。仅统计训练取批，排除验证和预取但未使用的样本。

分别报告吞吐提升倍数 `Q16 / Q8` 和扩展效率 `Q16 / (2 × Q8) × 100%`。若吞吐增长有限，核查 HCCL 等待、最慢 rank、数据读取和 offload 传输。16 卡验证样本数翻倍，完整耗时保留作业成本，扩展效率只用训练窗口。

| 阶段 | 8 卡 samples/s | 16 卡 samples/s | 吞吐倍数 | 扩展效率 |
| --- | --- | --- | --- | --- |
| Stage1 TF-FM | 待测 | 待测 | 待测 | 待测 |
| Stage2 SGF-DMD | 待测 | 待测 | 待测 | 待测 |

### 4.3 冻结组件传输开销

主跑仅在第 161–180 步开启 CUDA profiler 或 NPU profiler，Stage2 覆盖 4 次 student 更新。该段不计入常规性能窗口。按 [resident_on_device](../../solar/backends/wan22/runtime/components.py) 最外层的两次 `module.to(...)` 分别标记 T5、VAE、teacher 的 H2D 和 D2H，关联实际拷贝事件，记录方向、次数、字节、设备起止时间。单列 `empty_cache`、等待、初始化和验证。排除普通 batch、FSDP、checkpoint 搬运和组件本身计算。Stage1 仅统计 T5 和 VAE，Stage2 另计 teacher。

| 要回答的问题 | 计算方法 |
| --- | --- |
| 开启后有多少时间在搬运冻结组件？ | 每 rank 在同一 trace 窗口内取归属明确的拷贝时间区间并集，除以该 rank 窗口墙钟 × 100%。分别列 H2D、D2H、合并占比，报告 rank 中位数及最大值。重叠区间只算一次。 |
| 有多少传输时间直接拖慢训练？ | 依赖关系可追踪时，另报关键路径上未被计算或通信掩盖的拷贝时间 / 同窗墙钟。无法归因时填 N/A。传输忙碌占比包含重叠，不能直接视为降速。 |
| 开关整体代价和收益多大？ | 可选执行 `wan5_plan_run tf_fm false 60 0 0` 或 `wan5_plan_run sgf_dmd false 60 0 0`（每次额外 60 步）。固定后端、卡数和阶段，仅用开关两组第 21–60 步的耗时和窗口峰值计算 `(T_on - T_off) / T_off × 100%` 和 `peak_off - peak_on`。前者还含同步、清缓存等开销，保留负值。 |

未做关闭对照、首窗仍在编译或关闭时 OOM，净变化填 N/A。OOM 时记录失败阶段、卡号与最后占用，保留开启时的绝对性能和 trace，占比中依赖关闭基线的项填 N/A。缩小负载的实验另开行。双端只比较两边均完成且设置一致的实验组，不预设硬件速度比。

## 5. 非 tmpfs 文件系统适配

**直接复用六次主跑。** 每端选一个可写的实际非 tmpfs 挂载点作为输出根目录，优先选同类本地 ext4 或 XFS。模型和 raw-WDS 可从生产共享盘只读加载。对可用的其他本地盘或 NFS 仅做下方轻量探测，不展开存储组合训练。报告中区分“探测通过”和“已完成训练读写”。若两端使用不同类型存储，注明对端到端性能的影响。

**先探测再写大文件。** 对每个实际根目录记录 `findmnt -T "$ROOT" -o TARGET,SOURCE,FSTYPE,OPTIONS`、`df -hT`、`df -i`、配额、权限、内核及客户端版本，核对 TMPDIR、数据缓存和 staging 未误落 tmpfs。下列 Python 在已创建且可写的 `SOLAR_OUTPUT_ROOT` 中使用独立临时目录，调用[仓库发布实现](../../solar/runtime/create_only.py)验证文件硬链接、目录锁、fsync、同父目录 `renameat2(RENAME_NOREPLACE)` 和重复发布保护。用 `python -` 执行，生产共享盘另做跨客户端竞争。

```python
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from solar.runtime.create_only import publish_directory_no_replace, write_file_create_only

with TemporaryDirectory(dir=os.environ["SOLAR_OUTPUT_ROOT"]) as tmp:
    root = Path(tmp)
    opts = dict(error_type=RuntimeError, label="probe")
    for i in range(2):
        stage = root / f"stage-{i}"
        stage.mkdir()
        write_file_create_only(stage / "payload", bytes([i]), **opts)
        try:
            publish_directory_no_replace(stage, root / "final", **opts)
        except RuntimeError as exc:
            if i == 0 or "target appeared" not in str(exc):
                raise
        else:
            if i == 1:
                raise AssertionError("duplicate publish succeeded")
    assert (root / "final/payload").read_bytes() == bytes([0])
```

1. 将 `TMPDIR` 指到实际非 tmpfs 测试目录，执行 `python -m pytest -q tests/data/test_transport.py tests/runtime/test_create_only_file.py`。若共享盘发布失败，记录 errno 和挂载参数，仅保留只读输入测试，改用探测通过的本地盘输出。禁止降级覆盖目标。
2. 在六次主跑中检查 raw-WDS 读取、事件追加、两次检查点提交和末次验证视频，记录读盘等待、保存墙钟和主机峰值。检查 Stage1 的 `model.pt` 及 Stage2 同一提交的 `model.pt`、`critic.pt`，通过只读加载核对步数、角色和完整性。
3. **可选恢复短测**只对需要复核的挂载点执行。沿用对应 Stage2 主跑的角色、卡数、拓扑和配置，在新的输出目录设置 `runtime.resume_from` 为第 100 步检查点目录的绝对路径，`runtime.max_steps_override=101`，关闭保存与验证。仅追加 1 个外层步，第 101 步应同时更新 student 和 critic。与原主跑第 101 步对比进度、样本、RNG 和分角色 loss，记录恢复峰值。16 卡并发加载有主机 OOM 风险，先核实可用内存和 cgroup 限额，避免将检查点放在 tmpfs。未做此项时标记恢复未测。

## 6. 交付与结论

每次保留命令、环境、解析配置、`launch-manifest.json`、`run-result.json`、全 rank 事件、监控原始序列、trace 与检查点摘要。按运行 ID 关联曲线、异常前后日志和下表。空缺写明原因，区分通过、失败、待定位、未测与不适用。

| 负载 / 后端 / 卡数 / 挂载 / offload | 计时窗口 sec/step 中位数 [范围] | 完整 sec/step | 峰值 allocated / reserved GiB | H2D / D2H / 合并 % | 开关耗时变化 % / 节省 GiB | 证据 |
| --- | --- | --- | --- | --- | --- | --- |
| Stage1 TF-FM / 8×H800 / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |
| Stage1 TF-FM / 8×910B2C / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |
| Stage1 TF-FM / 16×910B2C / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |
| Stage2 SGF-DMD / 8×H800 / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |
| Stage2 SGF-DMD / 8×910B2C / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |
| Stage2 SGF-DMD / 16×910B2C / 待填 / on | 待测 | 待测 | 待测 | 待测 | 可选 | 运行 ID |

- [ ] 各阶段训练和测试集 loss、梯度、双端差异及固定视频，明确趋势覆盖步数。
- [ ] 每卡显存、碎片代理、主机 PSS/cgroup 曲线及恢复峰值，标注连续时长和边界事件。
- [ ] 8 卡双端性能对照、910B2C 从 8 卡到 16 卡的吞吐和扩展效率、offload 传输归因和容量限制，给出各阶段开关建议。
- [ ] 每个挂载点按只读输入、发布探测、训练输出、恢复分别列结论，附失败复现和可用路径。
