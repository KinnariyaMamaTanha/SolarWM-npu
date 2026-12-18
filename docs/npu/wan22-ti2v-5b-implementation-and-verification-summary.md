# Wan2.2 TI2V-5B GPU / Ascend NPU 双后端适配实现与测试总结

- **基线提交**：`212fcc2671607dd98bb266c7c85881a4b6d90e72`
- **适配范围**：`solar/config/routes.py` 中 `wan22_ti2v_5b` 的 4 条训练/推理路由、独立 preencode 分派及 `configs/solar_wm/wan22_ti2v_5b/` 下全部 11 份 YAML（保留其他模型、部署服务与评测工具原有行为）
- **交付状态**：**M1（P0–P3）、M2（P4）、P5 双端交付全部完成**（Ascend 910B2C 16 卡与 NVIDIA 8×H800 双端真机回归、双向跨后端互操作、固定输入 GPU-vs-NPU 数值对齐全部通过）
- **配套操作文档**：[Wan2.2 TI2V-5B 操作指南与实测矩阵](./wan22-ti2v-5b-npu-guide.md) | [双后端改造执行计划](./gpu-npu-execution-plan.md)

---

## 一、实现总结（P0–P5）

本次改造共修改 31 个现有文件（`+1,391 / -425` 行），新增 13 个文件（含核心运行时模块、冒烟工具、单元测试与文档），核心设计坚持**不全局劫持 `torch.cuda`/`torch.compile`、不破坏 CUDA 默认行为、基础安装保持零 Torch 可检查配置**。

### P0 · 依赖边界与基线固定
- 在 `pyproject.toml` 保留原有 CUDA `wan` extra，新增不依赖 `flash-attn` 和 CUDA Triton 的 `wan-npu` extra，并注册 `cuda` 与 `npu` pytest marker。
- 在 `docs/solar_wm/environments.md` 链入 Ascend NPU 环境说明与操作指南。
- 核对全部 11 份 5B YAML 的 `solar config resolve` 摘要保持稳定；无 `torch_npu` 的 CUDA 环境与无 `flash-attn` 的 NPU 环境均可完整导入并执行 `solar environment probe`。

### P1 · 统一加速抽象、环境探测与分布式通信
- 新增 `solar/runtime/accel.py`（350 行）：顶层仅依赖标准库，运行时延迟导入 `torch` 与按需导入 `torch_npu`。
  - 提供 `SOLAR_ACCELERATOR=auto|cuda|npu|cpu` 统一解析（`auto` 优先 CUDA，再 NPU，最后 CPU 轻量检查；显式 CUDA 绝不导入 `torch_npu`；重任务禁止静默退回 CPU）。
  - 统一封装设备绑定、同步、清缓存、峰值显存统计、随机种子/生成器、设备 RNG 读写、AMP `autocast` 以及主机/设备拷贝策略 `copy_to_device`（支持 `SOLAR_NPU_SYNC_PATHS` 按标签局部同步回退）。
- 接入 `solar/runtime/{images,provenance,randomness}.py` 与 `solar/cli.py`：`environment probe` 保留旧字段并补充加速设备、可见卡数、`torch_npu` 版本与通信后端；5B 任务在导入模型前确定执行策略并写入 `launch-manifest.json` 的 `execution_policy`（区分 `compile_flex_configured` 与 `compile_flex_effective`、生效 attention/masked_attention 后端及 offload 状态）。
- 在 `solar/backends/wan22/runtime/{distributed,sequence_parallel,preencode,readiness}.py` 统一按 `LOCAL_RANK` 绑卡与按可见卡数校验（`device_count < LOCAL_WORLD_SIZE` 报错，无硬编码卡数上限），自动选择 `CUDA→NCCL` / `NPU→HCCL`，并在 `sequence_parallel.py` 增加幂等 `reset_sequence_parallel_state()` 供 `cleanup_torchrun()` 及异常路径清理。

### P2 · 可复用 NPU 融合注意力与分段重算注意力
- 新增 `solar/runtime/attention.py`（596 行），接入 `solar/backends/wan22/runtime/modeling/attention.py`（在 CUDA 断言前完成 NPU 分派，CUDA 保留 FA2/FA3 路径）：
  - **等长无掩码（BSND）**：调用 `torch_npu.npu_fusion_attention(..., input_layout="BSND", sparse_mode=0)`，处理 `q_scale`、连续布局和输出 dtype 恢复。
  - **变长（TND）**：按真实 `q_lens`/`k_lens` 裁剪拼接为 TND（不含起始 0 的累积长度列表），计算后拆分并零填充回原 BSND，禁止短 Q 直接 `unflatten`。
  - **分段注意力（`segmented_attention`）**：按可见 KV 区间相同的连续查询段分组，合并重叠区间、去除空段并拼接可见 K/V 后执行**一次 softmax**；通过自定义 `autograd.Function`（`recompute_kv=True`）在前向仅保存原始 Q/K/V 与段元数据，反向逐段重算切片/拼接并以 FP32 累加共享 K/V 的 `dK/dV`，避免长序列/多段场景下显存随段数增长，同时保持 dropout RNG 重放一致。

### P3 · Wan 5B Stage0.5、数值精度、检查点与冻结组件 Offload
- **设备就绪与配置兼容**：`backend.py`、`contracts.py`、`readiness.py` 按动作分级检测依赖（preencode 不要求 DiT/FA，NPU 检查 `npu_fusion_attention`，CUDA 保留 FA 校验）；历史配方中的 `train.ema.device: cuda` 在运行期自动映射至当前加速设备，并支持可移植值 `auto`。
- **模型构建与高精度路径**：
  - `modeling/t5.py` 为 NPU 采用 CPU 构建后再迁移路径；`modeling/vae.py` 替换为通用 `autocast` 并保留 meta 加载。
  - `modeling/model.py`、`modeling/causal_model.py`、`anyflow.py`、`runtime/{camera,components,inference}.py` 为 NPU 提供 `prepare_rope_freqs`（避免 `complex128` 入卡）与 FP32 实部/虚部 RoPE/EchoRoPE 旋转、`flow_to_x0` 的 CPU FP64 查表 + NPU FP32 减法、以及调度表 CPU 高精度生成后转设备；保留 CUDA 原精度和导出相机轨迹的 NumPy `float64`。
- **检查点与跨后端保护**：`runtime/checkpoint.py` 与 `runtime/stage2.py` 为每 rank 运行时 RNG 状态增加 `accelerator_type` 与版本号，兼容历史 CUDA 键读取；跨后端 `full_resume` 时全 rank 集合一致拒绝并提示改用 `checkpoint.mode=weights_only` 或独立推理入口。
- **冻结组件 CPU Offload**：在 `components.py`、`stage0p5.py`、`stage1.py`、`stage1_anyflow.py`、`stage2.py` 中实现可选开关 `runtime.offload_frozen_components`（默认 `false`，不改旧 YAML 摘要，也不纳入 `checkpoint_contract` 以保持恢复兼容性），支持将冻结的 T5、VAE 与 Stage2 teacher 驻留 CPU 并按需上卡/下卡清缓存。

### P4 · Stage1 分块因果、Stage2 SGF 与 H800 发现的 FlexAttention 修复
- 保留 Stage1 / Stage2 训练配方的 `runtime.compile_flex: true` 校验：CUDA 走编译版 `FlexAttention`，NPU 忽略/不要求 `SOLARWM_COMPILE_FLEX` 且永不导入 Flex，而是通过 `SegmentedBlockMask` 分派到 P2 分段注意力（维持 128 对齐长度，仅对有效行执行分段计算，padding 行直接回填对应 V）。
- 从 TF 与无缓存推理窗口提取共享区间定义 `teacher_forcing_attention_segments` 与 `inference_window_attention_segments`，确保双端可见矩阵逐行完全一致；按 `(..., device, strategy)` 隔离掩码缓存。
- **H800 真机回归发现并修复的 CUDA 回归**：
  - 在 8×H800 首次运行 Stage1 TF 时，`_block_mask_from_segments` 的 `attention_mask` 闭包遍历解包了冻结 dataclass `AttentionSegment`，导致 PyTorch 2.5.1 TorchDynamo 抛出 `Unsupported: UNPACK_SEQUENCE FrozenDataClassVariable(AttentionSegment)`，发生 graph break 并静默退回 O(N²) eager `sdpa_dense`（触发 25.91 GiB CUDA OOM）。
  - 修复方案：在 `solar/backends/wan22/runtime/modeling/causal_model.py` 为 TF（含/无 sink）与无缓存推理窗口恢复 O(1) 闭式整数张量 `mask_mod`，同时将 `_block_mask_from_segments` 兜底路径预转换为纯整数嵌套元组；在 `tests/backends/wan22/test_stage1_segmented_mask.py` 新增 3 条 `@pytest.mark.cuda` 的 `torch.compile(flex_attention, fullgraph=True, dynamic=False)` 零图断裂前反向测试，双端复测全绿。

### P5 · 冒烟工具与测试覆盖
- 新增 `tools/accelerator_smoke.py`（182 行），支持 `torchrun` 多卡验证绑卡、集合/对象通信、带梯度的 BSND/TND/分段注意力及 SP1 FSDP 更新。
- 新增/扩展 11 个测试文件（总计约 3,400+ 行新测试代码），覆盖设备探测、注意力数值/显存/重算、建模数值、冻结组件 offload、Stage1 分段与 Flex 全图编译、Stage2 多角色与恢复、安全反序列化等全链路。

---

## 二、测试环境与基础验证结果

### 1. 两套真机环境

| 项目 | NVIDIA GPU 真机（8 × H800） | Ascend NPU 真机（16 × Ascend 910B2C） |
|---|---|---|
| 硬件与内存 | 8 × H800（80 GB HBM），Xeon 8480+，800 GiB RAM，800 GiB `/tmp` | 16 × Ascend 910B2C（64 GB HBM），Xeon 8468，800 GiB RAM，800 GiB `/tmp` |
| 驱动 / 工具链 | Driver `570.124.06`（宿主机 CUDA `12.8`） | `npu-smi 26.1.3`，CANN `9.0.0`，ATB `9.0.0.B160` |
| 虚拟环境 | `/data/SolarWM-npu/.venv`（Python `3.10.20`） | `/data/SolarWM-npu/.venv-npu`（Python `3.11.15`） |
| 框架与通信 | `torch==2.5.1+cu124`、cuDNN `9.1.0`、NCCL `2.21.5`、`flash-attn==2.8.3.post2`、`triton==3.1.0` | `torch==2.10.0+cpu`、`torch_npu==2.10.0`、HCCL、`npu_fusion_attention`（无 `flash-attn`/CUDA Triton） |
| 业务依赖 | `diffusers==0.38.0`、`transformers==5.12.1`、`peft==0.20.0`、`decord==0.6.0`、`safetensors==0.8.0`、`imageio-ffmpeg==0.8.2` | `diffusers==0.38.0`、`transformers==5.12.1`、`peft==0.20.0`、`decord==0.6.0`、`safetensors==0.9.0rc1`、`imageio-ffmpeg==0.8.2` |
| 隔离性验证 | 无 `torch_npu`；`SOLAR_ACCELERATOR=cuda solar environment probe` 不导入 `torch_npu` | 无 `flash-attn`；`SOLAR_ACCELERATOR=npu solar environment probe` 返回 `hccl` / 16 卡 |

### 2. 单测、冒烟与代码规范检查

| 检查项 | 结果 | 关键说明 |
|---|---|---|
| 11 份 5B YAML `config resolve` | **通过（11/11）** | 两套环境解析一致，配置摘要稳定 |
| 全量 pytest（H800 CUDA） | **`1,189 passed, 10 skipped`** | 含 CUDA 硬件测试、offload[cuda] 及 3 条 Flex `fullgraph=True` 测试；仅 10 条 NPU 真机跳过 |
| 全量 pytest（910B2C NPU） | **`1,194 passed, 5 skipped`** | 含 9 条 NPU 注意力真机与 1 条 offload[npu]；仅 5 条 CUDA 真机跳过 |
| `tools.accelerator_smoke`（H800） | **2 卡 / 8 卡全通过** | `cuda:0..7`，NCCL，7/7 checks `true`，峰值 `65.04 / 65.03 MB` |
| `tools.accelerator_smoke`（910B2C） | **2 卡 / 16 卡全通过** | `npu:0..15`，HCCL，7/7 checks `true`，2 卡峰值 `34.10 MB` |
| `ruff check` / `ruff format --check` / `build` / `git diff --check` | **全部通过** | wheel 包含 `solar/runtime/{accel,attention}.py`（398 文件） |

---

## 三、端到端真机回归（11 份 5B 配方 + 跨后端互操作）

使用真实 `/mnt/jiangzhangqi/zhoujingyu/models/Wan2.2-TI2V-5B` 权重与 18-clip 240f `480×864` 标准 schema raw-WDS 数据集（SP=1）：

### 1. 11 份 Wan2.2 TI2V-5B 配方双端真机矩阵（M1 + M2）

| 5B 配方 | 阶段 | Ascend 910B2C（NPU） | NVIDIA 8×H800（CUDA） |
|---|---|---|---|
| `preencode_153f.yaml` | M1 · preencode | **通过（2 卡）**：18 条 153f 分片 + `COMPLETE.json` | **通过（2 卡）**：18 条 `/latent-153f-w00` 分片 + `COMPLETE.json` |
| `train_stage0p5_fm_81f.yaml` | M1 · train + `full_resume` | **通过（16 卡 3 步 + 8 卡 1→3 恢复）**：8 卡 3 步 loss `0.0647 / 0.2179 / 0.1224`（16 卡 `0.0655 / 0.2162 / 0.1195`）；8 卡恢复 Step 2 `loss_diff=0.0`，Step 3 `5.80e-4` | **通过（8 卡 3 步 + 1→3 恢复）**：8 卡 3 步 loss `0.1465 / 0.1349 / 0.0465`；恢复样本/RNG/plan 完全一致，Step 2 `loss_diff=0.0`，Step 3 `1.80e-4` |
| `infer_stage0p5_fm_81f.yaml` | M1 · infer | **通过（1 卡）**：81f `480×864` MP4（`966,945` B） | **通过（1 卡）**：81f `480×864` MP4（`852,540` B） |
| `train_stage0p5_fm_153f.yaml` | M1 · train preencoded | **通过（8 卡）**：读取 153f 分片，loss `0.0649 / 0.2497` | **通过（8 卡）**：读取 153f 分片，loss `0.1675 / 0.2097` |
| `infer_stage0p5_fm_153f.yaml` | M1 · infer | **通过（1 卡）**：153f `480×864` MP4（`884,398` B） | **通过（1 卡）**：153f `480×864` MP4（`1,812,054` B） |
| `train_stage1_tf_fm_81f.yaml` | M2 · train TF-FM | **通过（8 卡）**：P2 分段因果（不导 Flex），`offload=true`，loss `0.1938 / 0.2046` | **通过（8 卡）**：`compile_flex_effective=true`，`offload=true`，loss `0.2405 / 0.1693` |
| `train_stage1_tf_anyflow_v1_5_81f.yaml` | M2 · train AnyFlow | **通过（8 卡）**：4-tensor delta + `offload=true`，loss `0.1674 / 0.1819` | **通过（8 卡）**：4-tensor delta + `offload=true`，loss `0.1609 / 0.1486` |
| `infer_stage1_tf_anyflow_v1_5_81f.yaml` | M2 · infer NFE4+50 | **通过（1 卡）**：无缓存分段自回归，双 pass 均 237f（`6.94 / 3.72 MB`） | **通过（1 卡）**：无缓存自回归，双 pass 均 237f（`6.45 / 2.54 MB`） |
| `train_stage2_sgf_81f.yaml` | M2 · train 6 步 + resume 5→6 + val=8 | **通过（8 卡）**：`offload=true`；Step 6 `loss_student=0.242273` 恢复零误差；8 个 237f 验证 MP4 | **通过（8 卡）**：`compile_flex_effective=true`、`offload=true`；Step 6 `loss_student=0.218502` 恢复零误差；8 个 237f compare MP4 + `COMPLETE.json` |
| `infer_stage2_sgf_81f.yaml` | M2 · infer `live`+`ema` | **通过（1 卡）**：KV-cache NFE4，双 pass 均 237f | **通过（1 卡）**：KV-cache NFE4，双 pass 均 237f（`1,935,444` B） |
| `infer_stage2_sgf_camera_length.yaml` | M2 · infer 相机长度 | **通过（1 卡）**：240f 生成/对比 MP4 + 有限 `float64` `(240,4,4)` `.npy` + `COMPLETE.json` | **通过（1 卡）**：240f 生成/对比 MP4 + 有限 `float64` `(240,4,4)` `.npy` + `COMPLETE.json` |

### 2. 双向跨后端互操作（CUDA ↔ NPU）

- **跨后端 `full_resume`（8 卡）**：CUDA ckpt → NPU 与 NPU ckpt → CUDA 均 8 rank 集合一致退出（`exitcode=2`，无挂起），明确报 `Wan full resume requires matching accelerator RNG state: checkpoint=<src>, runtime=<dst>; use checkpoint.mode=weights_only or standalone inference for cross-device weight loading`。
- **跨后端 `weights_only` 初始化（8 卡，`weights=[live,ema]`）**：CUDA → NPU（1 步 `loss=0.064744`）与 NPU → CUDA（1 步 `loss=0.146544`）均正常完成。
- **跨后端独立推理（1 卡）**：CUDA ckpt → NPU（81f MP4，`966,945` B）与 NPU ckpt → CUDA（81f MP4，`852,540` B）均正常生成。

---

## 四、为何上表端到端矩阵中的训练 loss 未对齐？是否存在问题？

**结论：不存在代码或数值实现 bug，这是完全正常的预期行为。**

上表“11 份配方双端真机矩阵”检验的是**各自独立运行的完整训练/恢复/推理端到端流程**，而不是同噪声/同时间步的数值对齐测试。两端单步 loss 数值不同由以下三个已实证确认的机制共同导致（其中第 1 条是决定性原因）：

### 1. 决定性原因：CUDA 与 Ascend NPU 的设备侧随机数流（Device RNG）天然不同
即使两端输入相同的 `data.seed=42` 与相同的 `objective_seed(42, dp_rank)`，在 `train_microbatch` 中：
- 数据读取与切帧在 CPU 侧确定性执行，因此两端在 8 卡 `train_stage0p5_fm_81f` Step 1 上拿到了**完全相同的样本与起始帧**（`sample_ids=["npu-smoke/npu-smoke-clip-008"]`、`start_frames=[62]`、`plan_fingerprint="e7301078..."`）。
- 但扩散时间步 `timestep` 与高斯噪声 `noise` 均直接在加速设备上采样（`stage0p5.py:220-238` 的 `torch.randint(..., device=self.device)` / `torch.randn_like(clean)`、`stage1.py:120-133`、`stage1_anyflow.py:192-225`、`stage2.py:1949/1971/2010/2071`）。
- PyTorch 并不保证同一随机种子在 CUDA（Philox CUDA kernel）与 Ascend NPU（`torch_npu` RNG）上生成相同的随机数序列。我们直接在两台真机上复现 `seed_process(objective_seed(42, 0))` 后首次采样的结果如下：

| 设备 | rank 0 Step 1 采得 `timestep_index` | 映射后 `timestep` | `FlowMatchScheduler.training_weight(t)` | 实测 rank 0 Step 1 loss |
|---|---:|---:|---:|---:|
| **H800 (CUDA)** | `766` | `604.34` | **`1.9627`**（钟形权重峰值附近） | **`0.1465`** |
| **910B2C (NPU)** | `382` | `889.98` | **`0.6924`**（钟形权重尾部） | **`0.0647`** |

- 同时，`solar/training/engine.py` 写入 `events/rank-00000.jsonl` 的是 **rank 0 本地单样本（`micro_batch_size=1`）的加权 MSE**。`FlowMatchScheduler.training_weight` 采用以 `t=500` 为中心的钟形高斯加权（两端趋近于 0、中段超过 `1.9`），单是两端 Step 1 采样时间步对应的权重比就达到 `1.9627 / 0.6924 = 2.83×`，直接对应实测 loss 比 `0.1465 / 0.0647 = 2.26×`（同样地，同一台机器上连续 3 步本身也会因不同 `t` 而在 `0.04–0.25` 间波动 3–4 倍）。
- 从 Step 2 起，两端设备 RNG 内部字节布局不同导致 `noise_seeds` 摘要随之分叉（H800 Step 2 `10363759615301297900` vs NPU Step 2 `15993356572896423090`），这也是跨后端 `full_resume` 必须拒绝的根本原因。

### 2. 次要叠加因素：下游阶段各自沿用本端上游 checkpoint
- `train_stage0p5_fm_153f`、`train_stage1_*` 与 `train_stage2_sgf` 在双端各自串行使用本端上游刚训练生成的 `stage0p5_weights_only.pt`（NPU 来自 16 卡 1 步更新，H800 来自 8 卡 1 步更新）和 `stage1_anyflow_weights_only.pt` 初始化，因此下游初始权重本身已包含不同的单步随机梯度更新。

### 3. 如何确认双端数值本身完全对齐（排除实现 bug）？
执行计划 `docs/npu/gpu-npu-execution-plan.md` 明确要求：**跨设备数值对齐必须使用 CPU 预先生成并落盘的同一份固定输入张量（同一潜变量、同一噪声、同一时间步 `t`、同一相机、同一 prompt、同一原始权重）**，而不是比较跨设备同种子随机采样的端到端 loss。我们在固定输入下已完成了算子级（C1）与真实 5B 全模型级（C2）直接对齐验证，详见下节——所有阶段 loss 高度一致（Stage0.5 相对误差 `9.58e-4 / 3.51e-5`、Stage1 TF 相对误差 `5.56e-6`、Stage2 Critic `8.27e-6`、Student DMD `5.79e-3`），同时双端**同后端 `full_resume`** 均为零误差/精确一致恢复。

---

## 五、固定输入 GPU（H800）vs NPU（910B2C）直接数值对齐结果

所有对比均在 CPU 生成并落盘同一份输入，在 H800 (`cuda:0`) 与 Ascend 910B2C (`npu:0`) 分别执行后，在 CPU 上以 FP64 精确计算指标。

### 1. 基础算子与融合/分段注意力（C1：103 项全通过）

| 类别 | 覆盖范围 | 验收阈值 | H800 vs 910B2C 直接差值 | 结论 |
|---|---|---|---|---|
| FP32 原生算子 | `rope_apply`、`echorope_apply`（3 模式）、`prope_qkv` & `prope_qkv_separate`（`linear`/`logd4`，前反向）、`sinusoidal_embedding_1d` (`pos<=100`)、`flow_to_x0`、`build_flowmap_schedule`、`transform_relative_viewmats` | `rtol=1e-4, atol=1e-5` | `max_abs <= 4.89e-6`, `rel_l2 <= 4.73e-7`, `cos = 1.0000000`（`pos=999` 已知边界 `3.11e-5`） | **全部通过** |
| FP16 融合与分段注意力 | BSND、TND（短 K / 短 Q）、分段 TF（含/无 sink）、分段无缓存推理窗口（`out + dQ/dK/dV`） | `rtol=1e-2, atol=1e-2` | `max_abs <= 2.44e-4`, `rel_l2 <= 3.36e-4`, `cos = 1.000000` | **全部通过** |
| BF16 融合与分段注意力 | 同上（含外层 FP32 / 内层 BF16 恢复 FP32 断言；H800 编译 Flex vs 910B2C Segmented） | `rtol=3e-2, atol=3e-2` | `max_abs <= 1.95e-3`, `rel_l2 <= 2.73e-3`, `cos >= 0.999996` | **全部通过** |

### 2. 真实 Wan2.2 TI2V-5B 组件与整模型前反向（C2：全有限且对齐）

| 真实 5B 测试项 | H800 (CUDA) | 910B2C (NPU) | H800 vs 910B2C 直接差值 |
|---|---|---|---|
| `WanTextEncoder` (UMT5-XXL, FP32 / BF16) | 有限 | 有限 | FP32: `rel_l2=3.59e-6, cos=1.0000000`；BF16: `rel_l2=2.49e-2, cos=0.9996903` |
| `Wan5BVAE` 81f / 153f 编码 (FP32) | 有限 | 有限 | `rel_l2=6.16e-4 / 6.21e-4, cos=0.9999998`；边界帧 `t0/t-1 <= 3.99e-3` |
| `Wan5BVAE` 81f / 153f 解码 (BF16→FP32) | 有限 | 有限 | `rel_l2=5.65e-3 / 5.68e-3, cos=0.999984`；边界帧 `t0/t-1 <= 2.73e-2` |
| `CausalWanModel` Stage0.5 81f 双向 FM | `loss=0.894408`, `gnorm=2.2309` | `loss=0.895265`, `gnorm=2.3090` | `loss rel=9.58e-4`, `gnorm rel=3.50e-2`, `out cos=0.997778`（浅层 BF16 梯度散布已用同卡 H800 SDPA vs FA2 验证为同量级固有敏感度） |
| `CausalWanModel` Stage0.5 153f 双向 FM | `loss=1.018104`, `gnorm=4.2143` | `loss=1.018140`, `gnorm=4.5499` | `loss rel=3.51e-5`, `gnorm rel=7.96e-2`, `out cos=0.998676` |
| `CausalWanModel` Stage1 TF 81f（Flex vs Segmented） | `loss=1.286367`, `gnorm=3.8141` | `loss=1.286360`, `gnorm=3.8142` | `loss rel=5.56e-6`, `gnorm rel=3.50e-5`, `out cos=0.997809`, 8 个关键参数梯度全部 `cos=0.9924–0.99997` |
| `CausalWanModel` Stage1 无缓存推理窗口 (`Fc=6, Fn=3`) | 有限 | 有限 | `out rel_l2=5.36e-2, cos=0.998562` |
| `CausalWanModel` Stage2 KV-cache 固定噪声 rollout (12f, NFE=4) | 有限 | 有限 | `out rel_l2=5.21e-2, cos=0.998642` |
| `CausalWanModel` Stage2 SGF Critic | `loss=1.268426`, `gnorm=3.1791` | `loss=1.268436`, `gnorm=3.2480` | `loss rel=8.27e-6`, `gnorm rel=2.17e-2`, `flow cos=0.997681` |
| `CausalWanModel` Stage2 SGF Student DMD | `loss=0.448562`, `dmd_g=0.68468`, `gnorm=0.6376` | `loss=0.445967`, `dmd_g=0.68284`, `gnorm=0.6267` | `loss rel=5.79e-3`, `gnorm rel=1.72e-2`, `gen cos=0.994939`, 8 个关键参数梯度 `cos=0.9253–0.9985` |

---

## 六、已知限制与排障要点

1. **未实测范围**：大规模真实数据集长训收敛质量与多机跨节点训练（当前已覆盖单机 1/2/8/16 卡）；非 5B 家族（`wan22_i2v_a14b`、`ltx25_video`、`minimax_h3`）与部署/评测模块维持原 GPU 行为。
2. **环境与集群注意事项**：
   - Ascend 集群注入非 4 倍数 `HCCL_RDMA_TC=146` 时需设为 `144`；
   - H800 容器若 `/lib/x86_64-linux-gnu/libcuda.so.*` 为 0 字节占位文件，编译 FlexAttention 前需设置 `TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64`；
   - 输出目录需使用支持 `renameat2(RENAME_NOREPLACE)` 的本地盘或 `tmpfs`（避免不支持该标志的 NFS）；
   - 16 卡并发 `full_resume` 800 GiB 主机叠加 tmpfs 时易触发主机内存压力，建议 8 卡或使用非 tmpfs 本地盘；
   - FSDP 训练内验证的 `validation.sample_count` 需让所有逻辑 DP rank 波次一致（如 8 卡设为 8）。
3. **回退方式**：显式设置 `SOLAR_ACCELERATOR=cuda` 即可完整回退至原 GPU 路径且不导入 `torch_npu`。
