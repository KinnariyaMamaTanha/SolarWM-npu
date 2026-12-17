# SolarWM Wan2.2 TI2V-5B GPU / 昇腾 NPU 双后端改造执行计划

> **交给 Execute mode 的任务指令**
>
> 在 `/home/kinnari/repos/SolarWM-npu` 实施下列改造。以 `/home/kinnari/repos/gpu2npu` 为只读参考。本轮仅适配 `wan22_ti2v_5b`，按 P0 至 P5 顺序推进，每步补测试、运行对应检查并记录结果。缺少某种硬件、权重或数据时，继续能独立完成的实现和测试，逐项标记待验证内容。不要把配置解析、模拟测试或跳过的测试记为真机通过。

基线为 `162c21ec11011aeae80d3c622a1a8eb6905f9daa`。下文路径相对 SolarWM 仓库根目录，`REF` 指向上述示例仓库。新增的环境变量、模块及测试文件均为拟议实现。执行前查看 `git status --short`、`git rev-parse HEAD` 和当前目录指令，保留已有修改。基线有变化时按符号重新定位。

## 交付范围与顺序

目标是让 Wan2.2 TI2V-5B 的现有预编码、训练、验证、推理和断点恢复路径同时支持 NVIDIA CUDA / NCCL 与 Ascend NPU / HCCL，保留 GPU 默认行为、公开命令、权重格式、数据口径和无加速卡的配置检查。

**范围以 `solar/config/routes.py` 中 `wan22_ti2v_5b` 的 4 条路由、独立 preencode 分派和 `configs/solar_wm/wan22_ti2v_5b/` 下 11 份 YAML 为准。** 只修改 5B 运行路径及其必需的共享模块。共用的 Wan 后端和 CLI 按规范化后的 `route.family == "wan22_ti2v_5b"` 或等价后端标识启用新策略，保留其他模型的设备选择、配置校验和执行行为。其他模型、部署服务、评测工具与外部数据子模块均不纳入本轮适配。

| 里程碑 | 5B 路径 | 完成证据 |
| --- | --- | --- |
| M1 · P0–P3 | 153f 预编码，Stage0.5 FM 81f / 153f | 预编码产物可读，在线和预编码训练、推理、连续保存及同后端恢复通过 |
| M2 · P4 | Stage1 TF-FM / TF-AnyFlow v1.5，Stage2 SGF | 分段掩码与梯度等价，训练内验证、KV 缓存与无缓存路径、固定长度和相机长度推理分别验证 |
| 交付 · P5 | M1 和 M2 | 按阶段提供 CUDA 回归与 NPU 真机记录、复现命令、限制和排障说明 |

## 对照示例后的决策

先读 `$REF/NPU适配总结.md`，再看下表所列源码。基线对比中，两边共有的 Python 文件仅 `wan/utils/cam_utils.py` 有末尾换行差异，GPU 目录另有 `export_dcp_expert.py`。直接看目录 diff 会漏掉两边共有的设备适配。

| 示例位置（相对 `$REF/npu/`） | 在 SolarWM 的用法 |
| --- | --- |
| `wan/utils/accel.py`、`wan/distributed/util.py`、`wan/commons/parallel_states.py` | 借鉴统一设备和通信后端选择。保留 Solar 的延迟导入、Topology 和已有进程组，无需新增 DeviceMesh。 |
| `wan/modules/attention.py`、`wan/modules/moba_attention.py` | 复用等长 BSND、变长 TND 的思路。单独实现 Solar 的块可见性、查询补齐和缩放，见 P2、P4。 |
| `wan/__init__.py`、`wan/modules/model_ar.py`、`wan/modules/t5.py`、`wan/modules/vae2_1.py` | 在具体调用点选择编译、精度、构建与 AMP 路径。禁止全局替换 `torch.compile`、`torch.cuda` 或导入全局 CUDA 重定向补丁。 |
| `train_stage2_ar_dual_pcm.sh`、`infer_stage2_ar_pcm.sh` 与 GPU 同名文件 | 提取 CANN、可见卡、端口与内存参数。沿用 Solar 的配置和 torchrun 命令。不要复制内网源、模型路径、steprpc、启动时装包、杀进程和强制释放端口的命令。 |

本基线未找到 `torch.distributed.checkpoint` 的直接调用，也未找到对应的 5D replicate padding 热点。Wan 自行收集 FSDP 状态并通过事务写入 `model.pt`。先测连续保存、恢复后再保存和 VAE 边界帧。只有在目标版本复现相应故障并定位调用栈后，才添加局部同步拷贝或切片拼接替代，附版本条件和回归用例。不要安装示例的私有 DCP 补丁。

## P0 · 固定基线和依赖边界

- [ ] 阅读 `docs/solar_wm/architecture.md`、`docs/solar_wm/environments.md`、[5B 使用指南](../solar_wm/backends/wan22-ti2v-5b.md)、`pyproject.toml`、`.github/workflows/ci.yml`。以仓库发布测试的 Wan GPU 环境（Python 3.10、Torch 2.5.1、CUDA 12.4）为对照。
- [ ] **先确定 NPU 环境，再改依赖约束。** 记录设备型号、卡数、CPU 架构、驱动、CANN、Python、Torch 和 torch_npu 组合。核对 5B 所需的 Diffusers、Transformers、PEFT、decord 等包在目标镜像上的安装、导入和最小算子结果。缺少目标镜像时标记待核实，示例仓库的版本记录不能代替实测。
- [ ] 在改动前跑 P5 的轻量检查和可用的 GPU 基线，保存测试失败清单、样本 ID、输入张量、首步 loss、梯度范数和推理摘要。固定参考输入，避免依赖跨设备同种子产生相同随机数。
- [ ] 检索 5B 入口及其共享调用链，包括模块导入、默认参数、配置校验、故障处理和脚本。给结果分类为需迁移、保留的 CUDA 专用分支、CPU 数据计算和兼容字段。完成后重跑，逐项解释仍可从 NPU 触达的命中。

```bash
cd /home/kinnari/repos/SolarWM-npu
REF=/home/kinnari/repos/gpu2npu
diff -qr -x .idea -x .DS_Store -x __pycache__ "$REF/gpu" "$REF/npu" || test "$?" -eq 1
rg -ni 'cuda|nccl|cudnn|flash[_-]attn|triton|flex_attention|torch\.compile|SDPBackend|float64|complex128|\.double\(|device_id=|pin_memory|non_blocking|autocast|torch\.Generator' \
  solar/cli.py solar/backends/wan22 solar/{runtime,training,inference,preencode,data,checkpoint,config} \
  configs/solar_wm/wan22_ti2v_5b pyproject.toml -g '*.{py,toml,yaml,json}'
```

- [ ] 保留 `pyproject.toml` 的 `wan` GPU extra 和构建配置，提供不依赖 FlashAttention 的 `wan-npu` 或等价独立清单。核对 `train` 与 Wan 依赖的直接和传递约束。先准备匹配的 Torch / torch_npu / CANN，再装业务包，避免替换已验证的 Torch。保持其他 extras 不变。
- [ ] 在无 torch_npu 的 CUDA 环境、无 FlashAttention / CUDA Triton 的 NPU 环境各做安装检查、`python -m pip check`、导入和 `python -m solar environment probe`。保留基础安装仅用 NumPy / PyYAML 即可检查配置的能力。

## P1 · 统一设备选择、能力检测及通信

- [ ] 新增 `solar/runtime/accel.py`。模块顶层只依赖轻量库，运行时按需导入 Torch。建议提供 `resolve_accelerator()`，返回含 `kind`、`module`、`dist_backend`、`device(local_rank)`、`bind(local_rank)` 的对象。封装同步、清缓存、峰值统计、种子、生成器、RNG 读写与 AMP 能力。已有张量参与计算时按实际 `tensor.device` 分派，保留显式 CPU、meta 和 offload 语义。
- [ ] 5B 任务和环境探测使用新环境变量 `SOLAR_ACCELERATOR=auto|cuda|npu|cpu`，默认 `auto` 先 CUDA，再 NPU，最后 CPU 供轻量检查。显式选择不可用时报告原因，禁止重任务静默退回 CPU。显式 CUDA 不主动导入 torch_npu。探测 NPU 时先按需导入 `torch_npu` 注册后端，区分缺包、二进制加载失败、无卡和卡号越界。避免依赖示例的 Torch 私有探测函数。
- [ ] 接入 `solar/runtime/images.py`、`randomness.py`、`solar/cli.py`。保留 probe 旧键，增补请求与实际设备、可见卡数、torch_npu 版本、通信后端和可诊断错误。5B 任务在导入模型前确定策略，写入独立运行记录或兼容扩展 manifest，记录生效的 attention、AMP、编译策略。不要把本机探测结果混入 `config resolve` 或无故改变配置摘要。保留原模型初始化、DP 随机流和 SP 同种子的约定，cuDNN 标志仅 CUDA 使用。
- [ ] 统一在首个设备分配和 `init_process_group` 前按 `LOCAL_RANK` 绑卡，核对 `LOCAL_WORLD_SIZE`、可见卡和已初始化组。5B 默认数据组与实际创建的 DP / FSDP 子组按 CUDA→NCCL、NPU→HCCL 选择。维持所有 rank 建组顺序及调用方对组的所有权，异常时只销毁自己创建的组。保留 `solar/runtime/distributed.py::DataReadiness` 的 CPU/Gloo 组。实测对象通信、错误广播，必要时用所有 rank 一致创建的 Gloo 控制组。
- [ ] 在 Wan `runtime/sequence_parallel.py` 增加幂等的 `reset_sequence_parallel_state()`，恢复空 `_SPState`，清除组引用和缓存的序列长度。由拥有该次初始化的代码在 `cleanup_torchrun()` 的 `finally` 和部分初始化失败时调用。调用方托管的组与仍在使用的状态由调用方清理。测试同一进程两轮初始化、通信、销毁及失败后重试，确保不复用失效组。
- [ ] 在 `accel.py` 集中定义主机与设备之间的拷贝策略，保留各调用点现有的同步或 `non_blocking=True` 选择。异步 D2H 在 CPU 读取或序列化前必须等待完成，H2D 在拷贝完成前不能复用源缓冲区。若特定版本复现异常，提供只影响相关 NPU 路径的同步开关并记录启用条件，不全局关闭异步拷贝。
- [ ] 统一使用明确的带索引 `torch.device`，检查 `.to(local_rank)`、FSDP `device_id`、临时长度/状态张量。按 5B 当前 SP1 配方，用双进程小模型验证 DP / FSDP 的 all-reduce、all-gather、广播、reduce-scatter 和反向。多卡验证保持 `sequence_parallel_size=1`，无需为本轮引入序列拆分或不等长 all-to-all。

**验收**　在 `tests/runtime/test_accel.py` 新增模拟设备和子进程导入测试。覆盖无 Torch、仅 CPU、仅 CUDA、仅 NPU、两者都可用、NPU 装坏、非法值、rank 越界及绑定先后顺序。确认 GPU 无需安装 torch_npu，基础 CLI 不触发模型加载，NPU 不调用 CUDA 专属功能。

## P2 · 实现可复用的 NPU 注意力

- [ ] 在 `solar/runtime/attention.py` 提供延迟加载的 NPU 原语和通用分段计算。由 Wan 5B 生成可见区间，核心模块不导入具体模型。接入 `solar/backends/wan22/runtime/modeling/attention.py` 的 `attention` 和 `flash_attention` 两个入口。后者在 `model.py` 被直接调用。NPU 分派必须早于 CUDA 断言、FA 可用性判断和 flatten。CUDA 保持 FA2 / FA3 选择及原有错误策略。
- [ ] 等长无掩码优先 BSND，张量为 `[B,S,N,D]`。对 Q/K/V 校验设备、头数、head_dim、dtype 并保证连续。调用示例的 `torch_npu.npu_fusion_attention`，`head_num=Q 的头数`、`scale=softmax_scale if softmax_scale is not None else D**-0.5`、`keep_prob=1-dropout_p`，普通无掩码用 `sparse_mode=0`，取首个返回值并恢复原 dtype。两种布局均需应用 `q_scale`，核实目标版本的签名、反向和约束。
- [ ] 变长按样本裁剪后拼成 TND，分别传入 Q 和 KV 的累积结束位置列表（不含起始 0）。按真实 Q 长度拆分、补回约定形状，明确 padding 输出，禁止对短 Q 直接 `unflatten(B,Lq)`。验证长度、空段、交叉注意力、非连续切片和不同头数。对无法保证的确定性、因果、窗口、任意 mask 或 head 组合，使用经过等价验证的实现或明确报错。禁止走当前忽略 padding 的 SDPA 诊断回退。
- [ ] 分块路径按可见键集合相同的连续查询行分组。合并重叠区间、去除空段，拼接该组全部可见 K/V 后做**一次 softmax**，按查询顺序还原。保留共享 K/V 梯度累加、原布局和缓存提交顺序。长序列禁止构造全长平方掩码。小规模测试可用显式 FP32 掩码作为独立参考。
- [ ] **先测反向峰值，再接入长序列训练。** 小序列用普通 autograd 作对照。长序列按段重建 K/V，避免把所有拼接副本保留到反向结束。仅保存原始 Q/K/V、区间及必要的反向元数据，采用自定义 `autograd.Function` 或逐段重算，重算边界须包含切片和拼接。对跨段共享的键值按原始区间将 `dK/dV` 累加到 FP32 缓冲区，最后一次转回输入 dtype。重算时保持 dropout 的 RNG 一致，不重复提交 KV 缓存。不得复用 CUDA 私有反向算子。
- [ ] 对固定长度增加重叠段数，再固定窗口增加序列长度，分别记录前向结束、反向峰值、保存张量大小和耗时。验证重复可见的 K/V 梯度与显式参考一致，检查没有跨段常驻的拼接副本。覆盖与模型级激活检查点组合的训练路径。

**验收**　新增 `tests/runtime/test_accel_attention.py`。用 fake op 检查参数、布局及分支，真机对比输出和 Q/K/V 梯度。至少覆盖 B=2、Q/K 长度不同、非连续视图、等长、短 K、短 Q、非默认缩放和非法模式。数值对比关闭 dropout，另测 dropout 参数传递。掩码和索引要求精确相等，数值阈值按 P5 记录。

## P3 · 打通 Wan 5B Stage0.5 和检查点

本节和 P4 的短路径相对 `solar/backends/wan22/`。

- [ ] 修改 `backend.py`、`contracts.py`、`runtime/readiness.py`。将 `require_cuda` 的内部调用迁到通用设备检查，保留已有对外调用兼容性。按动作检测依赖，preencode 不要求 DiT/FA，NPU transformer 检查实际可用的融合算子，GPU 仍执行原 FA 校验。保留资产、索引和权重检查。
- [ ] 将现有 CUDA 卡数校验迁移到统一设备检查，按所选后端的 `device_count() < LOCAL_WORLD_SIZE` 判定卡数不足。每个本地进程使用一张可见卡，不设固定上限，不用跨节点的 `WORLD_SIZE`。在绑卡和建组前报告设备类型、可见卡数和本地进程数。扩展 `tests/backends/wan22/test_readiness_dependency_policy.py`，在 CUDA 和 NPU 分别验证 16 进程仅可见 8 或 15 卡时失败，16 卡时通过，16 卡只启动 8 进程也通过。
- [ ] 处理历史配置中的 `train.ema.device: cuda`。对既有配方将其解析为当前加速设备上的 EMA，增加可移植的 `auto` 值并保留严格校验。设备只在执行时映射，不改写旧 YAML、checkpoint 身份或 FP32 分片策略。
- [ ] 改 `runtime/{distributed,sequence_parallel,preencode,inference,stage0p5}.py`。覆盖独立 preencode 进程组、训练内验证、清理和 RNG 指纹。保留可注入测试 provider 及已有 `CudaWan*` 导入名，可用别名兼容。在 `runtime/modeling/t5.py` 为 NPU 增加 CPU 构建后再迁移的路径，避开 `with torch.device(device)`。保留 VAE 的 meta 加载，替换 `vae.py` 的 CUDA AMP 与默认设备。检查 `runtime/components.py` 中在线和预编码两条路径。
- [ ] 对 `stage0p5.py`、`stage1.py`、`stage1_anyflow.py`、`stage2.py` 的相机、像素、latent 和文本输入验证 H2D。对预编码输出、验证回传和 checkpoint 落盘验证 D2H。覆盖普通与受支持的 pinned 内存、连续保存两次及恢复后再保存。逐项比较同步与异步数据、形状、dtype 和恢复结果，若采用 P1 局部回退，补充触发与不触发条件的测试。
- [ ] 在 `runtime/modeling/{model,causal_model,camera_prope}.py` 检查位置编码、复数乘法和频率缓存。NPU 采用 FP32 / 经验证的 complex64，必要时用实部、虚部旋转。处理 CPU 创建后再搬运的 `self.freqs`，避免先拷入 complex128。审核 `anyflow.py`、`runtime/{components,camera,inference}.py` 中设备侧 double、调度表和统计。要求高精度的小表可在 CPU 生成后转换。保留 GPU 原精度和导出相机轨迹的 NumPy float64。
- [ ] 为以下状态增加可校验的设备类型和版本，沿用每个 raw rank 的 CPU 字节张量、安全反序列化及原子提交。兼容历史 CUDA 键读取，旧 CUDA checkpoint 在 CUDA 上能原样恢复。禁止把 CUDA RNG 字节写给 NPU。跨设备按已有权重初始化或推理入口加载，完整恢复仅允许后端与既有训练契约兼容的状态，失败时各 rank 一致退出并说明可选路径。

| 位置 | 历史 RNG 字段与特例 |
| --- | --- |
| Wan `runtime/checkpoint.py` | `rank_runtime_state` 内的 `torch_cuda_rng`，连同 reader、Python、NumPy、Torch CPU 一起恢复 |
| Wan `runtime/stage2.py` | `rng_state_by_rank` 内的 `torch_cuda`，保留 `critic.pt`、角色与进度检查，恢复入口是 `runtime.resume_from` |

**验收**　跑 `tests/backends/wan22/`、`tests/checkpoint/`、`tests/security/`。真机用 153f preencode 验证分片、索引、元数据和可读性，81f 在线推理及训练按 P5 跑。153f 训练按配置提供兼容的预编码数据与初始权重，不把 153f 的输出直接当成 81f 数据。校验 live / EMA、优化器、调度器、下一批样本和 RNG。

## P4 · Wan 5B Stage1 分块因果与 Stage2 SGF

- [ ] **保留配置校验，按设备选择实现。** 保留 `contracts.py::_validate_stage` 对 Stage1 训练和 `sgf.py::validate_stage2_contract` 对 Stage2 训练的 `runtime.compile_flex: true` 要求。保持既有 YAML、推理配方及无设备 `config resolve` 行为。禁止通过把 NPU 配方改成 `false` 绕过编译。
- [ ] 在 `solar/cli.py::_run_backend`、`runtime/stage2.py::build_stage2_runtime` 和 `runtime/modeling/causal_model.py` 复用同一设备策略。CUDA 保留 CLI 按配方设置 `SOLARWM_COMPILE_FLEX`、Stage2 训练要求该变量为真以及 Flex 编译的行为。NPU 不要求此环境变量，即使继承了 `1` 也不导入或编译 Flex，改为检查 P2 分段实现是否就绪。运行记录区分配方值和实际 attention / 编译状态。延迟创建并按设备和策略隔离缓存，防止直接导入、同进程多次运行时沿用旧设置。
- [ ] 从 `build_teacher_forcing_block_mask` 的 `iter_q_segments` 和 `build_inference_window_block_mask` 的 `_iter_single_sequence_segments` 提取共享可见区间。CUDA 仍构建 BlockMask，NPU 在 Flex 可用性断言前分派至 P2。普通和相机分支均保留 RoPE、PRoPE 及逆变换。维持现有 128 对齐长度，仅对有效行做分段注意力，禁止有效 Q 看到 padding K/V。对仅自见的 padding 行直接回填对应 V（当前无 dropout），在 `apply_fn_o` 和 SP 交换前恢复原 padded 序列长度及各自的头维布局，沿用模型末尾的裁剪。测试恰好对齐、差一行和多行补齐的形状、有效行输出及梯度。
- [ ] TF 的 clean 块无 sink 时看到截至自身的 clean 前缀，有 sink 时按现有窗口并集。noisy 块 i 只能看允许的更早 clean 块及自身 noisy 块，绝不能看到 clean i。无缓存推理按块看历史和当前块。已有 KV-cache 路径继续按缓存可见范围计算。覆盖 `runtime/{stage1,stage1_anyflow,stage2,inference}.py` 的种子、AMP、验证和独立推理。
- [ ] 保持 `contracts.py` 的 5B SP1 / HYBRID_SHARD 约束。多卡时验证每个逻辑 DP rank 的样本、随机流和分片一致性，不将示例的 SP8 参数移入现有配方。
- [ ] Stage1 分别验证 TF-FM 和 TF-AnyFlow v1.5 训练，独立推理使用现有 AnyFlow 配方。Stage2 按原配方使用 Stage1 AnyFlow 初始化 student，Stage0.5 初始化 teacher 与 critic。覆盖仅更新 critic 及同时更新 student 的外层步骤，并验证成对保存和恢复。

### 显存预算与降峰顺序（P3 训练也适用）

1. 按目标卡容量预估权重、优化器、梯度、EMA、激活和通信缓冲区。优先在已分配的多卡上开启 `train.fsdp.activation_checkpointing=true`，在目标昇腾节点上验证单机 16 卡。按 rank 记录加载、首个前反向、首次 AdamW 更新、验证和保存的峰值。当前 Wan `wrap_transformer_fsdp` 单卡会提前返回，跳过 FSDP 和该函数内的激活检查点。若要支持单卡激活重算，先补单卡分支和实际包装测试。
2. 先确认瓶颈来自常驻权重还是激活。Stage2 仅 student 和 critic 走 FSDP，teacher、文本编码器和 VAE 常驻设备。若常驻内存过高，增加默认关闭的显式冻结组件 CPU offload 配置，按角色在使用前搬入、计算结束且无待用张量后移出。覆盖 5B 各训练阶段的冻结文本编码器、VAE 及 Stage2 的 teacher。验证数值、设备一致性、主机内存、传输开销及验证后恢复。若激活主导，优先检查 P2 重算和分片。
3. 维持 `global_batch_size = (world_size / SP) × micro_batch_size × grad_accum`。5B 当前训练配方的微批量为 1，此时单独增加 `grad_accum` 无法降低单次前反向峰值。仅在调整并行度或微批量后用它匹配有效 batch，并遵守 5B 配方校验。

**冻结组件 offload 的配置与恢复兼容性**

- [ ] 若实现该策略，使用可选布尔值 `runtime.offload_frozen_components`。缺省时在运行代码中用 `.get("offload_frozen_components", False)` 读取。校验只检查显式给出的值是否为布尔类型，无需探测硬件。不要修改已有 YAML，也不要向解析结果补写默认值。仅改变冻结组件的驻留位置，保持实际计算设备、dtype、权重、RNG 和计算顺序不变。在运行记录中注明生效策略。
- [ ] 不把该开关加入 `runtime/checkpoint.py::checkpoint_contract` 或 `runtime/stage2.py::stage2_checkpoint_contract`，保留原有 `assert_resume_compatible` 严格比较。与已纳入契约的 `train.fsdp.activation_checkpointing` 区分。若未来改变计算语义，需单独评估恢复兼容性。
- [ ] 无加速卡回归分三组。未指定开关时，旧 YAML 的 `config resolve` 内容、`source_digest` 和 `resolved_digest` 与改造前一致。用 `--set runtime.offload_frozen_components=true` 或显式 `false` 时，原文件摘要不变，解析摘要应反映新增字段，勿从摘要计算中排除它。缺省、显式关闭和开启三种情况下，两套 checkpoint 契约各自应完全一致。另测同后端切换开关的完整恢复，确认下一步样本、RNG 和数值符合 P5。

**验收**　扩展 `test_configs.py`、`test_stage1.py`、`test_stage1_anyflow_runtime.py`、`test_stage2_runtime.py`、`test_sgf.py`。测试两阶段训练配方缺失或关闭编译标志仍被拒绝，CUDA Stage2 直接调用缺少环境变量仍报错，NPU 在变量缺失或残留时均能进入分段路径。小序列逐行对比可见矩阵、前向和反向。扰动禁止访问的 clean / 未来块，目标输出必须不变。覆盖 sink 重叠、首末块、无历史、长窗口、KV 更新与截断、Stage2 多角色和恢复。

## P5 · 可执行验证和交付

### 1. CPU 与原有 GPU 回归

在仓库根目录运行。以下第一段仅需基础依赖。检查 5B 的 11 份示例（预编码 1 份、训练 5 份、推理 5 份），并在改造前后对照解析结果。

```bash
set -euo pipefail
python -m solar --help
python -m solar config routes | grep wan22_ti2v_5b
python -m solar environment probe
for config in configs/solar_wm/wan22_ti2v_5b/*.yaml; do
  python -m solar config resolve --config "$config" >/dev/null
done
```

在开发环境中运行下列 Wan 和公共模块回归检查，再在 Wan GPU 环境复跑 5B 真机用例。共享模块的回归检查只用于确保已有行为不变。严格标记模式下新增 pytest marker 需在 `pyproject.toml` 注册。

```bash
targets=(solar/cli.py solar/backends/wan22 solar/{runtime,training,inference,preencode,data,checkpoint,config}
         tests/backends/wan22 tests/{core,runtime,training,inference,preencode,data,checkpoint,security})
if [[ -f tools/accelerator_smoke.py ]]; then targets+=(tools/accelerator_smoke.py); fi
ruff check "${targets[@]}"
ruff format --check "${targets[@]}"
python -m pytest -q tests/backends/wan22 tests/{core,runtime,training,inference,preencode,data,checkpoint,security}
python -m build
git diff --check
```

### 2. 真机冒烟模板

按 `docs/solar_wm/environments.md` 和 P0 准备对应环境。NPU 启动前加载目标机器的 CANN 环境，若已由镜像初始化则直接使用。按实际分配设置 `ASCEND_RT_VISIBLE_DEVICES` 或 `CUDA_VISIBLE_DEVICES`，不要覆盖调度器分配。按实测再启用 `PYTORCH_NPU_ALLOC_CONF`，网络参数如 `HCCL_RDMA_TC` 由集群决定。

**并发任务的端口选择**

- 下方两个单机模板均使用 `torchrun --standalone`。按 [PyTorch 2.5.1 启动器源码](https://github.com/pytorch/pytorch/blob/v2.5.1/torch/distributed/run.py#L825-L828)，它设置 `c10d`、`localhost:0` 和唯一任务 ID，自动分配空闲端口。同机并发可保留原命令。`--master-port` 的默认值 `29500` 适用于静态 rendezvous，叠加在 `--standalone` 上不会指定端口，显式 `--rdzv-endpoint` 也会被覆盖。
- 若调度器要求固定端口，在对应命令中**替换** `--standalone` 为 `--nnodes=1 --rdzv-backend=c10d --rdzv-endpoint="localhost:${RDZV_PORT:?}" --rdzv-id="${JOB_ID:?}"`，每个并发任务使用独立、已分配的端口和任务 ID。多机使用所有节点可达的地址及集群分配的参数。NPU 的 HCCL 通信端口独立于 rendezvous，仍需按集群要求为并发作业隔离 `HCCL_IF_BASE_PORT` 及其端口范围。

先新增 `tools/accelerator_smoke.py`，由 torchrun 每进程绑定一张卡。验证设备和通信后端、带梯度的 BSND/TND、分段注意力、SP1 下的小模型多卡 FSDP 更新、对象通信和清理。每个 rank 输出实际设备和结果，缺少要求的硬件时以非零退出。此脚本是拟新增的测试入口。

```bash
# 在已初始化的环境中分别用 npu 和 cuda 跑。双卡测试要求分配两张可见卡。
export SOLAR_ACCELERATOR=npu
torchrun --standalone --nproc-per-node=2 -m tools.accelerator_smoke
```

以下为 Bash 示例。预先设置 `SOLAR_MODEL_ROOT`、`SOLAR_DATA_ROOT` 和可写的 `SOLAR_OUTPUT_ROOT` 为绝对路径，分别指向模型集合、包含 recipes 的原始数据根目录和输出根目录。模型目录名沿用 Wan 5B 指南。先在同一个 Shell 加载公共函数，每次测试创建新输出位置。之后可单独运行推理、训练或预编码。

```bash
set -euo pipefail
: "${SOLAR_ACCELERATOR:?choose cuda or npu}" "${SOLAR_MODEL_ROOT:?}" "${SOLAR_DATA_ROOT:?}" "${SOLAR_OUTPUT_ROOT:?}"
mkdir -p "$SOLAR_OUTPUT_ROOT"
OUT="$(mktemp -d "$SOLAR_OUTPUT_ROOT/wan5-${SOLAR_ACCELERATOR}-XXXXXX")"
CFG=configs/solar_wm/wan22_ti2v_5b
common=(--set "model.base_path=$SOLAR_MODEL_ROOT/SolarWM-5B-base"
        --set "data.index_root=$SOLAR_DATA_ROOT" --set "data.transport.root=$SOLAR_DATA_ROOT"
        --set validation.sample_count=1)
wan_run() {
  local count="$1" action="$2"
  shift 2
  [[ "$count" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid process count: $count" >&2; return 2; }
  python -m solar config resolve "$@" >/dev/null
  torchrun --standalone --nproc-per-node="$count" -m solar "$action" "$@"
}
```

**81f 推理**　按可见卡数和容量指定 `INFER_NPROC`，若沿用训练卡数则设置 `NPROC`。以下 5B 示例均为 SP1、微批量 1、累积 1。

```bash
I="${INFER_NPROC:-${NPROC:?set INFER_NPROC or NPROC}}"
wan_run "$I" infer --config "$CFG/infer_stage0p5_fm_81f.yaml" "${common[@]}" \
  --set "distributed.world_size=$I" --set "train.global_batch_size=$I" \
  --set "checkpoint.path=$SOLAR_MODEL_ROOT/SolarWM-5B-bid-stage0p5-81f" \
  --set "runtime.output_dir=$OUT/infer"
```

**81f 训练和恢复**　显式设置 `NPROC`。在单机分配并可见 16 张昇腾卡时使用 `export NPROC=16`，先将上方双卡冒烟命令改为 `--nproc-per-node=16` 复测，确认本地 rank 0–15 各绑定一张不同的卡。仅获部分卡时按实际分配设置进程数。先按 P4 评估设备和主机内存，并确认磁盘可容纳五份完整检查点。单卡不分片，基线也不执行下方的激活检查点开关，不能仅凭开关推断可以容纳训练。连续和恢复两次运行须保持拓扑与激活检查点配置一致，后者已写入 `checkpoint_contract`。

```bash
N="${NPROC:?set NPROC to the allocated training device count}"
if [[ "$N" == 1 ]]; then
  echo 'Single-card Wan skips FSDP and the baseline activation checkpoint wrapper.' >&2
fi
train_args=(--config "$CFG/train_stage0p5_fm_81f.yaml" "${common[@]}"
            --set "distributed.world_size=$N" --set "train.global_batch_size=$N"
            --set train.fsdp.activation_checkpointing=true
            --set runtime.max_steps_override=3 --set runtime.save_every=1
            --set runtime.validate_every=0)
wan_run "$N" train "${train_args[@]}" --set "runtime.output_dir=$OUT/continuous"
wan_run "$N" train "${train_args[@]}" --set "runtime.output_dir=$OUT/resume" \
  --set checkpoint.mode=full_resume --set checkpoint.resume_step=1 \
  --set "checkpoint.path=$OUT/continuous/checkpoint_model_000001" \
  --set checkpoint.source_contract.stage=stage0p5 \
  --set checkpoint.source_contract.objective=flow_matching \
  --set checkpoint.source_contract.camera_translation_transform=linear
```

**153f 预编码**　`WAN_WINDOW_INDEX` 为真实固定窗口索引文件绝对路径。预编码按 `row.ordinal % world_size` 分配，任一 rank 没有样本都会失败。小样本单独默认 `PREENCODE_NPROC=1`，多卡时有效索引行数必须至少为预编码进程数。下方检查只验证索引与行数，实际视频和窗口内容仍需真机验证。物理分片和逻辑索引目录必须尚未创建且互不嵌套。

```bash
: "${WAN_WINDOW_INDEX:?provide the 153f window index}"
P="${PREENCODE_NPROC:-1}"
python - "$WAN_WINDOW_INDEX" "$P" <<'PY'
import sys
from solar.data.index import read_index

rows = len(read_index(sys.argv[1]))
workers = int(sys.argv[2])
if not 1 <= workers <= rows:
    raise SystemExit(f"PREENCODE_NPROC must be in [1, {rows}], got {workers}")
PY
wan_run "$P" preencode --config "$CFG/preencode_153f.yaml" \
  --set "model.base_path=$SOLAR_MODEL_ROOT/SolarWM-5B-base" \
  --set "data.transport.root=$SOLAR_DATA_ROOT" \
  --set "data.index_root=$(dirname "$WAN_WINDOW_INDEX")" \
  --set "data.index=$(basename "$WAN_WINDOW_INDEX")" \
  --set "preencode.output_root=$OUT/latents" \
  --set "preencode.logical_output_root=$OUT/latent-index" \
  --set "runtime.output_dir=$OUT/preencode"
```

**其余 5B 配方的验收**　按 [5B 使用指南](../solar_wm/backends/wan22-ti2v-5b.md) 和 `$CFG` 下对应 YAML 补齐命令，逐项运行 `config resolve` 后再启动。不要把上面 Stage0.5 的三步训练参数、初始化方式和恢复参数直接套到其他阶段。

| 路径 | 验收要点 |
| --- | --- |
| Stage0.5 153f | 用匹配的 latent 索引和 81f 初始权重训练，检查 153f 推理及帧数。需要在线验证时另备原始视频。 |
| Stage1 81f | 两份训练配方按各自的 `checkpoint.source_contract` 加载 EMA。对 AnyFlow 另测 `infer_stage1_tf_anyflow_v1_5_81f.yaml`。 |
| Stage2 81f | 按三角色配方初始化。当前 `critic_updates_per_student=5`，从零开始至少跑 6 个外层步骤（`runtime.max_steps_override=6`）才能覆盖首次 student 更新。检查两套优化器和 `runtime.resume_from` 恢复。 |
| Stage2 推理 | 分别验证 `infer_stage2_sgf_81f.yaml` 和 `infer_stage2_sgf_camera_length.yaml`。后者按配方单卡运行，指定唯一的 `inference.run_id`，检查相机轨迹、视频帧数及发布完成标记。 |

### 3. 判定与交接

- [ ] 检查 `resolved-config.json`、`launch-manifest.json`、`run-result.json`、各 rank 的 events、已提交检查点及实际视频/潜变量。比较连续与恢复执行的第 2、3 步，要求样本、进度、同设备 RNG 和调度器状态一致，loss、梯度、参数和 EMA 在已记录的误差内。测试缺失 rank、损坏 RNG、跨后端完整恢复和无效资产均能明确失败且无挂起。
- [ ] **按实际计算精度验收。** 对同一组小输入，分别比较输出与输入梯度。半精度路径先将输入量化到实际内核 dtype，再用这些值转 FP32 计算显式参考。记录输入、内核和输出 dtype、最大绝对误差及相对 L2 误差。下表为起始阈值，超限先定位原因，不直接放宽。

| 待测路径 | `rtol` | `atol` | 验收口径 |
| --- | --- | --- | --- |
| 实际按 FP32 执行的 RoPE、PRoPE、Norm、稳定裁剪和调度表等 | `1e-4` | `1e-5` | 对照 FP32 参考，仅适用于原生 FP32 路径 |
| FP16 融合注意力（BSND、TND、分段） | `1e-2` | `1e-2` | 对照显式 FP32 注意力，关闭 dropout |
| BF16 融合注意力（BSND、TND、分段） | `3e-2` | `3e-2` | 同上，包含共享 K/V 的梯度 |

- [ ] 外层输入为 FP32、内部转 FP16/BF16 的注意力，单独断言输出恢复为 FP32，误差按内部半精度对应行判定。掩码、索引与布局单独作精确检查。完整模型检查有限值、形状、帧数、相机对应关系、首步输出和梯度变化。记录连续多次调用后的主机内存和设备峰值，留意 TND 工作区增长。
- [ ] 在 `docs/npu/` 补运行指南和实测矩阵，从 `docs/solar_wm/environments.md` 链入。每行记录 5B 配方、动作/阶段、后端、卡数、SP、依赖版本、测试命令、结果、日志位置和阻塞原因。结果区分通过、失败、未验证、仅 GPU 支持。报告跳过数量及原因，不提交模型、数据、凭据或大日志。
- [ ] 最后核对变更文件和残余 CUDA 命中，列出没有实测的组合、第三方限制和回退方式。回退优先显式选择 `SOLAR_ACCELERATOR=cuda` 与原 GPU 环境，公共路径回归按阶段隔离修复。仅在对应真机和 GPU 回归证据齐全后，将该里程碑标记为完成。
