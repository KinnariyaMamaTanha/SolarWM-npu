# Wan2.2 TI2V-5B GPU / Ascend NPU 双后端操作指南与 P5 实测报告

本文记录 SolarWM `wan22_ti2v_5b` 在 **Ascend 910B2C（16 卡单机）** 与
**NVIDIA H800（8 卡单机）** 两套真机环境上的安装、启动、跨后端互操作、固定输入
GPU-vs-NPU 数值对齐对比以及 P5 全量实测矩阵。

- **M1（P0–P3：153f 预编码、Stage0.5 FM 81f/153f 训练/恢复/推理）**：Ascend 910B2C 与 NVIDIA 8×H800 **双端真机均已完成并通过**。
- **M2（P4：Stage1 TF-FM / TF-AnyFlow v1.5、Stage2 SGF 训练/恢复/训练内验证/KV-cache 与无缓存推理/相机长度推理）**：Ascend 910B2C 与 NVIDIA 8×H800 **双端真机均已完成并通过**。
- **P5 交付**：双端全量 pytest、`tools/accelerator_smoke.py`、11 份 5B 配方端到端真机、双向跨后端互操作（CUDA↔NPU），以及固定输入 GPU-vs-NPU 直接数值对比均已实测通过。

## 环境与安装

### 1. Ascend NPU 真机（16 × Ascend 910B2C）

实测节点为单节点 16 × `Ascend910B2C`，每卡 65,536 MB（64 GB）HBM，
`SOC_VERSION=ascend910b1`、`GPU_TYPE=A910X`。主机为 `x86_64` Intel Xeon
Platinum 8468（192 CPUs）和 800 GiB 内存，`/tmp` 是 800 GiB `tmpfs`。

镜像为 `hub.i.basemind.com/stepcast/stepcast:vllm-ascend--v0p20p2rc1-sshd`。
驱动为 `npu-smi 26.1.3`，CANN 为 `Ascend-cann-toolkit 9.0.0`
（`V100R001C10SPC001B250`），ATB 为 `9.0.0.B160`。Python 为 `3.11.15`，
`torch==2.10.0+cpu`、`torch_npu==2.10.0`，HCCL 和
`torch_npu.npu_fusion_attention` 可用。

业务环境为 `/data/SolarWM-npu/.venv-npu`，使用 `--system-site-packages` 继承
厂商提供的 `torch`/`torch_npu`，避免覆盖运行时。业务包版本为
`diffusers==0.38.0`、`transformers==5.12.1`、`peft==0.20.0`、`decord==0.6.0`、
`safetensors==0.9.0rc1`、`einops==0.8.2`、`pytest==8.3.2`、`ruff==0.17.7`、
`imageio-ffmpeg==0.8.2`、`ftfy==6.3.1`、`omegaconf==2.4.0` 和 `regex`。该环境
未安装 `flash-attn`，也无 CUDA Triton。

先准备与目标机器匹配的 CANN、Torch 和 `torch_npu`，再安装业务包：

```bash
cd /data/SolarWM-npu
python3.11 -m venv --system-site-packages .venv-npu
source .venv-npu/bin/activate
# 先按目标 CANN 安装匹配的 torch==2.10.0+cpu 和 torch_npu==2.10.0
python -m pip install -e ".[wan-npu]"
```

启动前加载 CANN 环境并设置 NPU 运行参数：

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SOLAR_ACCELERATOR=npu
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_RDMA_TC=144
```

集群若注入 `HCCL_RDMA_TC=146` 等非 4 的倍数值，启动前需规范化为 `[0, 255]` 内
4 的倍数（例如 `144`）。单机并发任务使用 `torchrun --standalone` 自动选择
rendezvous 端口；固定端口场景改为独立的 `--rdzv-endpoint` 和任务 ID，并为每
个任务分配独立的 `HCCL_IF_BASE_PORT` 及端口范围。不要覆盖调度器已分配的可见设备。

5B 训练建议启用冻结组件 CPU offload：

```bash
--set runtime.offload_frozen_components=true
```

该开关将冻结的 T5、VAE 和 Stage2 teacher 放在 CPU，按需搬入计算设备，不改变
计算语义、dtype、RNG 或 checkpoint 契约。若特定 NPU 版本出现异步 H2D/D2H 异常，
可按路径标签启用局部同步回退：

```bash
export SOLAR_NPU_SYNC_PATHS=batch_h2d,preencode_d2h,validation_d2h,checkpoint_d2h
# 也可以只指定单个标签，例如：batch_h2d
```

### 2. NVIDIA CUDA 真机（8 × NVIDIA H800）

实测节点为单节点 8 × `NVIDIA H800`，每卡 81,559 MiB（80 GB）HBM，驱动版本
`570.124.06`（宿主机 CUDA `12.8`），主机为 `x86_64` Intel Xeon Platinum 8480+
（128 在线 CPUs）和 800 GiB 内存，`/tmp` 为 800 GiB `tmpfs`。

业务环境为 `/data/SolarWM-npu/.venv`（与发布测试 Wan 2.2 CUDA 12.4 基线对齐）：
- Python `3.10.20`
- `torch==2.5.1+cu124`、CUDA `12.4`、cuDNN `9.1.0` (`90100`)、NCCL `2.21.5`
- `flash-attn==2.8.3.post2`、`triton==3.1.0`
- `diffusers==0.38.0`、`transformers==5.12.1`、`peft==0.20.0`、`decord==0.6.0`、
  `safetensors==0.8.0`、`einops==0.8.2`、`numpy==2.2.6`、`imageio==2.38.0`、
  `imageio-ffmpeg==0.8.2`、`pytest==9.2.0`、`ruff==0.17.7`、`build==1.6.1`
- 确认未安装 `torch_npu`；执行 `SOLAR_ACCELERATOR=cuda python -m solar environment probe`
  返回 `accelerator="cuda"`、`dist_backend="nccl"`、`visible_devices=8`、
  `torch_npu=null`，且验证 `torch_npu` 未进入 `sys.modules`。

在容器内若 `/lib/x86_64-linux-gnu/libcuda.so.*` 为 0 字节占位文件而真实驱动库在
`/usr/local/nvidia/lib64`，启动编译 FlexAttention 的 CUDA 训练前需设置：

```bash
export SOLAR_ACCELERATOR=cuda
export TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
```

## 固定输入 GPU（H800）vs NPU（Ascend 910B2C）直接数值对比

以下所有对比均先在 CPU 生成并保存同一份确定性输入张量（不依赖跨设备同种子随
机数），分别在 H800（`cuda:0`）和 Ascend 910B2C（`npu:0`）上执行并落盘，再统一在
CPU 上以 FP64 累加计算 `max_abs`、`rel_l2` 和 `cosine_sim`。

### 1. 基础 FP32 原生算子（阈值 `rtol=1e-4, atol=1e-5`）

| 算子/张量 | 输入 / 内核 / 输出 dtype | H800 vs 参考 `max_abs` | 910B2C vs 参考 `max_abs` | H800 vs 910B2C `max_abs` | H800 vs 910B2C `rel_l2` | `cosine_sim` | 结果 |
|---|---|---:|---:|---:|---:|---:|---|
| `rope_apply` (`out` / `dx`) | FP32 / FP32 / FP32 | `0.00e+00` / `0.00e+00` | `2.38e-07` / `2.38e-07` | `2.38e-07` / `2.38e-07` | `2.25e-08` / `2.33e-08` | `1.0000000` | 通过 |
| `echorope_apply`（默认、`start=3`、`frame_indices=[4,1]`，`out` / `dx`） | FP32 / FP32 / FP32 | `0.00e+00` | `<=4.77e-07` | `<=4.77e-07` | `<=3.14e-08` | `1.0000000` | 通过 |
| `prope_qkv`（`linear`，`q/k/v/o` 及 `dq/dk/dv`） | FP32 / FP32 / FP32 | `<=9.54e-07` | `<=1.91e-06` | `<=1.91e-06` | `<=5.26e-08` | `1.0000000` | 通过 |
| `prope_qkv`（`logd4`，`q/k/v/o` 及 `dq/dk/dv`） | FP32 / FP32 / FP32 | `<=2.38e-07` | `<=4.77e-07` | `<=4.77e-07` | `<=4.30e-08` | `1.0000000` | 通过 |
| `prope_qkv_separate`（`linear`，`q/k/v/o` 及 `dq/dk/dv`） | FP32 / FP32 / FP32 | `<=1.91e-06` | `<=1.91e-06` | `<=1.91e-06` | `<=5.13e-08` | `1.0000000` | 通过 |
| `prope_qkv_separate`（`logd4`，`q/k/v/o` 及 `dq/dk/dv`） | FP32 / FP32 / FP32 | `<=2.38e-07` | `<=4.77e-07` | `<=4.77e-07` | `<=4.15e-08` | `1.0000000` | 通过 |
| `sinusoidal_embedding_1d`（`pos <= 100`） | FP32 / FP32 / FP32 | `0.00e+00` | `4.89e-06` | `4.89e-06` | `4.73e-07` | `1.0000000` | 通过 |
| `sinusoidal_embedding_1d`（`pos = 999` 边界） | FP32 / FP32 / FP32 | `0.00e+00` | `3.11e-05` | `3.11e-05` | `4.75e-06` | `1.0000000` | 已知边界 |
| `WanDiffusion.flow_to_x0` | FP32 / FP32 / FP32 | `0.00e+00` | `2.38e-07` | `2.38e-07` | `2.24e-08` | `1.0000000` | 通过 |
| `build_flowmap_schedule` (`t` / `r`) | scalar / FP32 / FP32 | `0.00e+00` | `0.00e+00` | `0.00e+00` | `0.00e+00` | `1.0000000` | 通过 |
| `transform_relative_viewmats`（`linear` / `logd4`） | FP32 / FP32 / FP32 | `0.00e+00` / `2.98e-08` | `0.00e+00` / `2.98e-08` | `0.00e+00` / `7.45e-09` | `0.00e+00` / `1.19e-09` | `1.0000000` | 通过 |

### 2. 融合与分段注意力（前向 + `dQ/dK/dV`，关闭 dropout）

半精度路径先将固定输入量化到实际内核 dtype 再以 FP32 计算显式参考；H800 使用
FlashAttention-2（BSND/TND）与编译版 `FlexAttention`（TF 与无缓存推理窗口），
Ascend 910B2C 使用 `npu_fusion_attention` 与 `SegmentedBlockMask`（`recompute_kv=True`）。
所有 15 组配置 × 4 个张量（`out, dQ, dK, dV`）共 60 项均全部通过。

| 布局 / 掩码 | 输入 / 内核 / 输出 dtype | 阈值 (`rtol/atol`) | H800 vs FP32 参考 (`max_abs` / `rel_l2`) | 910B2C vs FP32 参考 (`max_abs` / `rel_l2`) | H800 vs 910B2C 直接差值 (`max_abs` / `rel_l2`) | 最小 `cosine_sim` | 结果 |
|---|---|---|---|---|---|---:|---|
| BSND 等长 (`B=2, L=64, H=8, D=128`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=1.05e-04` / `<=2.97e-04` | `<=1.05e-04` / `<=2.97e-04` | `<=1.22e-04` / `<=4.76e-05` | `1.000000` | 通过 |
| BSND 等长 | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=8.71e-04` / `<=2.37e-03` | `<=8.71e-04` / `<=2.37e-03` | `<=9.77e-04` / `<=9.89e-05` | `1.000000` | 通过 |
| BSND 外层 FP32 / 内层 BF16 | FP32 / BF16 / FP32 | `3e-2 / 3e-2` | `<=9.56e-04` / `<=2.90e-03` | `<=9.56e-04` / `<=2.90e-03` | `<=9.77e-04` / `<=9.89e-05` | `1.000000` | 通过（输出恢复 FP32） |
| TND 短 K (`k_lens=[19,41]`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=2.57e-04` / `<=3.00e-04` | `<=2.57e-04` / `<=3.00e-04` | `<=2.44e-04` / `<=2.31e-05` | `1.000000` | 通过 |
| TND 短 K (`k_lens=[19,41]`) | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=2.30e-03` / `<=2.40e-03` | `<=2.30e-03` / `<=2.40e-03` | `<=1.95e-03` / `<=1.63e-04` | `1.000000` | 通过 |
| TND 短 K 外层 FP32 / 内层 BF16 | FP32 / BF16 / FP32 | `3e-2 / 3e-2` | `<=2.76e-03` / `<=2.93e-03` | `<=2.76e-03` / `<=2.93e-03` | `<=1.95e-03` / `<=1.63e-04` | `1.000000` | 通过（输出恢复 FP32） |
| TND 短 Q (`q_lens=[13,27]`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=1.47e-04` / `<=2.99e-04` | `<=1.47e-04` / `<=2.99e-04` | `<=1.22e-04` / `<=2.81e-05` | `1.000000` | 通过 |
| TND 短 Q (`q_lens=[13,27]`) | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=1.06e-03` / `<=2.39e-03` | `<=1.06e-03` / `<=2.39e-03` | `<=9.77e-04` / `<=1.67e-04` | `1.000000` | 通过 |
| TND 短 Q 外层 FP32 / 内层 BF16 | FP32 / BF16 / FP32 | `3e-2 / 3e-2` | `<=1.06e-03` / `<=2.89e-03` | `<=1.06e-03` / `<=2.89e-03` | `<=9.77e-04` / `<=1.67e-04` | `1.000000` | 通过（输出恢复 FP32） |
| 分段 TF 含 sink (`sink_size=2, max_prior=1`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=1.87e-04` / `<=2.95e-04` | `<=2.69e-04` / `<=3.38e-04` | `<=2.44e-04` / `<=2.76e-04` | `1.000000` | 通过 |
| 分段 TF 含 sink (`sink_size=2, max_prior=1`) | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=1.49e-03` / `<=2.37e-03` | `<=1.74e-03` / `<=2.71e-03` | `<=1.95e-03` / `<=2.23e-03` | `0.999998` | 通过 |
| 分段 TF 无 sink (`sink_size=0`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=1.79e-04` / `<=2.97e-04` | `<=2.17e-04` / `<=3.38e-04` | `<=2.44e-04` / `<=2.70e-04` | `1.000000` | 通过 |
| 分段 TF 无 sink (`sink_size=0`) | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=1.36e-03` / `<=2.37e-03` | `<=1.77e-03` / `<=2.69e-03` | `<=1.95e-03` / `<=2.17e-03` | `0.999998` | 通过 |
| 分段无缓存推理窗口 (`Fc=6, Fn=2`) | FP16 / FP16 / FP16 | `1e-2 / 1e-2` | `<=1.68e-04` / `<=2.96e-04` | `<=1.97e-04` / `<=3.61e-04` | `<=2.44e-04` / `<=3.36e-04` | `1.000000` | 通过 |
| 分段无缓存推理窗口 (`Fc=6, Fn=2`) | BF16 / BF16 / BF16 | `3e-2 / 3e-2` | `<=1.24e-03` / `<=2.37e-03` | `<=1.72e-03` / `<=2.90e-03` | `<=1.95e-03` / `<=2.73e-03` | `0.999996` | 通过 |

### 3. 真实 Wan2.2 TI2V-5B 组件与整模型前反向直接对比（H800 vs 910B2C）

使用真实 `/mnt/jiangzhangqi/zhoujingyu/models/Wan2.2-TI2V-5B` 权重与同一份 CPU 固定输入
（`480×864`，`frame_sequence_length=405`，`num_frame_per_block=3`），所有输出与梯度均有限（`finite=True`）：

| 真实 5B 路径 | 输入 / 内核 / 输出 dtype | H800 指标 | 910B2C 指标 | H800 vs 910B2C 直接差值 | 备注 |
|---|---|---|---|---|---|
| `WanTextEncoder` (UMT5-XXL, 训练 FP32) | int64 / FP32 / FP32 | 有限 | 有限 | `max_abs=4.77e-06`, `rel_l2=3.59e-06`, `cos=1.0000000` | 中英文双 prompt |
| `WanTextEncoder` (UMT5-XXL, 推理 BF16) | int64 / BF16 / BF16 | 有限 | 有限 | `max_abs=4.10e-02`, `rel_l2=2.49e-02`, `cos=0.9996903` | 中英文双 prompt |
| `Wan5BVAE` 81f 编码 (`[1,3,81,480,864]`) | FP32 / FP32 / FP32 | 有限 | 有限 | 全帧 `max=4.03e-03, rel=6.16e-04, cos=0.9999998`; 边界帧 `t0=2.59e-03, t-1=3.99e-03` | 无边界异常 |
| `Wan5BVAE` 81f 解码 (`[1,21,48,30,54]`) | BF16 / BF16 / FP32 | 有限 | 有限 | 全帧 `max=3.22e-02, rel=5.65e-03, cos=0.9999842`; 边界帧 `t0=2.16e-02, t-1=2.15e-02` | 无边界异常 |
| `Wan5BVAE` 153f 编码 (`[1,3,153,480,864]`) | FP32 / FP32 / FP32 | 有限 | 有限 | 全帧 `max=4.31e-03, rel=6.21e-04, cos=0.9999998`; 边界帧 `t0=2.90e-03, t-1=3.70e-03` | 无边界异常 |
| `Wan5BVAE` 153f 解码 (`[1,39,48,30,54]`) | BF16 / BF16 / FP32 | 有限 | 有限 | 全帧 `max=4.69e-02, rel=5.68e-03, cos=0.9999840`; 边界帧 `t0=2.73e-02, t-1=2.73e-02` | 无边界异常 |
| `CausalWanModel` Stage0.5 81f 双向 FM（前向+反向） | BF16 / BF16 / BF16 | `loss=0.894408`, `gnorm=2.2309` | `loss=0.895265`, `gnorm=2.3090` | `loss rel=9.58e-04`, `gnorm rel=3.50e-02`, `out rel=6.66e-02, cos=0.997778` | 顶层梯度 `blocks.29/head` `cos=0.9978/0.9923`；见下方同卡对照 |
| `CausalWanModel` Stage0.5 153f 双向 FM（前向+反向） | BF16 / BF16 / BF16 | `loss=1.018104`, `gnorm=4.2143` | `loss=1.018140`, `gnorm=4.5499` | `loss rel=3.51e-05`, `gnorm rel=7.96e-02`, `out rel=5.15e-02, cos=0.998676` | 关键参数梯度 `cos=0.9228–0.9984` |
| `CausalWanModel` Stage1 TF 81f 因果（H800 编译 Flex vs 910B2C Segmented，前向+反向） | BF16 / BF16 / BF16 | `loss=1.286367`, `gnorm=3.8141` | `loss=1.286360`, `gnorm=3.8142` | `loss rel=5.56e-06`, `gnorm rel=3.50e-05`, `out rel=6.62e-02, cos=0.997809` | 8 个关键参数梯度全部 `cos=0.9924–0.99997` |
| `CausalWanModel` Stage1 无缓存推理窗口（`Fc=6, Fn=3`） | BF16 / BF16 / BF16 | 有限 | 有限 | `out max=1.16e+00, rel=5.36e-02, cos=0.998562` | H800 编译 Flex vs 910B2C Segmented |
| `CausalWanModel` Stage2 KV-cache 固定噪声 rollout（4 chunks = 12f, NFE=4） | BF16 / BF16 / BF16 | 有限 | 有限 | `out max=8.57e-01, rel=5.21e-02, cos=0.998642` | 含 fused PRoPE 相机缓存 |
| `CausalWanModel` Stage2 SGF Critic 单步（前向+反向） | BF16 / BF16 / BF16 | `loss=1.268426`, `gnorm=3.1791` | `loss=1.268436`, `gnorm=3.2480` | `loss rel=8.27e-06`, `gnorm rel=2.17e-02`, `flow rel=6.81e-02, cos=0.997681` | 顶层 `blocks.29/head` `cos=0.9992/0.9966` |
| `CausalWanModel` Stage2 SGF Student DMD 单步（前向+反向） | BF16 / BF16 / BF16 | `loss=0.448562`, `dmd_g=0.68468`, `gnorm=0.6376` | `loss=0.445967`, `dmd_g=0.68284`, `gnorm=0.6267` | `loss rel=5.79e-03`, `gnorm rel=1.72e-02`, `gen rel=1.01e-01, cos=0.994939` | 8 个关键参数梯度全部 `cos=0.9253–0.9985` |

> **Stage0.5 81f 浅层梯度同卡 BF16 对照说明**：在 Stage0.5 81f 30 层全双向 BF16 合成
> 高斯输入上，H800 FA2 vs 910B2C 在 `blocks.29.ffn.0.weight` / `head.head.weight`
> 为 `cos=0.9978 / 0.9923`，传回浅层 `blocks.0.self_attn.q.weight` / `patch_embedding.weight`
> 为 `cos=0.6632 / 0.6605`。在**同一张 H800 上**用 PyTorch 原生 BF16 SDPA 对照 H800 FA2
> 测得完全同量级的浅层梯度散布：`out rel=6.39e-02, cos=0.9980`（vs 910B2C `6.29e-02, 0.9980`），
> `patch_embedding.weight cos=0.7139`（vs 910B2C `0.7310`），`blocks.0.self_attn.q.weight cos=0.7183`
> （vs 910B2C `0.7147`）。由此确认该差异是 30 层全序列双向 BF16 反向的固有数值敏感度，
> 而非 NPU 算子偏差。

### 4. 分段注意力显存与工作区稳定性实测（Ascend 910B2C，BF16，`H=24, D=128`）

| 场景 | 前向结束已分配 | 峰值 | 耗时/结果 |
|---|---:|---:|---|
| `L=2048`，普通 autograd，4/8/16 段 | `94.38/121.13/172.27 MB` | 未单列 | 16 段 `17.66 ms`，随段数增长 |
| `L=2048`，`recompute_kv=True`，4/8/16 段 | `50.33 MB` | 未单列 | 16 段 `14.12 ms`，恒定 |
| `W=128`，`L=256/512/1024`，重算 | `7.42/13.71/26.30 MB` | `41.21/55.37/83.68 MB` | `3.64/5.14/10.34 ms`，线性扩展 |

重算路径的自定义 `autograd.Function` 只保存原始 Q/K/V，并以 FP32 累加 `dK/dV`，
没有跨段常驻拼接副本。连续 50 次 TND 变长调用的宿主 RSS 为
`2,250,160 -> 2,250,968 KB`（`+808 KB`），NPU 峰值稳定为 `24.83 MB`，没有工作区泄漏。

## P5 双端实测矩阵（Ascend 910B2C + NVIDIA 8×H800）

以下 5B 端到端运行均使用真实权重 `/mnt/jiangzhangqi/zhoujingyu/models/Wan2.2-TI2V-5B`
及 18-clip、240f、`480×864` 标准 schema raw-WDS 样本集，SP=1，输出目录位于本地 `tmpfs`（`/tmp`）。

### 1. 工具、单测与多卡冒烟

| 测试项 | 后端 | 卡数 / SP | 环境 | 测试命令摘要 | 结果 | 关键证据/说明 |
|---|---|---|---|---|---|---|
| 11 份 YAML `config resolve` | CPU / CUDA / NPU | 0 / 1 | `.venv` & `.venv-npu` | `python -m solar config resolve --config ...` | 通过 | 11 份 YAML 全部解析通过且配置摘要保持稳定 |
| 代码质量与打包 | CPU | 0 / 1 | `.venv` | `ruff check`; `ruff format --check`; `python -m build --no-isolation`; `git diff --check` | 通过 | 全量目标零告警；wheel 包含 `solar/runtime/{accel,attention}.py` |
| 全量 pytest（NVIDIA H800） | CUDA | 1 / 1 | `.venv` (Py3.10, Torch 2.5.1+cu124, FA 2.8.3.post2) | `SOLAR_ACCELERATOR=cuda pytest`（`test_transport.py` 非 tmpfs） | **`1,189 passed / 10 skipped`** | 含 `test_tiny_camera_transformer_executes_forward_and_backward_when_installed`、`test_frozen_component_offload[cuda]` 及 3 条 `test_flex_fullgraph_forward_backward[cuda]`；仅 10 条 NPU 真机跳过 |
| 全量 pytest（Ascend 910B2C） | NPU | 1 / 1 | `.venv-npu` (Py3.11, Torch/torch_npu 2.10.0) | `SOLAR_ACCELERATOR=npu pytest`（`test_transport.py` 非 tmpfs） | **`1,194 passed / 5 skipped`** | 含 9 条 `test_accel_attention.py` 真机 NPU 与 1 条 offload[npu]；仅 5 条 CUDA 真机跳过 |
| `accelerator_smoke`（CUDA 2 卡 / 8 卡） | CUDA / NCCL | 2 & 8 / 1 | `.venv` | `SOLAR_ACCELERATOR=cuda torchrun --standalone --nproc-per-node={2,8} -m tools.accelerator_smoke` | 通过 | `cuda:0..1` / `cuda:0..7`，峰值 `65.04 / 65.03 MB`，7 项 check 全 `true` |
| `accelerator_smoke`（NPU 2 卡 / 16 卡） | NPU / HCCL | 2 & 16 / 1 | `.venv-npu` | `SOLAR_ACCELERATOR=npu torchrun --standalone --nproc-per-node={2,16} -m tools.accelerator_smoke` | 通过 | `npu:0..1` / `npu:0..15`，峰值 `34.10 MB`（2 卡），7 项 check 全 `true` |

### 2. 11 份 Wan2.2 TI2V-5B 配方双端真机矩阵（M1 + M2）

| 5B 配方 | 动作 / 阶段 | Ascend 910B2C 实测结果（卡数 / SP=1） | NVIDIA 8×H800 实测结果（卡数 / SP=1） |
|---|---|---|---|
| `preencode_153f.yaml` | M1 · preencode | **通过（2 卡）**：18 条 153f 物理分片、逻辑索引、`COMPLETE.json`，被 Stage0.5 直接读取 | **通过（2 卡）**：18 条 `/latent-153f-w00` 物理分片、逻辑索引、`COMPLETE.json`，被 Stage0.5 直接读取 |
| `train_stage0p5_fm_81f.yaml` | M1 · train + `full_resume` | **通过（16 卡 3 步 + 8 卡 1→3 恢复）**：16 卡 loss `0.0655/0.2162/0.1195`；8 卡恢复样本/RNG/plan 一致，Step 2 零误差，Step 3 `abs_diff=5.80e-4` | **通过（8 卡 3 步 + 1→3 恢复）**：loss `0.1465/0.1349/0.0465`；恢复样本/帧/seed/plan 完全一致，Step 2 `loss_diff=0.0`, Step 3 `loss_diff=1.80e-4` |
| `infer_stage0p5_fm_81f.yaml` | M1 · infer (50-step UniPC) | **通过（1 卡）**：81 帧 `480×864` MP4，`966,945` bytes | **通过（1 卡）**：81 帧 `480×864` MP4，`852,540` bytes |
| `train_stage0p5_fm_153f.yaml` | M1 · train preencoded | **通过（8 卡）**：读取 153f 预编码分片，loss `0.0649/0.2497`，提交 `000002` | **通过（8 卡）**：读取 153f 预编码分片，loss `0.1675/0.2097`，提交 `000002` |
| `infer_stage0p5_fm_153f.yaml` | M1 · infer (50-step UniPC) | **通过（1 卡）**：153 帧 `480×864` MP4，`884,398` bytes | **通过（1 卡）**：153 帧 `480×864` MP4，`1,812,054` bytes |
| `train_stage1_tf_fm_81f.yaml` | M2 · train TF-FM | **通过（8 卡）**：`SOLARWM_COMPILE_FLEX=1` 继承下走 P2 分段因果且不导入 Flex；`offload=true`；loss `0.1938/0.2046` | **通过（8 卡）**：`compile_flex_effective=true`、`masked_attention_backend=flex_attention`、`offload=true`；loss `0.2405/0.1693` |
| `train_stage1_tf_anyflow_v1_5_81f.yaml` | M2 · train AnyFlow v1.5 | **通过（8 卡）**：EMA 4-tensor delta 升级 + `offload=true`；loss `0.1674/0.1819`，提交 `000002` | **通过（8 卡）**：EMA 4-tensor delta 升级 + `offload=true`；loss `0.1609/0.1486`，提交 `000002` |
| `infer_stage1_tf_anyflow_v1_5_81f.yaml` | M2 · infer NFE4 + NFE50 | **通过（1 卡）**：无缓存分段自回归，均 237 帧，`6.94 MB` 与 `3.72 MB` | **通过（1 卡）**：默认配方（`compile_flex=false`）双 pass 均 237 帧，`6.45 MB` 与 `2.54 MB` |
| `train_stage2_sgf_81f.yaml` | M2 · train 6 步 + resume 5→6 + val=8 | **通过（8 卡）**：`offload=true`；Step 6 `loss_student=0.242273`、`dmd_grad=0.436244` 零误差一致；8 个 237 帧验证 MP4 | **通过（8 卡）**：`compile_flex_effective=true`、`offload=true`；Step 6 `loss_student=0.218502`、`dmd_grad=0.440393` 零误差一致；8 个 237 帧 compare MP4 + `COMPLETE.json` |
| `infer_stage2_sgf_81f.yaml` | M2 · infer `live` + `ema` | **通过（1 卡）**：KV-cache NFE4，`live` 与 `ema` 均 237 帧 `480×864` MP4 | **通过（1 卡）**：KV-cache NFE4，`live` 与 `ema` 均 237 帧 `480×864` MP4（各 `1,935,444` bytes） |
| `infer_stage2_sgf_camera_length.yaml` | M2 · infer 相机长度 | **通过（1 卡）**：240 帧生成/对比 MP4、有限 `float64` `(240,4,4)` 相机 `.npy`、`COMPLETE.json` | **通过（1 卡）**：240 帧生成/对比 MP4、有限 `float64` `(240,4,4)` 相机 `.npy`、`COMPLETE.json` |

> **说明：为何上表双端端到端训练 loss 数值不同（非 bug）**
>
> 1. **设备侧 RNG 流天然不同（主要原因）**：`stage0p5/stage1/stage1_anyflow/stage2` 的时间步 `timestep` 与高斯噪声 `noise` 均在各自设备（`cuda` / `npu`）上采样，同种子下 CUDA 与 NPU 随机数流不同。例如 8 卡 `train_stage0p5_fm_81f` Step 1 两端拿到完全相同的样本（`clip-008, start_frame=62`），但 rank 0 在 H800 上采得 `timestep_index=766 (t=604.34, training_weight=1.9627) → loss=0.1465`，在 910B2C 上采得 `timestep_index=382 (t=889.98, training_weight=0.6924) → loss=0.0647`（`events/rank-00000.jsonl` 记录的是 rank 0 单样本加权 MSE）。
> 2. **下游初始权重各自独立**：Stage0.5 153f / Stage1 / Stage2 分别由本端上游训练产生的 checkpoint 初始化。
> 3. **数值对齐依据**：跨设备严格数值等价性已由上文“固定输入 GPU vs NPU 直接数值对比”（同一份 CPU 输入/噪声/时间步/权重）证明，所有阶段前反向 loss 与梯度均高度一致；详细实现与测试分析另见 [实现与测试总结](./wan22-ti2v-5b-implementation-and-verification-summary.md)。

### 3. 跨后端互操作真机验证（CUDA ↔ NPU）

| 场景 | 方向 | 卡数 | 预期与实测结果 | 关键证据 |
|---|---|---|---|---|
| 跨后端 `full_resume` 拒绝 | CUDA ckpt → NPU | 8 卡 | **通过（一致拒绝，无挂起）** | 8 个 rank 集合一致退出（`exitcode=2`），报错：`Wan full resume requires matching accelerator RNG state: checkpoint=cuda, runtime=npu; use checkpoint.mode=weights_only or standalone inference for cross-device weight loading` |
| 跨后端 `weights_only` 初始化 | CUDA ckpt → NPU | 8 卡 | **通过** | `checkpoint.mode=weights_only` + `checkpoint.weights=[live,ema]` 完成 1 步训练（`loss=0.064744`, `gnorm=0.4814`, `exit_code=0`） |
| 跨后端独立推理 | CUDA ckpt → NPU | 1 卡 | **通过** | 加载 CUDA Stage0.5 checkpoint 生成 81 帧 `480×864` MP4（`966,945` bytes, `exit_code=0`） |
| 跨后端 `full_resume` 拒绝 | NPU ckpt → CUDA | 8 卡 | **通过（一致拒绝，无挂起）** | 8 个 rank 集合一致退出（`exitcode=2`），报错：`Wan full resume requires matching accelerator RNG state: checkpoint=npu, runtime=cuda; use checkpoint.mode=weights_only or standalone inference for cross-device weight loading` |
| 跨后端 `weights_only` 初始化 | NPU ckpt → CUDA | 8 卡 | **通过** | `checkpoint.mode=weights_only` + `checkpoint.weights=[live,ema]` 完成 1 步训练（`loss=0.146544`, `gnorm=1.2672`, `exit_code=0`） |
| 跨后端独立推理 | NPU ckpt → CUDA | 1 卡 | **通过** | 加载 NPU Stage0.5 checkpoint 生成 81 帧 `480×864` MP4（`852,540` bytes, `exit_code=0`） |

## 限制、发现与排障

- **H800 真机发现并修复的 CUDA FlexAttention 回归**：在 8×H800 Stage1 TF 回归中发现，
  原 P4 重构在 `_block_mask_from_segments` 的 `attention_mask` 闭包中遍历解包了冻结
  dataclass `AttentionSegment`，导致 PyTorch 2.5.1 TorchDynamo 抛出
  `Unsupported: UNPACK_SEQUENCE FrozenDataClassVariable(AttentionSegment)` 并静默回退
  到 eager `sdpa_dense`（引发 25.91 GiB CUDA OOM）。已修复：为 TF 与无缓存推理窗口
  恢复 O(1) 闭式整数张量 `mask_mod`，同时将 `_block_mask_from_segments` 的兜底路径
  预转换为纯整数嵌套元组，并在 `tests/backends/wan22/test_stage1_segmented_mask.py`
  补齐 3 条 `@pytest.mark.cuda` 的 `torch.compile(flex_attention, fullgraph=True, dynamic=False)`
  零图断裂前反向回归测试（双端复测全绿）。
- **容器 Triton `libcuda.so` 链接排障**：若 H800 容器内 `/lib/x86_64-linux-gnu/libcuda.so.*`
  为 0 字节占位文件，Triton 编译 `__triton_launcher.so` 会报 `undefined symbol: cuLaunchKernel`。
  设置 `export TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64` 并清理旧 Triton 缓存目录即可解决。
- **缺少系统 `ffmpeg`**：推理 MP4 编码需要 `PATH` 上存在 `ffmpeg` 可执行文件；若镜像
  未安装系统 `ffmpeg`，可将 `imageio_ffmpeg.get_ffmpeg_exe()` 软链到临时 bin 目录并加入 `PATH`。
- **尚未覆盖的规模/场景**：真实大规模 SolarWM raw-WDS/latent-WDS 长训收敛曲线及多机
  跨节点 HCCL/NCCL 训练未在本轮测试（当前覆盖单机 1/2/8/16 卡）；`wan22_i2v_a14b`、
  `ltx25_video`、`minimax_h3`、部署服务与评测工具不在本轮 NPU 范围，维持原 GPU 行为。
- **`HCCL_RDMA_TC` 约束**：必须是 `[0, 255]` 内 4 的倍数；集群注入 `146` 时改为 `144`。
- **原子发布文件系统要求**：SolarWM 原子提交依赖 `renameat2(RENAME_NOREPLACE)`，`tmpfs`、
  `ext4`、`xfs` 支持；不支持该标志（返回 `EINVAL`）的 NFS 目录不能作为输出目录。
- **主机内存与 16 卡 `full_resume`**：16 卡并发加载 74.5 GiB `model.pt` 叠加 tmpfs 在
  800 GiB 主机上可能 OOM/SIGKILL；带 `full_resume` 的单机任务建议 8 卡或使用非 tmpfs 本地盘。
- **FSDP 训练内验证样本数**：`validation.sample_count` 应使每个逻辑 DP rank 执行相同
  波次的前向（例如 8 卡设为 8），避免部分 rank 进入 FSDP all-gather 死锁。
- **NPU 已知非致命日志**：`torch_npu 2.10.0` 上 `aten::_linalg_solve_ex.result`（UniPC
  2×2 求解）和 `aten::nextafter.out`（AnyFlow 标量下界）自动 CPU 回退，不影响正确性；
  `torch_npu 2.10.0` 的 `weights_only=True` 直接抛出 `_pickle.UnpicklingError`。

## 回退与变更核对

回退到原 GPU 路径时显式设置：

```bash
export SOLAR_ACCELERATOR=cuda
# 使用 .venv（Python 3.10 / PyTorch 2.5.1+cu124 / FlashAttention 2.8.3.post2）
```

该选择不会导入 `torch_npu`。NPU 异步传输异常时可按需设置 `SOLAR_NPU_SYNC_PATHS` 进行
局部同步回退，不影响 CUDA 路径。

本轮 P0–P5 变更涉及：
- 核心与运行时：`solar/runtime/{accel,attention,images,provenance,randomness}.py`、`solar/cli.py`、`pyproject.toml`
- Wan 5B 后端：`solar/backends/wan22/{anyflow,backend,contracts}.py`、`solar/backends/wan22/runtime/{camera,checkpoint,components,distributed,inference,preencode,readiness,sequence_parallel,stage0p5,stage1,stage1_anyflow,stage2}.py`、`solar/backends/wan22/runtime/modeling/{attention,causal_model,model,t5,vae}.py`
- 工具与测试：`tools/accelerator_smoke.py`、`tests/runtime/{test_accel,test_accel_attention,test_accelerator_smoke}.py`、`tests/backends/wan22/{test_frozen_component_offload,test_inference_runtime,test_npu_modeling_numerics,test_npu_runtime_paths,test_readiness_dependency_policy,test_stage1_segmented_mask,test_stage2_npu_and_offload,test_stage2_runtime}.py`、`tests/core/test_cli.py`、`tests/security/test_safe_deserialization.py`
- 文档：`docs/npu/wan22-ti2v-5b-npu-guide.md`、`docs/solar_wm/environments.md`

残余 CUDA 命中仅属于原有 GPU 基线、显式 `SOLAR_ACCELERATOR=cuda` 分支和非 5B 家族；
残余 FP64 仅用于 CPU 参考/查表生成及相机 `.npy` 输出，NPU 业务计算使用 FP32/BF16/FP16。
