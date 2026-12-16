# 基于 vLLM 的 DeepSeek-V4-Flash 284B 推理网关与短请求 TTFT 优化

在 **8 张通过 NVLink 互联的 NVIDIA H20-3e** 上部署 **DeepSeek-V4-Flash（MXFP4）**。异步流式网关调度 2 个 Prefill 和 2 个 Decode 实例，每个实例占用两张 GPU。基线采用双卡张量并行（TP=2），通过 NIXL 在两阶段间传输 FP8 KV Cache。

以 **8 req/s** 回放 300 条 ShareGPT V3 混合请求。双阶段轮询时，长输入和长输出全部达标，短请求有 **498/954 次**未能在 300 ms 内返回首段文本。优化目标是让更多短请求达标，同时保持整体完成吞吐和两类长请求的端到端延迟。

**从基线①到选用的⑤，短请求达标率从 47.80% 升至 90.46%，短请求 TTFT P95 从 668.4 降至 352.1 ms（−47.3%）。** 完成吞吐从 7.562 升至 7.722 req/s（+2.1%），达标吞吐从 5.470 升至 7.332 req/s（+34.0%）。仍有 91 次短请求超标。

[逐步分析与 EP 选型](results/SHORT_TTFT.md) · [脱敏数据与复算](results/short-ttft-8rps/README.md) · [回放脚本与测试](benchmarks/sharegpt/TTFT_TESTS.md) · [环境与权重](#环境与权重)

## 九组实测

P 指 Prefill，D 指 Decode。每行在上一行的基础上调整一项配置。阶段②拆成两组，分别测量 P 单步总预算与 D 每副本并发上限的影响。每组独立加载 3 次，每次预热 1 轮、计时 2 轮。**954 次短请求 = 159 条 × 2 轮 × 3 次加载**。九组共计时 16,200 次。

| 阶段与本步改动 | 短请求达标数 / 954 | 短 TTFT | 全体 TTFT | TPOT | E2E | 完成吞吐 | Goodput |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ① 双阶段轮询，P 预算 512，D 并发 4，FlashMLA | 456 | 668.4 | 926.4 | 10.736 | 2064.2 | 7.562 | 5.470 |
| ②-A Prefill 单步预算增至 2,048 | 750 | 488.9 | 699.6 | 10.691 | 1899.0 | 7.647 | 6.781 |
| ②-B Decode 每副本并发上限增至 8 | 786 | 467.0 | 685.4 | 10.984 | 1904.2 | 7.654 | 6.939 |
| ③ Prefill 按预计完成时间选副本 | 847 | 361.4 | 522.9 | 11.025 | 1687.9 | 7.699 | 7.241 |
| ④ Decode 选在途请求最少的副本 | 844 | 372.1 | 546.2 | 10.808 | 1679.9 | 7.691 | 7.221 |
| **⑤ Decode 接入 Triton 稀疏注意力内核** | **863** | **352.1** | **488.6** | **10.224** | **1558.7** | **7.722** | **7.332** |
| ⑥ Prefill 开启专家并行（EP） | 862 | 363.1 | 524.2 | 10.244 | 1620.4 | 7.720 | 7.325 |
| ⑦ Prefill 改用共激活专家布局 | 843 | 378.1 | 557.1 | 10.166 | 1588.9 | 7.701 | 7.227 |
| ⑧ Decode 也开启 EP | 819 | 397.2 | 571.3 | 10.997 | 1713.7 | 7.691 | 7.114 |

各延迟列均为 P95。首段文本延迟（TTFT）和端到端延迟（E2E）单位为 ms，每个输出 token 的平均生成间隔（TPOT）单位为 ms/token。除短 TTFT 外，延迟列覆盖全部请求。每次加载合并两轮求 P95 和速率，再取三次均值。完成吞吐统计每秒完成的请求数，Goodput 只计入满足对应延迟目标的请求，两者均计入尾部排空时间，单位为 req/s。8 req/s 为设定的到达率，未测峰值容量。

| 请求类型 | 每轮 | 输入 token | 输出 token | 延迟目标 | ① → ⑤ 对应延迟 P95 | ⑤ 达标数 |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| 短请求 | 159 | 4–999 | 4–60 | TTFT ≤ 300 ms | 668.4 → 352.1 ms | 863/954 |
| 长输入 | 71 | 1,030–2,864 | 19–128 | E2E ≤ 4.5 s | 2,301.1 → 1,826.0 ms | 426/426 |
| 长输出 | 70 | 5–408 | 82–128 | E2E ≤ 12 s | 2,110.9 → 1,492.2 ms | 420/420 |

### 为什么选⑤

- **减少等待。** 增大 Prefill 单步预算后，短请求 Prefill P95 从 584.4 降至 417.7 ms，净增 294 次达标。再将 Decode 每副本并发从 4 提至 8，短请求 Decode 排队 P95 从 116.7 降至 29.5 ms，净增 36 次。
- **分阶段路由。** 网关根据[可复用前缀](prefix_index.py)、待处理输入和[耗时估计](prefill_eta.py)选择预计最早完成的 Prefill，净增 61 次达标。Decode 改用[最少在途路由](pd_gateway.py)后，短请求少达标 3 次，整体 TPOT P95 下降 1.97%。
- **降低生成开销。** [Triton 内核](kernels/README.md)融合页号映射与压缩 KV 读取，④ → ⑤ 的整体 TPOT P95 下降 5.40%，长输出 E2E P95 下降 6.34%。⑤的短请求达标数和 Goodput 在本轮九组中最高。
- **验证 EP。** ⑥的短请求达标数与⑤仅差 1 次。⑦调整[专家布局](benchmarks/prefill_ep/README.md)后达标数降至 843 次。保持该布局再为 Decode 开启 EP，TPOT P95 上升 8.17%。本负载下两端保留 TP=2。

## 离线复核与回放

在仓库根目录用 Python 3.10+ 执行。第一条命令从脱敏计时和收据复算九组结果，第二条打印 27 次独立加载计划。两条命令均无需 GPU 和模型权重。

```bash
python3 results/short-ttft-8rps/recompute.py
python3 benchmarks/sharegpt/ttft.py --series main --dry-run
```

[九组汇总](results/short-ttft-8rps/summary.csv) · [逐次加载](results/short-ttft-8rps/loads.csv) · [同一请求达标变化](results/short-ttft-8rps/pairs.csv) · [八卡复跑指南](benchmarks/sharegpt/TTFT_TESTS.md)

## 请求路径

```text
                                     ┌─ Prefill 1 (TP=2) ─┐
客户端 ── HTTP/SSE ── 网关 ── 选择 ──┤                    ├── NIXL / FP8 KV ── 选定的 Decode 1 或 2 (TP=2)
                                     └─ Prefill 2 (TP=2) ─┘
                                            ↕ 可选共享 CPU LMCache
```

[网关与调度](pd_gateway.py) · [前缀索引](prefix_index.py) · [Triton 内核](kernels/README.md) · [固定专家布局](eplb/frozen_worker.py) · [共享缓存查询](selective_lmcache.py)

## 环境与权重

在 Linux x86_64 上使用固定版本的 vLLM 源码和对应的 CUDA 扩展。已有下述环境时，可直接从第 2 步开始。首次迁移在已有的 vLLM 基础环境上验证。其他机器上从零构建 vLLM 的流程依上游指南执行。

| 项目 | 实测配置 |
| --- | --- |
| GPU / 系统 | NVIDIA H20-3e（SM90），Ubuntu 22.04，驱动 580.82.07 |
| Python / Torch / Triton | 3.12.15 / 2.14.0+cu130 / 3.8.0 |
| vLLM | `4ba787ec9959e566d3b587a796dff07673324da5`，已编译 CUDA 扩展的源码 checkout |
| FlashInfer / Transformers | 0.7.2.post1 / 5.20.2 |
| NIXL / LMCache | 1.5.0（nixl-cu13） / 0.5.7.post1 |
| 模型 | `deepseek-ai/DeepSeek-V4-Flash@6976c7ff1b30a1b2cb7805021b8ba4684041f136` |

1. **准备 vLLM 基础环境。** 以下命令从本仓库根目录执行，将 vLLM 放在本仓库的同级目录。已有该版本的 checkout 和可用虚拟环境时，直接设置下文的变量。新安装须准备 CUDA 13 工具链及上游要求的编译器，再按固定提交的说明安装与 CUDA 配套的 vLLM 和 Torch。[上游安装说明](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/docs/getting_started/installation/gpu.cuda.inc.md)

```bash
git clone https://github.com/vllm-project/vllm.git ../vllm
git -C ../vllm checkout --detach 4ba787ec9959e566d3b587a796dff07673324da5
export DSV4_VLLM_ROOT="$(cd ../vllm && pwd)"
uv venv --python 3.12 "$DSV4_VLLM_ROOT/.venv"
export DSV4_PYTHON="$DSV4_VLLM_ROOT/.venv/bin/python"
(cd "$DSV4_VLLM_ROOT" && uv pip install --python "$DSV4_PYTHON" -e . --torch-backend=cu130)
```

2. **安装网关附加依赖。** 启动器默认查找同级的 `vllm/.venv` 以及本仓库的 `deps/site`。使用其他目录时设置 `DSV4_VLLM_ROOT`、`DSV4_PYTHON` 与 `DSV4_EXTRA_SITE`。下面的增量锁文件针对上表中的基础环境。新克隆的仓库应重新执行安装。LMCache 的命令入口会引用安装时选定的 Python。

```bash
export DSV4_VLLM_ROOT="${DSV4_VLLM_ROOT:-$(cd ../vllm && pwd)}"
export DSV4_PYTHON="${DSV4_PYTHON:-$DSV4_VLLM_ROOT/.venv/bin/python}"
export DSV4_EXTRA_SITE="${DSV4_EXTRA_SITE:-$PWD/deps/site}"
uv pip install --python "$DSV4_PYTHON" --target "$DSV4_EXTRA_SITE" --no-deps \
  --only-binary :all: --require-hashes -r requirements-extra.lock
```

3. **准备官方权重。** 启动器默认查找 `../models/DeepSeek-V4-Flash`。已有完整 checkpoint 时，将 `DSV4_MXFP4_WEIGHTS` 指向该目录即可。首次下载按下方命令固定版本。46 个权重分片共约 159.6 GB，另需 tokenizer 和配置文件。摘要校验命令会读取全部分片。

```bash
export DSV4_MXFP4_WEIGHTS="${DSV4_MXFP4_WEIGHTS:-$PWD/../models/DeepSeek-V4-Flash}"
"$(dirname "$DSV4_PYTHON")/hf" download deepseek-ai/DeepSeek-V4-Flash \
  --revision 6976c7ff1b30a1b2cb7805021b8ba4684041f136 --local-dir "$DSV4_MXFP4_WEIGHTS"
digest_file="$PWD/tools/weights.sha256"
(cd "$DSV4_MXFP4_WEIGHTS" && sha256sum --check "$digest_file")
```

## 运行推理

在仓库根目录执行。第一行展示进程和启动参数，第二行启动八卡 MXFP4 服务。服务在前台运行，默认网关端口为 18780，仅监听本机。第一次使用新仓库会生成项目独立的 JIT 缓存，需等待各副本依次就绪。

```bash
"$DSV4_PYTHON" launch.py --dry-run
"$DSV4_PYTHON" launch.py
```

只有四张空闲卡时可运行 `"$DSV4_PYTHON" launch.py --smoke --gpus 0,1,2,3 --lmcache`，启动 1P+1D。按实际分配替换物理卡号，可用 `--port` 调整整套端口。每次启动会检查占用并写入独立的 `runs/` 子目录。Ctrl+C 停止本次服务。

看到 `Serving deepseek-v4-flash-mxfp4` 后在另一终端执行。八卡验收会发两条短问答和一条长文检索，验证真实 SSE 回答、路由覆盖和两套 Decode 的 NIXL 接收量。四卡将 `--expect-pairs` 改为 `1`。另有独立入口 `python3 accept_release.py runs/accept-01`，自动选择 4 或 8 张空闲 GPU，启动、验证并释放服务。

```bash
python3 verify.py --expect-pairs 2
curl -iN http://127.0.0.1:18780/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4-flash-mxfp4","messages":[{"role":"user","content":"What is 8 + 7?"}],"max_tokens":32,"temperature":0,"stream":true}'
```

## 路由、内核与量化开关

直接运行 `launch.py` 时，每个 Prefill 单步预算为 512 token，每个 Decode 并发上限为 4，默认不启用 ETA 或 Triton。复测首页完整配置请使用 [8 req/s 专用入口](benchmarks/sharegpt/TTFT_TESTS.md)。默认启用原生前缀缓存、Chunked Prefill、Prefill 前缀感知与长输入并发控制。Decode 按在途请求数选副本，启用纯 Decode CUDA Graph。H20 的路由专家使用 Marlin W4A16，MXFP4 权重每 32 个值共享一个 E8M0 缩放因子，激活为 BF16。KV Cache 另设为 FP8。

| 要运行的配置 | 启动参数或操作 |
| --- | --- |
| 调整 Prefill 预算与预计完成时间路由 | `--prefill-budget 2048 --eta-prefill --no-short-protection`，Decode 仍为 512 token |
| 调整 Decode 并发 | `--decode-max-num-seqs 4`，可选 4、8、16、32，图捕获尺寸随上限更新 |
| 双阶段轮询基线 | `--routing-policy round_robin --no-short-protection` |
| 双阶段最少在途 | `--no-prefill-prefix-aware --no-short-protection` |
| Prefill 按排队 token 和可复用前缀选副本 | `--prefill-prefix-aware --no-short-protection` |
| 在前缀路由上单独启用 Triton Decode | 先运行 `"$DSV4_PYTHON" kernels/build.py`，再用 `--prefill-prefix-aware --no-short-protection --triton-decode` |
| 两个 Prefill 独立运行时共享 CPU 缓存 | `--lmcache`，与路由选项可组合 |
| 按需查询共享 CPU 缓存 | `--lmcache --selective-lmcache`，需开启双副本 Prefill 前缀感知 |
| 在 Decode 使用预先学习的固定专家布局 | `--decode-eplb-layout-dir <目录>`，在启动阶段恢复专家布局 |
| 只在 MoE 专家下投影前使用 H16 | `--hadamard-moe`。对激活施加 H16 和 FP8 量化/反量化，加载时配对变换、重新量化下投影权重 |
| 在稀疏索引器或注意力输出投影实验 | `--hadamard-indexer` 对 Q/K 使用 H128，`--hadamard-attn-out` 跨头使用 H8，可独立选择或组合 |

三个 Hadamard 开关默认关闭。实验使用临时的 vLLM 源码覆盖目录，启动时校验对应上游文件的哈希。Triton 内核和 C 派发来自本项目的稀疏注意力实验，对支持的 Decode 形状生效。其他形状使用 vLLM 提供的原生 FlashMLA。九组对照通过专用脚本独立指定路由与服务参数。

### 选择性查询 CPU LMCache

默认的 `--lmcache` 仍对每个请求查询共享缓存。增加 `--selective-lmcache` 后，网关根据两个 Prefill 副本已验证的前缀块，估算可复用的最长前缀。Prefill 调度器将估计值与 vLLM 实际命中的本地完整块比较。预计多复用至少一个 256 token 块时发起共享查询，否则直接调度本地计算。两条路径都会继续写入新增的完整块。无法获得可信提示时保留常规查询。

前缀估计只用于决定是否查询。索引过期、网关重启或缓存淘汰都可能降低预测准确性。响应头 `X-LMCache-Prefix-Tokens` 表示预测长度，实际查询数需查看两套 Prefill 的 `vllm:lmcache_mp_lookup_duration_seconds_count` 增量。该策略依赖 LMCache MP 0.5.7.post1 的请求状态机。升级依赖时可先在仓库根目录执行以下 CPU 测试。

```bash
CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/deps/site:$PWD/../vllm:$PWD" \
  "$DSV4_PYTHON" tools/test_selective_lmcache.py
```

### 固定 Decode 专家布局

[eplb/layouts/](eplb/layouts/) 提供两份可选的 Decode 布局，九组对照均未使用这两份布局。自定义时将离线学习或测试期间导出的布局保存为 `decode1.json` 和 `decode2.json`，四卡验收只需 `decode1.json`。每个文件的 `physical_to_logical_map` 包含 43 行，每行按物理槽位顺序列出专家 ID，覆盖 0–255。每行可用 256 或 258 个槽位。258 个槽位适用于每张 Decode GPU 增加一个冗余槽位的布局。

```bash
EXPERT_LAYOUT_DIR=eplb/layouts
"$DSV4_PYTHON" launch.py --decode-eplb-layout-dir "$EXPERT_LAYOUT_DIR" --dry-run
"$DSV4_PYTHON" launch.py --decode-eplb-layout-dir "$EXPERT_LAYOUT_DIR"
```

该选项使用 MXFP4、双卡 EP 和 Marlin。Decode 的两张卡在 CUDA Graph 捕获前核对布局摘要并搬迁一次权重，之后禁用在线统计和专家搬迁。需要更新布局时，替换布局文件并重启服务。

## 代码和复现实验

| 入口 | 内容 |
| --- | --- |
| `launch.py`、`pd_gateway.py`、`prefix_index.py` | 实例编排、流式网关、路由和前缀索引 |
| `verify.py`、`accept_release.py` | 已运行网关验收、包含启停的完整验收 |
| [kernels/](kernels/README.md) | Triton 稀疏注意力、C 派发构建、六组数值对照、CUDA Graph 捕获核验 |
| `hadamard/` | 三处 Hadamard 变换、权重补偿及独立验证工具 |
| [benchmarks/sharegpt/](benchmarks/sharegpt/README.md) | 重建 300 条混合请求，运行[九组对照](benchmarks/sharegpt/TTFT_TESTS.md)及可选的[多轮会话测试](benchmarks/sharegpt/MULTITURN.md) |
| [benchmarks/retrieval/](benchmarks/retrieval/README.md) | 单独验证合成登记表检索题的回答质量 |
| [results/](results/SHORT_TTFT.md) | MXFP4 九组实测、配对变化和[离线复算](results/short-ttft-8rps/README.md) |

权重、ShareGPT 对话原文、可还原对话的 token 序列、服务日志和编译产物均由运行环境本地保存。vLLM 上游授权见[第三方说明](third_party/vllm/README.md)。

`main` 使用 DeepSeek 官方 MXFP4。NVIDIA NVFP4 版本见 [nvfp4 分支](https://github.com/katsuki-ss/dsv4-pd/tree/nvfp4)。
