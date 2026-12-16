# 短请求 TTFT 实验的测试脚本

[九组结果与 EP 选型](../../results/SHORT_TTFT.md) · [脱敏数据字段](../../results/short-ttft-8rps/README.md) · [部署环境](../../README.md#环境与权重) · [生成 ShareGPT 清单](README.md)

以下命令从仓库根目录运行。复核首页数字只需第一节。重新运行推理需要 Linux、指定模型和八张空闲 GPU。计时脚本固定输出长度，只验证性能。

## 1. 离线复核九组结果

[recompute.py](../../results/short-ttft-8rps/recompute.py) 使用 Python 3.10+ 标准库核验 27 次独立加载、81 轮回执和 16,200 次计时请求。从逐请求记录重新计算[九组汇总](../../results/short-ttft-8rps/summary.csv)、[逐次加载](../../results/short-ttft-8rps/loads.csv)和[达标变化](../../results/short-ttft-8rps/pairs.csv)，默认只读。

```bash
python3 results/short-ttft-8rps/recompute.py
```

## 2. 在 CPU 上检查计划和实现

[ttft.py](ttft.py) 的 `--dry-run` 只打印各次加载的顺序、四个 worker 与网关的参数，不读取权重，不启动服务。单独传入清单时还会检查文件散列。运行单测的 Python 环境需有 aiohttp 和 NumPy。LMCache 的独立测试另需 vLLM 和 LMCache，见[共享缓存说明](../../README.md#选择性查询-cpu-lmcache)。

```bash
python3 benchmarks/sharegpt/ttft.py --series main --dry-run
python3 benchmarks/sharegpt/ttft.py --stage 2B --dry-run
python3 benchmarks/sharegpt/ttft.py --stage 5 --dry-run
python3 -m unittest discover -s tools -p 'test_ttft*.py' -v
python3 -m unittest discover -s tools -p 'test_prefill*.py' -v
python3 tools/test_decode_seqs.py
python3 tools/test_capture_hits.py
python3 -m unittest discover -s benchmarks/prefill_ep -v
```

| 测试脚本 | 主要检查 |
| --- | --- |
| [test_prefill_options.py](../../tools/test_prefill_options.py) | Prefill 预算、ETA 配置和无效组合 |
| [test_prefill_eta.py](../../tools/test_prefill_eta.py) | 分块估时、缓存复用、在途队列与乱序结束 |
| [test_decode_seqs.py](../../tools/test_decode_seqs.py) | Decode 并发 4、8、16、32 和相应 CUDA Graph 捕获尺寸 |
| [test_capture_hits.py](../../tools/test_capture_hits.py) | 用模拟记录检查图捕获审计，覆盖缺层、回退和不同批量 |
| [test_ttft_stages.py](../../tools/test_ttft_stages.py) | 九组的加载顺序、预算、Decode 并发、路由、内核与 EP 布局 |
| [test_ttft_replay.py](../../tools/test_ttft_replay.py) | 8 req/s 到达计划、分阶段路由和模拟回放校验 |
| [test_ttft_summary.py](../../tools/test_ttft_summary.py) | 新回放记录的校验与汇总、异常输入拒绝 |
| [test_layout.py](../prefill_ep/test_layout.py) | 静态专家映射及冻结布局的完整性 |

下列工具用于独立验证，不参与九组结果计算。

| 脚本 | 用途 |
| --- | --- |
| [verify.py](../../verify.py) · [accept_release.py](../../accept_release.py) | 检查实际回答、SSE 和两条 NIXL 接收路径，见[运行推理](../../README.md#运行推理) |
| [opt_bench.py](../../kernels/opt_bench.py) · [v2_bench.py](../../kernels/v2_bench.py) | 两条稀疏注意力路径的 GPU 微基准，仅分析内核耗时 |
| [test_selective_lmcache.py](../../tools/test_selective_lmcache.py) | 用 vLLM 与 LMCache 环境验证共享缓存查询逻辑 |

## 3. 准备输入与检查内核

先按[环境与权重](../../README.md#环境与权重)设置 `DSV4_PYTHON`、`DSV4_MXFP4_WEIGHTS` 等变量，再按[生成 300 条请求](README.md#准备同一份-300-条请求)下载指定 ShareGPT V3 文件并运行 [from_sharegpt.py](from_sharegpt.py)。下文沿用其输出位置。

[seq_replay.py](seq_replay.py) 先校验原清单，再把各请求的到达偏移乘 0.75。不要手动改清单。每轮打开临时网关，用 [probe.py](probe.py) 和 [replay_bench.py](replay_bench.py) 记录 SSE 事件、路由响应头和 NIXL 计数。

| 检查项 | SHA-256 |
| --- | --- |
| 冻结清单 | `dbbe6d5aba2fa23afc5958d1f8367604e3a4734ddb306e7cfb156c6177ef56d3` |
| 8 req/s 计划偏移数组 | `410e60b4518de32247f6bd1ab4fc506cf6ef67a05c2a3542bce101947fddba5c` |
| Prefill 共激活布局 | `fe39b59ab10af813dfaffe337b7893928ec8d0295756aa13d69562dc6547673e` |

⑤ 至 ⑧ 需要先[构建 Triton 扩展](../../kernels/README.md)。下面的数值检查使用一张空闲卡和合成输入。按实际分配调整卡号。每次启用 Triton 的正式加载还会自动运行 [check_kernel.py](../../kernels/check_kernel.py)，回放后调用 [check_hits.py](../../kernels/check_hits.py) 核验捕获记录。①与②-A 的 Decode 并发上限为 4，②-B 起为 8。⑤至⑧的图捕获核验覆盖 43 层、4 个 Decode GPU rank 和 1–8 的批量，共 1,376 个组合。

```bash
"$DSV4_PYTHON" kernels/build.py
mkdir -p runs/kernel-check
CUDA_VISIBLE_DEVICES=0 "$DSV4_PYTHON" kernels/check_kernel.py --output runs/kernel-check/synthetic.json
```

⑦、⑧ 直接使用仓库内的[冻结布局](../prefill_ep/layout.json)和 [coact_worker.py](../prefill_ep/coact_worker.py)，无需重新校准。若需从自有逻辑专家路由拟合新布局，见[生成脚本与输入格式](../prefill_ep/README.md#重新拟合布局)。新布局属于另一项实验。

## 4. 重新启动八卡推理

[ttft.py](ttft.py) 调用 [stage.py](stage.py) 检查模型、端口与空闲 GPU，依次启动四个 worker 和网关。每次独立加载都先预热一轮，再记录两轮，完成后释放本次服务。命令使用新目录，已存在的系列目录不会被覆盖。原始回执保留在 Git 忽略的 `runs/` 下，含本机运行信息和可关联原始语料的字段，请勿直接公开。

| 阶段 ID | P 预算 | D 并发 | Prefill 路由 | Decode 路由 | Decode 注意力 | MoE 并行 |
| --- | ---: | ---: | --- | --- | --- | --- |
| 1 | 512 | 4 | 轮询 | 轮询 | FlashMLA | 两端 TP |
| 2A | 2,048 | 4 | 轮询 | 轮询 | FlashMLA | 两端 TP |
| 2B | 2,048 | 8 | 轮询 | 轮询 | FlashMLA | 两端 TP |
| 3 | 2,048 | 8 | 预计完成时间 | 轮询 | FlashMLA | 两端 TP |
| 4 | 2,048 | 8 | 预计完成时间 | 最少在途 | FlashMLA | 两端 TP |
| 5 | 2,048 | 8 | 预计完成时间 | 最少在途 | Triton | 两端 TP |
| 6 | 2,048 | 8 | 预计完成时间 | 最少在途 | Triton | P 默认 EP，D 保持 TP |
| 7 | 2,048 | 8 | 预计完成时间 | 最少在途 | Triton | P 共激活 EP，D 保持 TP |
| 8 | 2,048 | 8 | 预计完成时间 | 最少在途 | Triton | P 共激活 EP，D 默认 EP |

P 预算为每个 Prefill 实例单步所有请求共享的 token 上限，D 并发为每个 Decode 实例的最大序列数。P 并发固定为 4，D 单步预算固定为 512。`--stage 2` 是 `--stage 2A` 的别名。全量对照使用 `--series main`，三次加载的顺序见[协议](../../results/short-ttft-8rps/protocol.json)。

下面的示例在 Bash 中运行。[ttft_summary.py](ttft_summary.py) 读取各次加载的 `fleet.json`、`DONE` 与三轮压缩回执，输出 Markdown。脚本校验请求身份和预算、计划偏移、路由、NIXL 传输、输出长度以及排空时长。汇总前需完成相应系列的所有批次。

```bash
set -e
BENCH=benchmarks/sharegpt
MANIFEST=runs/sharegpt-run/manifest.json.gz
GPUS=0,1,2,3,4,5,6,7

# 共 27 次独立加载，预热 8,100 次，正式计时 16,200 次
"$DSV4_PYTHON" "$BENCH/ttft.py" --series main --manifest "$MANIFEST" \
  --gpus "$GPUS" --port 25320 --run-dir runs/ttft-main
"$DSV4_PYTHON" "$BENCH/ttft_summary.py" --run-dir runs/ttft-main > runs/ttft-main/report.md
```

系列按原实验交错顺序运行。为避免连续加载时上一组的 TCP 端口尚未释放，系列在指定基准端口与基准端口加 200 之间交替。每组使用基准端口及其偏移 1–4、66–69 的端口。单独验证一个阶段可以用下面的命令。单次加载只含 318 次短请求，不宜直接与首页 954 次的合计数对比。

```bash
"$DSV4_PYTHON" "$BENCH/ttft.py" --stage 5 --load 1 --manifest "$MANIFEST" \
  --gpus "$GPUS" --port 25320 --run-dir runs/ttft-single
"$DSV4_PYTHON" "$BENCH/ttft_summary.py" --run-dir runs/ttft-single --stages 5 --loads 1
```

归档数据来自实验时的代码和现场采集。这里发布的命令把当时分散的加载、回放和汇总脚本合并为可配置入口。重新执行时请记录驱动、依赖和主机负载，性能数字可能随环境变化。
