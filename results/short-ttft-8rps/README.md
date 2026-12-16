# MXFP4 九组实测数据与离线复算

[实验报告](../SHORT_TTFT.md) · [项目首页](../../README.md) · [用原始语料重新回放](../../benchmarks/sharegpt/TTFT_TESTS.md)

在仓库根目录运行下列命令。使用 Python 3.10+ 标准库即可核对结果，无需模型、GPU 或原始对话。脚本默认只读，若要从相同输入重新生成三张 CSV，可添加 `--write`。

```bash
python3 results/short-ttft-8rps/recompute.py
```

## 数据文件

| 文件 | 每行或每项代表的内容 |
| --- | --- |
| [summary.csv](summary.csv) | 9 组配置的短请求达标数、全体与分组 P95、吞吐、排队和加载间波动 |
| [loads.csv](loads.csv) | 27 次独立加载。每行合并该次加载的 600 次正式请求，`r1_s`、`r2_s` 为两轮实际耗时 |
| [pairs.csv](pairs.csv) | 8 个相邻对照，另含① → ②-B 与① → ⑤。按加载序号、轮次、清单位置对齐每组 954 次短请求 |
| [protocol.json](protocol.json) | 权重与 vLLM 版本、原始清单与到达计划散列、阶段映射和 27 次加载的实际顺序 |
| [workload.csv](workload.csv) | 300 条冻结请求的清单位置、类别、输入与固定输出长度、8 req/s 的计划偏移，单位为秒 |
| [timings.csv.gz](timings.csv.gz) | 16,200 条正式请求的匿名计时、路由、缓存、输出事件和达标状态 |
| [receipts.json.gz](receipts.json.gz) | 27 次加载的配置、内核核验结果与 81 轮收据，包括 27 轮预热和 54 轮计时 |
| [histogram.csv.gz](histogram.csv.gz) | 54 个计时轮次 × 2 个 Decode 副本 × 32 个桶，共 3,456 行。`steps` 为该轮单步处理 `step_tokens` 个 token 的步数 |

## 如何核对

[复算脚本](recompute.py)先核对五份输入的 SHA-256 和实际加载顺序，再按 `stage`、`arm`、`load` 定位配置与加载。`arm` 依次为 `rr`、`budget`、`wide`、`pref`、`both`、`triton`、`ep`、`coact`、`dual`，对应 1、2A、2B、3、4、5、6、7、8。`repeat=0` 为预热，只有 1 和 2 进入计时表。

1. 对齐每轮清单位置 `index`、类别、输入输出长度和发送时间。`actual_offset_s` 以本轮计划起点为零点。输入长度等于已缓存和未缓存 token 之和。先将输入 ≥ 1,024 token 的请求归为长输入，其余按输出预算 ≥ 64 token 划分长输出和短请求。
2. 从发送请求头起计，`ttft_ms` 截止首段非空白文本，`e2e_ms` 截止流式完成。`tpot_ms` 用 `(last_token_ms − first_token_ms) / (output_tokens − 1)` 核对。首个 token 事件与首段可见文本可能不同。短请求按 TTFT ≤ 300 ms 判定，长输入和长输出分别按 E2E ≤ 4,500 ms、≤ 12,000 ms 判定。
3. 逐轮核对两个 Prefill 的请求数、两个 Decode 的 NIXL 接收与生成量。对每个 Decode 核对直方图步数总和，以及按每步 token 数加权的输出总数。⑤至⑧还检查数值预检与 CUDA Graph 捕获记录。
4. 每次加载先合并 600 次计时，用线性插值求 P95。单轮耗时取 37.5 秒与末个请求完成时刻两者中的较大值。总完成数、达标数和输出 token 数分别除以两轮耗时之和，得到 `completion_rps`、`goodput_rps` 和 `output_tps`。三次加载等权平均，`_sd` 是样本标准差，计数直接累加。各项变化用未舍入值计算。
5. 在配对表中，`gain` 为超标转达标，`loss` 为达标转超标，`net` 等于两者之差，`pp` 为达标率变化的百分点。重复回放保留请求身份，不能将 954 次计时解释成 954 条不同的短请求。

`prefill_both_busy` 表示派发时两个 Prefill 都有在途请求。`long_input_over_budget` 统计扣除缓存后输入仍超过单步预算的长输入次数。两者用于诊断排队，实际 GPU 利用率和调度分块数需要额外的运行时跟踪。

归档不含原文、完整 token 序列、生成回答或设备标识。`raw_sha256` 是未公开的原始回放文件摘要，离线复算使用上述脱敏字段。若要重新向模型发送请求，请按[清单生成步骤](../../benchmarks/sharegpt/README.md#准备同一份-300-条请求)在本地重建语料。
