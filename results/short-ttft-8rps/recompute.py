"""Verify the frozen nine-configuration experiment. Python 3.10+, no GPU.

The default run compares all published CSV cells. --write regenerates the
derived tables from the same pinned inputs. Replays use a separate tool.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics as stats
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHA256 = {
    "timings.csv.gz": "d7bfbe7d743bdcb212c5663296b01eca943783911af90d90ba3eff7b7c8f159d",
    "receipts.json.gz": "ea4afbbe91ceb012e83af8ee60991b131165316d80ef13bc3b10aebdd5f5ee34",
    "histogram.csv.gz": "bf204c97fe00d232752ad35f1155577bf5b01be5217967fe02902bde24a50f29",
    "workload.csv": "8a3ce0c47dfba9cd9725b3b279c34ee4d4d3de2cbbfe8bf7d3261c3e160e2155",
    "protocol.json": "cda4c48f418f8b798f4e00bd4716a00f5dcb27aa496b1279fc9841a5f1b77b41",
}
LATENCIES = ("prefill", "decode_queue", "ttft", "tpot", "e2e")
TARGETS = {"short": 300, "long_input": 4500, "long_output": 12000}


def check(ok, context):
    if not ok:
        raise ValueError(f"Archive mismatch: {context}")


def read(name):
    with (gzip.open if name.endswith(".gz") else open)(
        HERE / name, "rt", encoding="utf-8", newline=""
    ) as f:
        return list(csv.DictReader(f))


def table(name, rows, write):
    # Stable precision across Python versions and operating systems.
    cells = [{k: f"{v:.8f}" if isinstance(v, float) else str(v)
              for k, v in row.items()} for row in rows]
    if write:
        with (HERE / name).open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cells[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(cells)
    saved = read(name)
    check(len(saved) == len(cells), name)
    for i, (a, b) in enumerate(zip(saved, cells, strict=True), 2):
        check(a == b, f"{name} line {i}")


def tag(row):
    return row["arm"] + str(row["load"])


def group_rows(name, protocol):
    grouped = defaultdict(list)
    for row in read(name):
        check(row["stage"] == protocol["stage_ids"][row["arm"]], name)
        grouped[tag(row), int(row["repeat"])].append(row)
    check(set(grouped) == {(t, rep) for t in protocol["order"] for rep in (1, 2)}, name)
    return grouped


def check_config(rec, protocol):
    arm, flags = rec["arm"], rec["flags"]
    i = list(protocol["stage_ids"]).index(arm)
    expected = dict(native_prefix=True, shared_cpu=False, adaptive=False, hadamard=False,
                    graph="FULL_DECODE_ONLY", replay_short_protection=False,
                    service_short_protection=False, long_prefill_cap=0,
                    prefill_budget=2048 if i >= 1 else 512, decode_limit=8 if i >= 2 else 4,
                    gateway_policy="prefix" if i >= 3 else "rr",
                    eta_prefill_budget=2048 if i >= 3 else 0,
                    decode_route="least_inflight" if i >= 4 else "round_robin",
                    triton_decode=i >= 5, prefill_ep=i >= 6, coactivation_layout=i >= 7,
                    decode_ep=i == 8)
    if i >= 7:
        expected["layout_sha256"] = protocol["layout_sha256"]
    check(flags == expected and rec["stage"] == protocol["stage_ids"][arm], tag(rec))
    if i >= 5:
        check(rec["numeric"] and rec["fallbacks"] == 0 and rec["kernels"] == 43 * 4 * 8
              and rec["capture_sizes"] == list(range(1, 9)), tag(rec) + " Triton")
    else:
        check(rec["numeric"] is None and rec["kernels"] == 0, tag(rec) + " FlashMLA")


def check_request(r, ref):
    ctx = f"{tag(r)} round {r['repeat']} index {r['index']}"
    check(all(r[k] == ref[k] for k in ("index", "kind", "prompt_tokens", "output_tokens")), ctx)
    prompt, output = int(r["prompt_tokens"]), int(r["output_tokens"])
    kind = "long_input" if prompt >= 1024 else "long_output" if output >= 64 else "short"
    check(r["kind"] == kind and 0 <= int(r["cached_tokens"]) <= prompt
          and int(r["cached_tokens"]) + int(r["uncached_tokens"]) == prompt, ctx)
    for metric in LATENCIES:
        key = metric + "_ms"
        r[key] = float(r[key])
        check(math.isfinite(r[key]) and r[key] >= 0, ctx + " " + key)
    first, last = float(r["first_token_ms"]), float(r["last_token_ms"])
    check(0 <= first <= last <= r["e2e_ms"] + .1 and r["prefill_ms"] <= r["ttft_ms"] + .1
          and 0 < r["ttft_ms"] <= r["e2e_ms"] + .1, ctx + " time order")
    check(math.isclose((last - first) / (output - 1), r["tpot_ms"], abs_tol=1e-8), ctx + " TPOT")
    lag = (float(r["actual_offset_s"]) - float(ref["offset_s"])) * 1000
    check(-5 <= lag <= 250, ctx + " arrival")
    r["passed"] = (r["ttft_ms"] if kind == "short" else r["e2e_ms"]) <= TARGETS[kind]
    check(int(r["met_slo"]) == r["passed"], ctx + " SLO")


def check_round(snap, rows, hist, trace, cap):
    ctx = f"{tag(rows[0])} round {snap['repeat']}"
    for r, ref in zip(rows, trace, strict=True):
        check_request(r, ref)
    last = max(float(r["actual_offset_s"]) + r["e2e_ms"] / 1000 for r in rows)
    check(abs(max(300 / 8, last) - snap["duration_s"]) < .001, ctx + " duration")
    check(snap["prefill_counts"] == [sum(int(r["prefill_replica"]) == i for r in rows)
                                     for i in (1, 2)], ctx + " Prefill")
    bins = {(int(r["decode"]), int(r["step_tokens"])): int(r["steps"]) for r in hist}
    check(len(hist) == len(bins) == 64, ctx + " histogram size")
    counts = Counter()
    for d in snap["decode"]:
        replica = d["replica"]
        steps = {n: bins[replica, n] for n in range(1, 33)}
        tokens = sum(int(r["output_tokens"]) for r in rows if int(r["decode_replica"]) == replica)
        check(all(v >= 0 and (n <= cap or v == 0) for n, v in steps.items())
              and sum(steps.values()) == d["steps"] and d["tokens"] == d["generated"] == tokens
              and sum(n * v for n, v in steps.items()) == tokens, ctx + " Decode")
        counts.update(steps)
    return counts


def metrics(rows, seconds, steps, budget, limit):
    short = [r for r in rows if r["kind"] == "short"]
    missed = [r for r in short if not r["passed"]]
    late = [r for r in missed if r["prefill_ms"] <= 300]
    passed = sum(r["passed"] for r in rows)
    output = sum(int(r["output_tokens"]) for r in rows)

    def p95(part, name):
        return stats.quantiles((r[name + "_ms"] for r in part), n=100, method="inclusive")[94]

    def long(kind):
        return [r for r in rows if r["kind"] == kind]

    result = dict(
        short_met=len(short) - len(missed), short_count=len(short),
        short_met_pct=100 * (len(short) - len(missed)) / len(short),
        short_ttft_p95_ms=p95(short, "ttft"), ttft_p95_ms=p95(rows, "ttft"),
        tpot_p95_ms=p95(rows, "tpot"), e2e_p95_ms=p95(rows, "e2e"),
        completion_rps=len(rows) / seconds, goodput_rps=passed / seconds,
        output_tps=output / seconds,
    )
    for kind in ("long_input", "long_output"):
        part = long(kind)
        result[kind + "_e2e_p95_ms"] = p95(part, "e2e")
        result[kind + "_met"] = sum(r["passed"] for r in part)
        result[kind + "_count"] = len(part)
    result.update(
        short_prefill_p95_ms=p95(short, "prefill"),
        short_decode_queue_p95_ms=p95(short, "decode_queue"),
        short_missed=len(missed), short_prefill_over_300=len(missed) - len(late),
        short_miss_p_le300_p_plus_dq_gt300=sum(r["prefill_ms"] + r["decode_queue_ms"] > 300
                                               for r in late),
        short_late_after_prefill_ge_limit=sum(int(r["decode_inflight"]) >= limit for r in late),
        short_inflight_ge_limit=sum(int(r["decode_inflight"]) >= limit for r in short),
        short_busy_decode_with_idle_peer=sum(int(r["decode_inflight"]) > 0 and
                                            int(r["decode_idle_alternatives"]) > 0 for r in short),
        short_both_busy=sum(int(r["prefill_both_busy"]) for r in short),
        short_both_busy_missed=sum(int(r["prefill_both_busy"]) for r in missed),
        long_input_over_budget=sum(int(r["uncached_tokens"]) > budget for r in long("long_input")),
        steps=sum(steps.values()), steps_gt4=sum(v for n, v in steps.items() if n > 4),
        count=len(rows), met=passed, output_tokens=output, duration_s=seconds,
    )
    result["steps_gt4_pct"] = 100 * result["steps_gt4"] / result["steps"]
    return result


def summarize(loads):
    # Rates and latency percentiles are equally weighted per load. Counts add.
    result = {}
    for k, v in loads[0].items():
        values = [m[k] for m in loads]
        result[k] = sum(values) if isinstance(v, int) else stats.mean(values)
    for k, v in loads[0].items():
        if isinstance(v, float):
            result[k + "_sd"] = stats.stdev(m[k] for m in loads)
    return result


def compare(a, b, status, results):
    x, y = status[a], status[b]
    check(x.keys() == y.keys() and len(x) == 954, f"{a}/{b} short pairs")
    gain = sum(not x[k] and y[k] for k in x)
    loss = sum(x[k] and not y[k] for k in x)
    before, after = results[a], results[b]
    check(gain - loss == after["short_met"] - before["short_met"], f"{a}/{b} net")
    return dict(baseline=a, candidate=b, short_count=len(x), gain=gain, loss=loss,
                net=gain - loss, pp=100 * (gain - loss) / len(x),
                tpot_change_pct=100 * (after["tpot_p95_ms"] / before["tpot_p95_ms"] - 1),
                delta_short_ttft_p95_ms=after["short_ttft_p95_ms"] - before["short_ttft_p95_ms"],
                delta_goodput_rps=after["goodput_rps"] - before["goodput_rps"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="rewrite derived CSV tables")
    args = parser.parse_args()
    for name, digest in SHA256.items():
        check(hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name)
    protocol = json.loads((HERE / "protocol.json").read_bytes())
    stages = protocol["stage_ids"]
    trace = read("workload.csv")
    check(protocol["slo_ms"] == TARGETS and [int(r["index"]) for r in trace] == list(range(300))
          and Counter(r["kind"] for r in trace) == dict(short=159, long_input=71, long_output=70),
          "workload")
    receipts = json.loads(gzip.decompress((HERE / "receipts.json.gz").read_bytes()))
    check([tag(r) for r in receipts] == protocol["order"] and len(receipts) == 27
          and {tag(r) for r in receipts} == {a + str(i) for a in stages for i in (1, 2, 3)},
          "load order")
    times = group_rows("timings.csv.gz", protocol)
    hist = group_rows("histogram.csv.gz", protocol)
    loads, status, seen = {}, defaultdict(dict), set()
    for rec in receipts:
        check_config(rec, protocol)
        arm, load, flags = rec["arm"], rec["load"], rec["flags"]
        budget, limit = flags["prefill_budget"], flags["decode_limit"]
        rows, steps, spans, cpu, nixl = [], Counter(), [], [], 0
        check([s["repeat"] for s in rec["rounds"]] == [0, 1, 2], tag(rec))
        for snap in rec["rounds"]:
            rep, dec = snap["repeat"], snap["decode"]
            check(snap["phase"] == ("measured" if rep else "warmup")
                  and snap["nixl_ok"] and snap["sample_count"] >= 5 and snap["lag_max_ms"] <= 250
                  and len(snap["prefill_counts"]) == 2 and sum(snap["prefill_counts"]) == 300
                  and sorted(d["replica"] for d in dec) == [1, 2]
                  and all(d["nixl_bytes"] > 0 and d["generated"] > 0 for d in dec)
                  and sum(d["generated"] for d in dec) == 18590
                  and snap["raw_sha256"] not in seen, tag(rec) + " receipt")
            seen.add(snap["raw_sha256"])
            if not rep:
                continue
            key = tag(rec), rep
            part = times[key]
            steps.update(check_round(snap, part, hist[key], trace, limit))
            rows.extend(part)
            spans.append(snap["duration_s"])
            cpu.append(snap["host_cpu"])
            nixl += sum(d["nixl_bytes"] for d in dec)
            for r in part:
                if r["kind"] == "short":
                    status[arm][load, rep, r["index"]] = r["passed"]
        loads[arm, load] = dict(stage=stages[arm], arm=arm, load=load, prefill_budget=budget,
                                decode_limit=limit, r1_s=spans[0], r2_s=spans[1],
                                **metrics(rows, sum(spans), steps, budget, limit),
                                cpu_busy_pct=stats.mean(cpu), nixl_gib=nixl / 2**30)

    results = {}
    for arm, stage in stages.items():
        group = [loads[arm, i] for i in (1, 2, 3)]
        common = {k: group[0][k] for k in ("stage", "arm", "prefill_budget", "decode_limit")}
        values = [{k: v for k, v in row.items() if k not in (*common, "load", "r1_s", "r2_s")}
                  for row in group]
        results[arm] = dict(**common, loads=3, **summarize(values))
    pairs = [compare(a, b, status, results) for a, b in
             (*zip(stages, list(stages)[1:]), ("rr", "wide"), ("rr", "triton"))]
    table("summary.csv", list(results.values()), args.write)
    table("loads.csv", sorted(loads.values(), key=lambda r: (r["stage"], r["load"])), args.write)
    table("pairs.csv", pairs, args.write)
    print("Stage   Short met    Short TTFT    TTFT      TPOT      E2E    Done/s  Good/s")
    for row in results.values():
        print("{stage:5}   {short_met:3}/{short_count}      {short_ttft_p95_ms:7.1f} "
              "{ttft_p95_ms:8.1f} {tpot_p95_ms:9.3f} {e2e_p95_ms:8.1f} "
              "{completion_rps:8.3f} {goodput_rps:7.3f}".format(**row))
    print(f"Verified {len(loads)} loads, {sum(r['count'] for r in results.values()):,} timed requests, "
          f"{sum(r['output_tokens'] for r in results.values()):,} output tokens.")


if __name__ == "__main__":
    main()
