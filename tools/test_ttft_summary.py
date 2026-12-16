"""CPU checks using the public replay selection and synthetic measurements."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "benchmarks/sharegpt"
sys.path.insert(0, str(HERE))
import ttft
import ttft_summary as summary
from replay_bench import save


def workload():
    # Only public lengths and opaque hashes. No token IDs or corpus are needed.
    data = json.loads((HERE / "selection.json").read_bytes())
    with (ROOT / "results/short-ttft-8rps/workload.csv").open(encoding="utf-8", newline="") as f:
        schedule = list(csv.DictReader(f))
    for (idx, *values), sample in zip(data["requests"], schedule, strict=True):
        keys = [k for k in data["layouts"][idx] if k not in ("ids", "source_id")]
        row = dict(zip(keys, values, strict=True))
        if (row["index"], row["kind"], row["output"], row["offset_s"] * .75) != (
                int(sample["index"]), sample["kind"], int(sample["output_tokens"]), float(sample["offset_s"])):
            raise ValueError("Public workload and frozen selection differ")
        row.update(offset_s=float(sample["offset_s"]), prompt_tokens=int(sample["prompt_tokens"]),
                   planned_output=int(sample["output_tokens"]))
        yield {k: row[k] for k in summary.FIELDS}


def receipt(stage, load, repeat):
    salt = sha256(f"{stage}-{load}-{repeat}".encode()).hexdigest()[:32]
    stage = int(ttft.stage_id(stage)[0])
    policy = "round_robin" if stage < 3 else "least_inflight"
    decode = "round_robin" if stage < 4 else "least_inflight"
    cfg = dict(routing_policy=policy, decode_route=decode, prefill_prefix_aware=stage >= 3,
               protect_short_prefill=False, selective_lmcache=False, eta_prefill_budget=2048 if stage >= 3 else 0)
    requests = []
    for spec in workload():
        i = spec["index"]
        rid = f"ab-{salt[:16]}-{i:03d}"
        route = {"x-request-id": rid, "x-routing-policy": policy, "x-decode-policy": decode,
                 "x-prefill-replica": str(21001 + i % 2), "x-decode-replica": str(21003 + i % 2),
                 "x-kv-blocks": "1"}
        count = spec["planned_output"]
        ttft_ms = (2500, 300, 310)[repeat] + load - 1
        # The first ID arrives before the first visible text. A final stream
        # trailer arrives after the last ID. Only token ID events define TPOT.
        first = ttft_ms - 1
        last = first + (count - 1) * 10
        e2e = last + 2
        send = 50.0 + spec["offset_s"]
        requests.append(dict(**spec, request_id=rid, route=route, http=200, error=None,
                             finish="length", received_done=True, sent=send, done=send + e2e / 1000,
                             actual_offset_s=spec["offset_s"], ttft_ms=ttft_ms, e2e_ms=e2e, output_tokens=count,
                             usage=dict(prompt_tokens=spec["prompt_tokens"], completion_tokens=count),
                             token_events=[[first, 1], [last, count - 1]], first_token_ms=first,
                             server_metrics=dict(queue_time_ms=25)))
    kv = {str(port): dict(zip(summary.TRANSFER, [1, 0, 0])) for port in (21003, 21004)}
    return dict(manifest_sha256=summary.TRACE_SHA, schedule_sha256=summary.SCHEDULE_SHA,
                protocol=summary.PROTOCOL, model="deepseek-v4-flash-mxfp4", source_rate=6,
                rate=8, slo_ms=summary.SLO, repeat=repeat, phase="measured" if repeat else "warmup",
                count=300, lag_samples=300, lag_max_ms=0, valid_generator=True, epoch=50.0,
                transfer_ok=True, kv_counters=kv, drain=dict(active=0, eta_samples=200 if stage >= 3 else 0),
                salt=salt, code_sha256={k: "a" * 64 for k in summary.CODE}, requests=requests,
                arm="prefix" if stage >= 3 else "rr", policy=policy, gateway_config=cfg,
                end_to_drain_s=max(37.5, max(r["done"] for r in requests) - 50.0))


def fleet(root, stage, load):
    folder = root / f"stage-{stage}-load-{load}"
    folder.mkdir()
    plan, _, _, _, flags = ttft.Experiment(stage).build(21000, list("01234567"), folder)
    save(folder / "fleet.json", dict(stage=folder.name, flags=flags, services=[vars(s) for s in plan]))
    (folder / "DONE").touch()
    return folder


class TestSummary(unittest.TestCase):
    def test_full_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for load in range(1, 4):
                folder = fleet(root, 3, load)
                for repeat in range(3):
                    save(folder / f"r{repeat}/repeat-{repeat}.json.gz", receipt(3, load, repeat))
            text = summary.report(root, [3], 3)
            self.assertIn("| 3 | 159/954 | 426/426 | 420/420 |", text)
            self.assertIn("311.0 ± 1.0", text)
            self.assertIn("| 3 / 第 1 次 | 159/318 |", text)
            self.assertIn("10.000 ± 0.000", text)
            first = root / "stage-3-load-1"
            values = summary.load_metrics(first, 3, set(), {})
            duration = sum(receipt(3, 1, i)["end_to_drain_s"] for i in (1, 2))
            self.assertGreater(duration, 75)
            self.assertAlmostEqual(values["completion_rps"], 600 / duration)
            self.assertAlmostEqual(values["goodput_rps"], (159 + 142 + 140) / duration)
            with self.assertRaisesRegex(ValueError, "duplicate stage"):
                summary.report(root, [3, 3], 3)
            with self.assertRaisesRegex(ValueError, "duplicate stage"):
                summary.report(root, ["2a", 2], 3)
            (first / "DONE").unlink()
            with self.assertRaisesRegex(ValueError, "missing DONE"):
                summary.report(root, [3], 1)

    def test_all_plans(self):
        with tempfile.TemporaryDirectory() as tmp:
            for stage in ttft.STAGES:
                folder = fleet(Path(tmp), stage, 1)
                flags, ports = summary.fleet_config(folder, stage)
                summary.check_round(receipt(stage, 1, 0), 0, flags, ports, set())

    def test_reject_stale_decode_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = fleet(Path(tmp), "2B", 1)
            path = folder / "fleet.json"
            data = summary.read(path)
            args = next(w["argv"] for w in data["services"] if w["name"] == "decode2")
            for obj, key, value in [
                (data["flags"], "decode_limit", 4),
                (args, args.index("--max-num-seqs") + 1, "4"),
                (args, args.index("--compilation-config") + 1, json.dumps(dict(
                    cudagraph_mode="FULL_DECODE_ONLY", cudagraph_capture_sizes=[1, 2, 3, 4],
                    max_cudagraph_capture_size=4))),
                (args, args.index("--custom-histogram-buckets") + 1, "{}"),
            ]:
                with self.subTest(key=key):
                    old = obj[key]
                    obj[key] = value
                    save(path, data)
                    with self.assertRaisesRegex(ValueError, "unexpected"):
                        summary.fleet_config(folder, "2B")
                    obj[key] = old

    def test_reject_inconsistent_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            flags, ports = summary.fleet_config(fleet(Path(tmp), 8, 1), 8)
            block = receipt(8, 1, 1)
            salts = set()
            summary.check_round(block, 1, flags, ports, salts)
            with self.assertRaisesRegex(ValueError, "repeated cache salt"):
                summary.check_round(block, 1, flags, ports, salts)
            r = block["requests"][0]
            for obj, key, value in [
                (block, "rate", 6), (block, "phase", "warmup"), (block, "manifest_sha256", "f" * 64),
                (block, "schedule_sha256", "f" * 64), (block, "end_to_drain_s", 37.5),
                (block["kv_counters"]["21003"], summary.TRANSFER[0], 0),
                (r, "offset_s", .01), (r, "prompt_hash", "f" * 64), (r, "received_done", False),
                (r, "token_events", []), (r, "e2e_ms", 0), (r["route"], "x-decode-policy", "round_robin"),
            ]:
                with self.subTest(key=key):
                    previous = obj[key]
                    obj[key] = value
                    with self.assertRaises(ValueError):
                        summary.check_round(block, 1, flags, ports, set())
                    obj[key] = previous


if __name__ == "__main__":
    unittest.main()
