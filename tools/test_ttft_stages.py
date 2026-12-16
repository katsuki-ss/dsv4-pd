"""CPU checks for the 8 req/s experiment, independent of vLLM and weights."""
import errno
import gzip
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

BENCH = Path(__file__).resolve().parents[1] / "benchmarks/sharegpt"
sys.path.insert(0, str(BENCH))
import ttft

RESULTS = BENCH.parents[1] / "results/short-ttft-8rps"


def value(argv, name):
    return argv[argv.index(name) + 1]


class Plans(unittest.TestCase):
    def test_wait_only_for_tcp_port_reuse(self):
        with patch.object(ttft.stage.launch, "check_resources") as check, patch.object(ttft.time, "sleep") as sleep:
            check.side_effect = [OSError(errno.EADDRINUSE, "port in use"), None]
            ttft.check_available(list("01234567"), 25320)
            self.assertEqual(check.call_count, 2)
            sleep.assert_called_once_with(2)
            check.side_effect = RuntimeError("GPU occupied")
            with self.assertRaisesRegex(RuntimeError, "GPU occupied"):
                ttft.check_available(list("01234567"), 25320)
            self.assertEqual(sleep.call_count, 1)

    def test_series(self):
        protocol = json.loads((RESULTS / "protocol.json").read_bytes())
        expected = [(protocol["stage_ids"][item[:-1]], int(item[-1])) for item in protocol["order"]]
        actual = [(s, i) for i, order in enumerate(ttft.SERIES["main"], 1) for s in order]
        self.assertEqual(actual, expected)
        self.assertEqual(len(actual), 27)
        for series, arms in [("main", set(ttft.STAGES)), ("prefill", {"5", "6", "7"}), ("decode", {"7", "8"})]:
            passes = ttft.SERIES[series]
            self.assertEqual(len(passes), 3)
            for order in passes:
                self.assertEqual(set(order), arms)
                self.assertEqual(len(order), len(arms))

    def test_stage_names(self):
        self.assertEqual(ttft.stage_id(2), "2A")
        self.assertEqual(ttft.stage_id("2b"), "2B")
        with self.assertRaises(ValueError):
            ttft.Experiment("2C")

    def test_independent_switches(self):
        with gzip.open(RESULTS / "receipts.json.gz", "rt", encoding="utf-8") as f:
            receipts = json.load(f)
        for key in ttft.STAGES:
            with self.subTest(stage=key), tempfile.TemporaryDirectory() as td:
                exp = ttft.Experiment(key)
                n = int(key[0])
                plan, workers, gateway, kernel, flags = exp.build(25320, list("01234567"), Path(td))
                loads = [item for item in receipts if item["stage"] == key]
                self.assertEqual(len(loads), 3)
                for item in loads:
                    self.assertEqual({k: flags[k] for k in item["flags"]}, item["flags"])
                self.assertEqual(len(plan), 5)
                self.assertEqual(len(workers), 4)
                self.assertEqual(bool(kernel), n >= 5)
                self.assertEqual(flags["gateway_policy"], "rr" if n < 3 else "prefix")
                self.assertFalse(flags["shared_cpu"] or flags["hadamard"])
                self.assertIn("--no-short-protection", gateway.argv)
                self.assertEqual("--prefill-prefix-aware" in gateway.argv, n >= 3)
                self.assertEqual("--eta-prefill-budget" in gateway.argv, n >= 3)
                self.assertEqual(value(flags["replay_args"], "--rate"), "8")
                self.assertEqual(value(flags["replay_args"], "--eta-prefill-budget"), "2048" if n >= 3 else "0")
                for argv in [gateway.argv, flags["replay_args"]]:
                    self.assertEqual(value(argv, "--decode-routing-policy"),
                                     "round_robin" if n < 4 else "least_inflight")
                for worker in workers:
                    pre = worker.name.startswith("prefill")
                    cmd = worker.argv
                    self.assertEqual(value(cmd, "--max-num-batched-tokens"), "2048" if pre and n > 1 else "512")
                    self.assertEqual(value(cmd, "--tensor-parallel-size"), "2")
                    limit = 4 if pre or key in ("1", "2A") else 8
                    self.assertEqual(value(cmd, "--max-num-seqs"), str(limit))
                    graph = json.loads(value(cmd, "--compilation-config"))
                    self.assertEqual(graph["cudagraph_capture_sizes"], list(range(1, limit + 1)))
                    self.assertEqual(graph["max_cudagraph_capture_size"], limit)
                    self.assertEqual("--custom-histogram-buckets" in cmd, not pre)
                    if not pre:
                        self.assertEqual(json.loads(value(cmd, "--custom-histogram-buckets")),
                                         {"iteration_tokens": [*range(1, 33), 64, 128, 256, 512]})
                    self.assertEqual(value(cmd, "--kv-cache-dtype"), "fp8")
                    self.assertIn("--no-disable-hybrid-kv-cache-manager", cmd)
                    self.assertIn("--enable-chunked-prefill", cmd)
                    self.assertIn("--enable-prefix-caching", cmd)
                    self.assertEqual("--worker-cls" in cmd, not pre and n >= 5)
                    self.assertEqual("--enable-expert-parallel" in cmd, n >= 6 if pre else n == 8)
                    self.assertNotIn("--enable-eplb", cmd)
                    self.assertEqual("--worker-extension-cls" in cmd, pre and n >= 7)
                    env = {"PYTHONPATH": "original"}
                    exp.environment(worker, env)
                    if pre and n >= 7:
                        self.assertEqual(env["DSV4_COACT_SHA256"], ttft.LAYOUT_SHA)
                        self.assertEqual(env["PYTHONPATH"].split(os.pathsep)[-1], "original")
                    else:
                        self.assertEqual(env, {"PYTHONPATH": "original"})

    def test_incomplete_capture_fails(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exp = ttft.Experiment(5)
            for i in range(3):
                (d / f"r{i}").mkdir()
                with gzip.open(d / f"r{i}/repeat-{i}.json.gz", "wt") as f:
                    json.dump(dict(rate=8, gateway_config={"decode_route": "least_inflight"},
                                   drain={"eta_samples": 4}, salt=str(i)), f)
            path = d / "kernel-capture.json"
            capture = dict(capture_sizes=list(range(1, 9)), captured_layer_batch_rank_combinations=1376,
                           native_fallbacks=0)
            path.write_text(json.dumps(capture))
            exp.verify(d)
            for key, bad in (("capture_sizes", [1, 2, 3, 4]), ("captured_layer_batch_rank_combinations", 688),
                             ("native_fallbacks", 1)):
                path.write_text(json.dumps({**capture, key: bad}))
                with self.assertRaisesRegex(RuntimeError, "capture"):
                    exp.verify(d)

    def test_missing_rank_and_reused_cache_fail(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            exp = ttft.Experiment(7)
            for name in ["prefill1", "prefill2"]:
                (d / (name + ".log")).write_text("".join(
                    f"COACT_READY ep_rank={i}/2 layers=43 local=128 tensors=33024 "
                    f"sha256={ttft.LAYOUT_SHA} runtime_rearrangement=disabled\n" for i in range(2)))
            for i in range(3):
                (d / f"r{i}").mkdir()
                with gzip.open(d / f"r{i}/repeat-{i}.json.gz", "wt") as f:
                    json.dump(dict(rate=8, gateway_config={"decode_route": "least_inflight"},
                                   drain={"eta_samples": 4}, salt="reused"), f)
            with self.assertRaisesRegex(RuntimeError, "salt"):
                exp.verify(d)
            (d / "prefill1.log").write_text("")
            with self.assertRaisesRegex(RuntimeError, "rank"):
                exp.verify(d)


if __name__ == "__main__":
    unittest.main()
