# SPDX-License-Identifier: Apache-2.0
import io
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scripts.deployment import benchmark_inference as b
from scripts.deployment.diagnostics import sequence_diagnostic as diag
import torch


class TestSequenceDiagnostic(unittest.TestCase):
    def test_evidence(self):
        self.assertFalse(diag.evidence({})["fx_activity"])
        self.assertEqual(diag.evidence({})["replay"], "unknown")
        self.assertEqual(diag.evidence({}, 0)["replay"], "not_observed")
        self.assertEqual(diag.evidence({}, 4)["replay"], "observed")
        for key in ("fxgraph_cache_hit", "fxgraph_cache_miss"):
            self.assertTrue(diag.evidence({key: 1})["fx_activity"])

    def simulate(self, fail=False, activity=True, drift=False):
        stream = io.StringIO()
        args = b.BenchmarkConfig(
            use_trajectory=True,
            flat_e2e=True,
            warmup=10,
            seed=42,
            parity_atol=0.01,
            parity_rtol=0.01,
        )
        obs = [{"video": {"x": np.array([i])}, "state": {}} for i in range(11)]
        events = []
        counter = {}
        noise = torch.ones(1)

        def policy():
            head = NS(
                num_inference_timesteps=4, get_action_with_features=lambda x: {"action_pred": x}
            )
            return NS(
                model=NS(action_head=head),
                get_action=Mock(),
                embodiment_tag="test",
                processor=NS(decode_action=lambda x, *_: {"a": x}),
            )

        eager, compiled = policy(), policy()

        def sample(p, o, seed, noise_cpu=None):
            b.prepare_model_inputs(p, o)
            if p is compiled:
                self.assertIs(noise_cpu, noise)
                self.assertEqual(compiled.get_action.call_count, 10)
                events.append(int(o["video"]["x"][0]))
            x = torch.tensor([-0.5], dtype=torch.bfloat16)
            if fail and p is compiled and o is obs[0]:
                x -= 0.03125
            return noise, p.model.action_head.get_action_with_features(x=x)["action_pred"]

        def main(_):
            b.benchmark_backend(eager, obs, 1, 10, True, None)
            n, _ = b.run_action_head_parity_sample(eager, obs[0], 42)
            if activity:
                counter["fxgraph_cache_hit"] = 1

            def hook():
                b.run_action_head_parity_sample(compiled, obs[0], 42, noise_cpu=n)

            b.benchmark_backend(compiled, obs, 1, 10, True, None, after_warmup=hook)

        def inputs(p, o):
            return {"image": torch.as_tensor(o["video"]["x"]) + int(drift and p is compiled)}

        with (
            patch.object(b, "prepare_model_inputs", inputs),
            patch.object(b, "main", main),
            patch.object(b, "run_action_head_parity_sample", sample),
            patch.object(b.torch.cuda, "synchronize"),
            patch.object(b, "time") as clock,
        ):
            clock.perf_counter.side_effect = [0.0, 1.0, 2.0, 3.0]
            if fail or drift or not activity:
                with self.assertRaisesRegex(RuntimeError, "sequence or FX"):
                    diag.run(b, args, stream, lambda: counter)
                self.assertEqual(clock.perf_counter.call_count, 2)  # eager only
                self.assertEqual(compiled.get_action.call_count, 10)
            else:
                diag.run(b, args, stream, lambda: counter)
                self.assertEqual(clock.perf_counter.call_count, 4)
                self.assertEqual(compiled.get_action.call_count, 11)
        self.assertEqual(events, [0, 0, 10, 0])
        return stream.getvalue()

    def test_pass(self):
        self.assertTrue(json.loads(self.simulate().splitlines()[-1])["passed"])

    def test_drift(self):
        self.assertFalse(json.loads(self.simulate(drift=True).splitlines()[-2])["passed"])

    def test_missing_compile(self):
        self.assertFalse(json.loads(self.simulate(activity=False).splitlines()[-2])["passed"])

    def test_failure_survives_later_case(self):
        log = self.simulate(fail=True) + self.simulate() + "z" * 5000
        row = json.loads(log.splitlines()[0])
        self.assertEqual(len(row["noise_sha"]), 64)
        self.assertEqual(
            row["raw"]["examples"][0],
            dict(
                index=[0],
                reference=-0.5,
                value=-0.53125,
                signed=-0.03125,
                absolute=0.03125,
                threshold=0.015,
            ),
        )
        self.assertNotIn("reference", log[-900:])

    def test_decoded_contract(self):
        x = torch.tensor([1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "field"):
            diag.compare_decoded({"a": x}, {"b": x})
        with self.assertRaisesRegex(ValueError, "shape"):
            diag.compare_decoded({"a": x}, {"a": x.unsqueeze(0)})
        self.assertEqual(diag.compare_decoded({"a": x, "b": -x}, {"b": -x, "a": x})["failures"], 0)

    def test_bounded_examples(self):
        row = diag.compare(torch.zeros(20), torch.ones(20))
        self.assertEqual((row["failures"], len(row["examples"])), (20, 3))
