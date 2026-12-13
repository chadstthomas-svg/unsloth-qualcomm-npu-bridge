# SPDX-License-Identifier: AGPL-3.0-only
"""Exercise the benchmark's streaming and placement checks without a device."""

import json
import unittest

import httpx

import benchmark_hexagon as bench


class BenchmarkTests(unittest.TestCase):
    model = "unsloth/Qwen3.5-2B-GGUF:Q4_0"

    def client(self, timings, *, ctx=4096, finish=True, content="31"):
        info = {"device": "npu", "transport": "llama-server", "ngl": -1}

        def handle(request):
            if request.url.path == "/v1/load":
                return httpx.Response(200, json=info)
            if request.url.path == "/v1/health":
                loaded = {**info, "checkpoint": self.model, "recipe_options": {"ctx_size": ctx}}
                return httpx.Response(200, json={"all_models_loaded": [loaded]})
            self.assertEqual(request.url.path, "/v1/chat/completions")
            self.assertFalse(json.loads(request.content)["think"])
            rows = [{"choices": [{"delta": {"content": content}}]}]
            if finish:
                rows.append({"choices": [{"finish_reason": "length"}], "timings": timings})
            stream = "".join(f"data: {json.dumps(row)}\n\n" for row in rows)
            return httpx.Response(200, text=stream + "data: [DONE]\n\n")

        return httpx.Client(base_url="http://test", transport=httpx.MockTransport(handle))

    def test_moon_beam_sampling_is_model_specific(self):
        self.assertEqual(bench.sampling(self.model), {"temperature": 0})
        second = bench.sampling("tablinum/Moon-Beam-2-8B-A1B-GGUF:IQ4_XS")
        self.assertEqual((second["temperature"], second["top_p"], second["top_k"]), (1, .95, 20))
        third = bench.sampling("tablinum/Moon-Beam-3-35B-A3B-GGUF:IQ1_S")
        self.assertEqual((third["temperature"], third["top_p"], third["min_p"]), (.7, .8, 0))

    def test_native_decode_rate_only(self):
        timings = {"predicted_n": 32, "predicted_per_second": 12.5}
        with self.client(timings) as client:
            result = bench.benchmark(client, self.model, 4096, 2, "llama-server")
            self.assertNotIn("median_decode_tps", result)
        with self.client({**timings, "prompt_n": 622}) as client:
            result = bench.benchmark(client, self.model, 4096, 2, "llama-server")
            self.assertEqual(result["median_decode_tps"], 12.5)
            self.assertEqual(len(result["samples"]), 2)

    def test_reject_partial_or_empty_response(self):
        for kwargs in ({"finish": False}, {"content": ""}):
            with self.client({}, **kwargs) as client, self.assertRaises(RuntimeError):
                bench.sample(client, self.model, 0)

    def test_inventory_requires_the_retrieved_value_in_visible_text(self):
        self.assertEqual(bench.inventory_prompt(1).count("WILLOW"), 1)
        with self.client({}, content="The code is Willow.") as client:
            self.assertTrue(bench.sample(client, self.model, 0, inventory=True)["found_code"])
        with self.client({}, ctx=8192, content="WILLOWBROOK") as client:
            result = bench.benchmark(client, self.model, 8192, 2, "llama-server", inventory=True)
            self.assertEqual(result["retrieval_hits"], 0)
            self.assertIn("project code", result["error"])
            self.assertEqual(len(result["samples"]), 2)

    def test_direct_only_runs_the_requested_profiles(self):
        self.assertEqual(bench.profiles(True, False), [("llama-server", "auto")])
        sweep = [("llama-server", "q8_0"), ("llama-server", "f16")]
        self.assertEqual(bench.profiles(True, True), sweep)
        self.assertEqual(bench.profiles(False, True), [("geniex", ""), *sweep])

    def test_reject_changed_context(self):
        with self.client({}, ctx=2048) as client, self.assertRaisesRegex(RuntimeError, "context"):
            bench.benchmark(client, self.model, 4096, 1, "llama-server")

    def test_load_failure_preserves_plain_text_diagnostic(self):
        transport = httpx.MockTransport(lambda request: httpx.Response(500, text="Out of memory"))
        with httpx.Client(base_url="http://test", transport=transport) as client:
            with self.assertRaisesRegex(RuntimeError, "Out of memory"):
                bench.benchmark(client, self.model, 4096, 1, "llama-server")


if __name__ == "__main__":
    unittest.main()
