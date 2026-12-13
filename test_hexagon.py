# SPDX-License-Identifier: AGPL-3.0-only
"""Hardware-independent regression tests. Run with python -m unittest test_hexagon."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import convert_to_hexagon as converter
import geniex_exports as exports
import geniex_host as host
import hexagon_server as direct
import qualcomm_npu as qcom


class Key(dict):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class Registry:
    HKEY_LOCAL_MACHINE = "HKLM"

    @staticmethod
    def QueryValueEx(key, field):
        if field not in key:
            raise OSError
        return key[field], 1

    @staticmethod
    def OpenKey(parent, name):
        if name.endswith("other"):
            return Key(FriendlyName="Other NPU")
        if name.endswith("active"):
            return Key(DeviceDesc="@driver;Qualcomm Hexagon NPU", Driver="unreadable")
        raise OSError


class HexagonTests(unittest.TestCase):
    def test_kv_policy_is_scoped_to_the_measured_model_and_headroom(self):
        model = "unsloth/Qwen3-0.6B-GGUF:Q4_0"
        with patch.dict(os.environ, UNSLOTH_HEXAGON_KV="auto"):
            self.assertEqual(direct.cache_flags(model, 4096, 2.0),
                             ["--cache-type-k", "f16", "--cache-type-v", "f16"])
            self.assertEqual(direct.cache_flags(model, 8192, 2.0), [])
            self.assertEqual(direct.cache_flags(model, 4096, 0.8), [])
            self.assertEqual(direct.cache_flags("other/model:Q4_0", 4096, 8.0), [])
        with patch.dict(os.environ, UNSLOTH_HEXAGON_KV="inherit"):
            self.assertEqual(direct.cache_flags(model, 4096, 2.0), [])

    def test_new_models_need_full_placement_and_free_memory(self):
        for model, minimum, batch in (
            ("unsloth/Qwen3.5-2B-GGUF:Q4_0", 2.5, 1024),
            ("unsloth/Qwen3.5-4B-GGUF:Q4_0", 4.0, 1024),
            ("google/gemma-4-E2B-it-qat-q4_0-gguf:Q4_0", 4.5, 512),
        ):
            with self.subTest(model=model), patch.dict(os.environ, UNSLOTH_HEXAGON_KV="auto"):
                self.assertIn("f16", direct.cache_flags(model, 4096, minimum))
                self.assertEqual(direct.cache_flags(model, 4096, minimum - 0.01), [])
                self.assertEqual(direct.cache_flags(model, 4096, minimum, 2), [])
                self.assertEqual(direct.cache_flags(model, 8192, minimum), [])
                self.assertIn("f16", direct.cache_flags(model, 8192, minimum + 0.25))
                self.assertEqual(direct.cache_flags(model, 8193, 12), [])
                long_batch = 1024 if "Qwen3.5-4B" in model else 512
                self.assertEqual(direct.profile_batch(model, 8192, 8, -1), long_batch)
                self.assertEqual(direct.cache_flags(model.replace("Q4_0", "Q4_K_M"), 4096, 8), [])
                for free, expected in ((minimum, batch), (minimum - 0.01, 512)):
                    cmd = direct.command(sys.executable, Path("local.gguf"), model, 8080, 4096, -1, free)
                    self.assertEqual(cmd[cmd.index("--ubatch-size") + 1], str(expected))
            with patch.dict(os.environ, UNSLOTH_HEXAGON_KV="q8_0"):
                self.assertIn("q8_0", direct.cache_flags(model, 4096, 8))

    def test_model_switch_resamples_available_memory_only_after_unload(self):
        serving = host.Serving()
        low = {"total_ram_gb": 16, "avail_ram_gb": 1.5}
        ready = {"total_ram_gb": 16, "avail_ram_gb": 5}
        with patch.object(host, "detect_system_profile", side_effect=[low, low, ready]), \
                patch.object(host.time, "sleep") as sleep:
            self.assertEqual(serving.load_profile(Path("."), 2.58, 0), low)
            sleep.assert_not_called()
            serving.last_stop = host.time.monotonic()
            self.assertEqual(serving.load_profile(Path("."), 2.58, 0), ready)
            sleep.assert_called_once()
        with patch.object(host, "detect_system_profile", return_value=low), \
                patch.object(host.time, "sleep") as sleep:
            serving.last_stop = host.time.monotonic() - 6
            self.assertEqual(serving.load_profile(Path("."), 2.58, 0), low)
            serving.last_stop = host.time.monotonic()
            serving.supersede()
            self.assertEqual(serving.load_profile(Path("."), 2.58, 0), low)
            sleep.assert_not_called()

    @patch.dict(sys.modules, winreg=Registry)
    @patch.object(sys, "platform", "win32")
    def test_present_device_wins_even_if_driver_version_is_unreadable(self):
        ids = [r"PCI\VEN_1234\other", r"ACPI\QCOMFFFF\missing", r"ACPI\QCOMFFFF\active"]
        with patch.object(qcom, "_present_accelerators", return_value=ids):
            device = qcom.probe()
        self.assertEqual(device["device_node"], ids[-1])
        self.assertEqual(device["name"], "Qualcomm Hexagon NPU")
        self.assertIsNone(device["driver_version"])
        with patch.object(qcom, "_present_accelerators", return_value=ids[:1]):
            self.assertFalse(qcom.probe()["present"])

    @patch.object(sys, "platform", "win32")
    def test_empty_present_list_does_not_select_phantom_devices(self):
        with patch.dict(sys.modules, winreg=Registry), patch.object(
            qcom, "_present_accelerators", return_value=[]
        ), patch.object(qcom, "_registry_instances", side_effect=AssertionError):
            self.assertFalse(qcom.probe()["present"])

    def test_offload_evidence(self):
        self.assertTrue(direct.htp_buffer("load_tensors: HTP0 model buffer size = 366.89 MiB"))
        for line in ("HTP0: Hexagon", "HTP0-HOST model buffer size = 4.00 MiB",
                     "HTP0 model buffer size = 0.0 MiB", "HTP0 compute buffer size = 1.25 MiB"):
            self.assertFalse(direct.htp_buffer(line))

    def test_cache_and_command(self):
        with tempfile.TemporaryDirectory() as root:
            cache = Path(root)
            folder = cache / "models" / "org" / "model"
            folder.mkdir(parents=True)
            model = folder / "example.gguf"
            model.write_bytes(b"GGUF")
            manifest = folder / "geniex.json"
            for name in ("../example.gguf", "a/b.gguf", "C:example.gguf", "example.gguf"):
                manifest.write_text(json.dumps({"ModelFile": {"Q4_0": {"Name": name}}}))
                if name != model.name:
                    with self.assertRaises(ValueError):
                        direct.cached_gguf(cache, "org/model:Q4_0")
            self.assertEqual(direct.cached_gguf(cache, "org/model:Q4_0"), model.resolve())
            for checkpoint in ("../model:Q4_0", "org/model", "org/model:Q8_0"):
                with self.assertRaises(ValueError):
                    direct.cached_gguf(cache, checkpoint)
            cmd = direct.command(sys.executable, model, "org/model:Q4_0", 1234, 2048, -1)
            for arg, value in (("--host", "127.0.0.1"), ("--device", "HTP0"), ("--gpu-layers", "all"),
                               ("--ctx-size", "2048"), ("--flash-attn", "on"), ("--parallel", "1")):
                self.assertEqual(cmd[cmd.index(arg) + 1], value)
            with self.assertRaises(ValueError):
                direct.command(sys.executable, model, "org/model:Q4_0", 1234, 2048, 0)

    def test_pressure_and_fixed_context(self):
        profile = {"total_ram_gb": 16, "avail_ram_gb": 8}
        plan = host.plan_model_execution({"size": 9}, profile, 2048)
        self.assertEqual(plan["attempts"][0]["ngl"], 2)
        self.assertEqual(host.step_down_ctx_size(2048, 2048), 2048)
        self.assertFalse(host.plan_model_execution({"size": 9, "runtime": "qairt"}, profile)["ssd_offload"])

    def test_early_unload_and_newer_model(self):
        serving = host.Serving()
        first = serving.supersede()
        second = serving.supersede()
        self.assertFalse(serving.stop(first))
        self.assertTrue(serving.stop(second))

    def test_catalog_cache_avoids_restarting_geniex(self):
        with patch.object(host, "find_geniex_binary", return_value=Path(sys.executable)):
            cli = host.GenieX(Path("."))
        with patch.object(cli, "run", return_value=(0, '[{"name":"a"}]')) as run:
            self.assertEqual(cli.cached_models(), [{"name": "a"}])
            self.assertEqual(cli.cached_models(), [{"name": "a"}])
            self.assertEqual(run.call_count, 1)
            cli.invalidate_cache()
            cli.cached_models()
            self.assertEqual(run.call_count, 2)

    def test_catalog_handles_cli_noise(self):
        self.assertEqual(host._json_rows('[INFO] list\n[{"name":"a"}]\nwarning'), [{"name": "a"}])

    def test_moon_beam_presets_and_placement(self):
        with patch.object(host, "find_geniex_binary", return_value=Path(sys.executable)):
            cli = host.GenieX(Path("."))
        presets = [r for r in cli.curated_presets() if r["checkpoint"].startswith("tablinum/Moon-Beam-")]
        self.assertEqual(len({r["hf_repo"] for r in presets}), 6)
        self.assertEqual(len({host.safe_model_id(r["checkpoint"]) for r in presets}), 6)
        for row in presets:
            filename = Path(row["text_gguf"])
            self.assertTrue(exports.is_text_gguf(filename))
            self.assertEqual(exports.detect_quant_from_gguf(filename), row["checkpoint"].split(":")[1])
            self.assertEqual(round(row["weight_bytes"] / 1e9, 2), row["size_gb"])
        [third] = [p for p in presets if "Moon-Beam-3-" in p["checkpoint"]]
        self.assertEqual(third["n_layers"], 40)
        plan = host.plan_model_execution(dict(third, size=third["size_gb"]),
                                         {"total_ram_gb": 16, "avail_ram_gb": 8})
        self.assertEqual((plan["tier"], plan["ctx"]), ("hybrid_npu_ssd", 4096))

    def test_qwen4_guard_follows_runtime_not_folder_name(self):
        row = {"checkpoint": "tablinum/Moon-Beam-3-35B-A3B-GGUF:IQ1_S"}
        with tempfile.TemporaryDirectory() as root, patch.object(host, "find_geniex_binary", return_value=Path(sys.executable)):
            cli = host.GenieX(Path(root))
            with patch.dict(os.environ, UNSLOTH_HEXAGON_SERVER=str(Path(root) / "llama-server.exe")):
                library = Path(root) / "llama.dll"
                library.write_bytes(b"qwen4exp\x00qwen35\x00")
                self.assertIn("Qwen4", cli.runtime_error(row))
                library.write_bytes(b"qwen4exp\x00qwen35\x00qwen4\x00")
                self.assertIsNone(cli.runtime_error(row))

    def test_exact_weight_pull_and_manifest(self):
        row = next(r for r in json.loads(Path(host._MODELS_JSON).read_text())["models"]
                   if "Moon-Beam-2-8B-A1B-GGUF" in r["checkpoint"])
        with tempfile.TemporaryDirectory() as root, patch("huggingface_hub.hf_hub_download") as download:
            cache = Path(root)
            repo = row["checkpoint"].split(":")[0]
            dest = cache / "models" / repo
            dest.mkdir(parents=True)
            source = dest / row["text_gguf"]
            source.write_bytes(b"GGUF")
            download.return_value = source
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                exports.pull_text_gguf(cache, row, lambda _: None)
            self.assertFalse((dest / "geniex.json").exists())
            exports.pull_text_gguf(cache, dict(row, weight_bytes=4), lambda _: None)
            kwargs = download.call_args.kwargs
            self.assertEqual((kwargs["repo_id"], kwargs["filename"], kwargs["revision"]),
                             (repo, "Moon-Beam-2-8B-A1B-IQ4_XS.gguf", row["revision"]))
            self.assertEqual(kwargs["local_dir"], dest)
            files = json.loads((dest / "geniex.json").read_text())["ModelFile"]
            self.assertEqual(files["IQ4_XS"]["Name"], source.name)

    def test_pull_checks_cache_volume_even_with_preallocation(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, GENIEX_DATADIR=root), \
                patch.object(host, "find_geniex_binary", return_value=Path(sys.executable)), \
                patch.object(host.shutil, "disk_usage") as usage:
            cli = host.GenieX(Path("."))
            row = {"checkpoint": "org/test:IQ1_S", "text_gguf": "test.gguf", "weight_bytes": 100}
            usage.return_value.free = 60
            with self.assertRaisesRegex(ValueError, "test.gguf"):
                cli.check_pull_space(row)
            usage.assert_called_with(Path(root))
            folder = Path(root) / "models" / "org" / "test"
            folder.mkdir(parents=True)
            (folder / "test.gguf").write_bytes(b"a" * 100)
            with self.assertRaisesRegex(ValueError, "test.gguf"):
                cli.check_pull_space(row)
            usage.return_value.free = 100
            cli.check_pull_space(row)
            usage.assert_called_with(folder)

    def test_moon_beam_imports_skip_loop_and_companions_before_download(self):
        with patch.object(converter, "download_hf_file") as download, patch("sys.stderr"):
            for name in ("Moon-Beam-2-8B-A1B-Q4_K_M-LOOP.gguf", "Moon-Beam-2-8B-A1B-Q4_K_M-LOOP-copy.gguf", "Moon-Beam-8B-A1B-MTP-Q4_K_M.gguf",
                         "Moon-Beam-3-35B-A3B-Q8_0-00001-of-00002.gguf", "mmproj-F16.gguf"):
                with self.assertRaises(SystemExit):
                    converter.main(["--hf-repo", "tablinum/example", "--hf-file", name])
            download.assert_not_called()
        self.assertTrue(exports.can_register_quant(Path("Moon-Beam-3-35B-A3B-LB-IQ1_S.gguf"), "IQ1_S"))
        self.assertFalse(exports.can_register_quant(Path("other-IQ1_S.gguf"), "IQ1_S"))

    def test_matching_names_in_different_directories_keep_distinct_ids(self):
        with tempfile.TemporaryDirectory() as root:
            cache = Path(root) / "cache"
            paths = [Path(root) / name / "shared" / "model-Q4_0.gguf" for name in ("one", "two")]
            self.assertEqual(len({exports._export_repo(cache, p, "Q4_0") for p in paths}), 2)

    def test_companions_and_overlapping_exports(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, UNSLOTH_STUDIO_HOME=root):
            folder = Path(root) / "exports" / "shared"
            folder.mkdir(parents=True)
            for name in ("A", "B", "mtp-A", "eagle3-B", "mmproj-A"):
                (folder / f"{name}-Q4_0.gguf").write_bytes(b"GGUF")
            cache = Path(root) / "cache"
            self.assertEqual(exports.scan_studio_exports(cache), 2)
            self.assertEqual(exports.scan_studio_exports(cache), 2)
            self.assertEqual(len(list(cache.glob("models/studio-export/*/geniex.json"))), 2)


if __name__ == "__main__":
    unittest.main()
