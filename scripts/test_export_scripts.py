"""Offline checks for the standalone Core ML model export scripts.

The suite never accesses the network and never downloads model weights. Runtime
integration tests are skipped gracefully when optional packages are not installed in
the active Python interpreter.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import io
from contextlib import redirect_stderr, redirect_stdout
import py_compile
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import export_dinov2_coreml as dino
import export_foundationpose_onnx as fp
import export_models

SCRIPTS = [
    SCRIPT_DIR / "export_foundationpose_onnx.py",
    SCRIPT_DIR / "export_dinov2_coreml.py",
    SCRIPT_DIR / "export_models.py",
    SCRIPT_DIR / "test_export_scripts.py",
]


def _has_modules(*names: str) -> bool:
    return all(importlib.util.find_spec(name) is not None for name in names)


class StaticScriptTests(unittest.TestCase):
    def test_scripts_compile(self):
        with tempfile.TemporaryDirectory() as directory:
            for index, script in enumerate(SCRIPTS):
                with self.subTest(script=script.name):
                    py_compile.compile(
                        str(script),
                        cfile=str(Path(directory) / f"{index}.pyc"),
                        doraise=True,
                    )

    def test_cli_help(self):
        expectations = {
            SCRIPTS[0]: [
                "--onnx-dir",
                "--out-dir",
                "--download",
                "--only",
                "--skip-b16",
                "--verify",
            ],
            SCRIPTS[1]: [
                "--out-dir",
                "--out-name",
                "--height",
                "--width",
                "--backbone",
                "--skip-verify",
            ],
            SCRIPTS[2]: [
                "--out-dir",
                "--onnx-dir",
                "--skip-dinov2",
                "--skip-foundationpose",
                "--skip-b16",
                "--dry-run",
            ],
        }
        for script, flags in expectations.items():
            with self.subTest(script=script.name):
                result = subprocess.run(
                    [sys.executable, str(script), "--help"],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    cwd=str(SCRIPT_DIR),
                )
                self.assertEqual(result.returncode, 0, msg=result.stderr)
                for flag in flags:
                    self.assertIn(flag, result.stdout)

    def test_export_models_dry_run_lists_all_five_bundles(self):
        with tempfile.TemporaryDirectory() as directory:
            out_dir = Path(directory) / "CoreML"
            onnx_dir = Path(directory) / "onnx-cache"
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "export_models.py"),
                    "--dry-run",
                    "--out-dir",
                    str(out_dir),
                    "--onnx-dir",
                    str(onnx_dir),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(SCRIPT_DIR),
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            output = result.stdout
            self.assertIn("export_foundationpose_onnx.py", output)
            self.assertIn("export_dinov2_coreml.py", output)
            self.assertIn("--download", output)
            for bundle in export_models.FOUNDATIONPOSE_OUTPUTS + [export_models.DINOV2_OUTPUT]:
                self.assertIn(bundle, output)
            self.assertIn(export_models.NOTICE, output)
            self.assertFalse(out_dir.exists())
            self.assertFalse(onnx_dir.exists())

    def test_export_models_dry_run_respects_skip_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "export_models.py"),
                    "--dry-run",
                    "--skip-b16",
                    "--skip-dinov2",
                    "--out-dir",
                    str(Path(directory) / "CoreML"),
                ],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(SCRIPT_DIR),
            )
            self.assertEqual(result.returncode, 0, msg=result.stderr)
            self.assertIn("FoundationPoseRefine.mlpackage", result.stdout)
            self.assertNotIn("FoundationPoseRefine_B16.mlpackage", result.stdout)
            self.assertNotIn("DINOv2Small.mlpackage", result.stdout)
            self.assertNotIn("export_dinov2_coreml.py", result.stdout)

            skipped = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_DIR / "export_models.py"),
                    "--dry-run",
                    "--skip-dinov2",
                    "--skip-foundationpose",
                ],
                capture_output=True,
                text=True,
                timeout=60,
                cwd=str(SCRIPT_DIR),
            )
            self.assertEqual(skipped.returncode, 0, msg=skipped.stderr)
            self.assertIn("Nothing to export", skipped.stdout)


class ProvenanceTests(unittest.TestCase):
    def test_pinned_release_metadata(self):
        self.assertEqual(fp.PINNED["repository"], "nvidia/foundationpose")
        self.assertEqual(
            fp.PINNED["revision"], "18d8309afc9790cddc03a1d50bc69954dc058693"
        )
        self.assertEqual(
            fp.PINNED["url_template"],
            "https://huggingface.co/nvidia/foundationpose/resolve/{revision}/{filename}",
        )
        self.assertEqual(
            fp.PINNED["files"],
            {
                "refiner_net.onnx": {
                    "sha256": "4a4445d2506b1bfc0a8d62fa80f8780a7e37bb0df13bb09aa5dd04a03bf0c954",
                    "size": 68158609,
                },
                "score_net.onnx": {
                    "sha256": "bb7208919557560ecb0e10a30612821f0025a2578190b17677bdf3653514a48d",
                    "size": 63910103,
                },
            },
        )
        self.assertEqual(
            fp.NOTICE,
            "Licensed by NVIDIA Corporation under the NVIDIA Open Model License",
        )
        self.assertEqual(fp.DEFAULT_ONNX_DIR, Path("onnx-cache"))
        self.assertEqual(fp.DEFAULT_OUT_DIR, Path("CoreML"))
        self.assertEqual(dino.DEFAULT_OUT_DIR, Path("CoreML"))
        self.assertEqual(dino.DEFAULT_OUT_NAME, "DINOv2Small.mlpackage")

    def test_sha256_helper(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "payload.bin"
            payload = b"synthetic fixture"
            path.write_bytes(payload)
            self.assertEqual(fp._sha256(path), hashlib.sha256(payload).hexdigest())

    def test_digest_rejects_modified_file(self):
        with tempfile.TemporaryDirectory() as directory:
            filename = "refiner_net.onnx"
            path = Path(directory) / filename
            payload = b"synthetic fixture"
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            with patch.dict(
                fp.PINNED["files"],
                {filename: {"sha256": digest, "size": len(payload)}},
            ):
                self.assertEqual(fp.verified_digest(path), digest)
                path.write_bytes(b"x" * len(payload))
                with self.assertRaisesRegex(ValueError, "pinned ONNX release"):
                    fp.verified_digest(path)

    def test_verify_sources_reports_missing_and_mismatch(self):
        payload = b"synthetic fixture"
        digest = hashlib.sha256(payload).hexdigest()
        with tempfile.TemporaryDirectory() as directory, patch.dict(
            fp.PINNED["files"],
            {"refiner_net.onnx": {"sha256": digest, "size": len(payload)}},
            clear=True,
        ):
            path = Path(directory) / "refiner_net.onnx"
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertFalse(fp.verify_sources(Path(directory)))
            self.assertIn("[missing]", stream.getvalue())

            path.write_bytes(payload)
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertTrue(fp.verify_sources(Path(directory)))
            self.assertIn("[ok]", stream.getvalue())

            path.write_bytes(b"corrupted")
            stream = io.StringIO()
            with redirect_stdout(stream):
                self.assertFalse(fp.verify_sources(Path(directory)))
            self.assertIn("[mismatch]", stream.getvalue())

    def test_write_notice_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = fp.write_notice(Path(directory))
            self.assertEqual(path.name, "NOTICE.txt")
            text = path.read_text()
            self.assertIn(fp.NOTICE, text)
            self.assertIn("NVIDIA Open Model License", text)
            self.assertIn(fp.PINNED["revision"], text)

    def test_build_plan_and_only_modes(self):
        all_steps = fp.build_plan("all", skip_b16=False)
        self.assertEqual(
            all_steps,
            [
                ("refiner_net.onnx", "Refine", False),
                ("refiner_net.onnx", "Refine", True),
                ("score_net.onnx", "ScoreFeature", False),
                ("score_net.onnx", "ScoreCross", False),
            ],
        )
        self.assertEqual(len(fp.build_plan("all", skip_b16=True)), 3)
        self.assertEqual(fp.build_plan("refine", skip_b16=True), [("refiner_net.onnx", "Refine", False)])
        self.assertEqual(fp.build_plan("score-feature", skip_b16=False), [("score_net.onnx", "ScoreFeature", False)])
        self.assertEqual(fp.build_plan("score-cross", skip_b16=False), [("score_net.onnx", "ScoreCross", False)])

    def test_dinov2_module_surface(self):
        self.assertTrue(callable(dino.ANESafeViTAttention))
        self.assertTrue(callable(dino.DINOv2SmallCoreML))
        self.assertEqual(
            dino.BACKBONE_CHOICES, ["dinov2_vits14", "dinov2_vits14_reg"]
        )
        parameters = inspect.signature(dino.export_dinov2).parameters
        for name in ("img_h", "img_w", "out_name", "backbone_name", "out_dir", "skip_verify"):
            self.assertIn(name, parameters)
        self.assertEqual(parameters["out_name"].default, "DINOv2Small.mlpackage")
        self.assertEqual(parameters["backbone_name"].default, "dinov2_vits14_reg")

    def test_dinov2_pinned_release_metadata(self):
        self.assertEqual(dino.PINNED["repository"], "facebookresearch/dinov2")
        self.assertRegex(dino.PINNED["revision"], r"^[0-9a-f]{40}$")
        self.assertIn("{revision}", dino.PINNED["archive_url_template"])
        self.assertRegex(dino.PINNED["archive"]["sha256"], r"^[0-9a-f]{64}$")
        self.assertGreater(dino.PINNED["archive"]["size"], 0)

        seen_digests = set()
        for backbone in dino.BACKBONE_CHOICES:
            with self.subTest(backbone=backbone):
                entry = dino.PINNED["weights"][backbone]
                self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")
                self.assertGreater(entry["size"], 0)
                self.assertTrue(entry["filename"].endswith(".pth"))
                self.assertTrue(entry["url"].startswith("https://"))
                seen_digests.add(entry["sha256"])
        self.assertEqual(len(seen_digests), len(dino.BACKBONE_CHOICES))

        source = (SCRIPT_DIR / "export_dinov2_coreml.py").read_text()
        self.assertNotIn("trust_repo=True", source)

    def test_dinov2_verified_digest_rejects_modified_digest_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weights.pth"
            payload = b"synthetic dinov2 weights"
            path.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            self.assertEqual(
                dino.verified_digest(path, digest, len(payload)),
                digest,
            )

            # Same size, different contents (SHA-256 mismatch)
            path.write_bytes(b"x" * len(payload))
            with self.assertRaisesRegex(ValueError, "does not match"):
                dino.verified_digest(path, digest, len(payload))

            # Different size
            path.write_bytes(payload + b"!")
            with self.assertRaisesRegex(ValueError, "does not match"):
                dino.verified_digest(path, digest, len(payload))

    def test_export_models_build_commands(self):
        import argparse

        args = argparse.Namespace(
            out_dir=Path("CustomCoreML"),
            onnx_dir=Path("CustomONNX"),
            skip_dinov2=False,
            skip_foundationpose=False,
            skip_b16=True,
        )
        commands = export_models.build_commands(args)
        self.assertEqual([label for label, _, _ in commands], ["FoundationPose", "DINOv2"])
        fp_cmd = commands[0][1]
        self.assertIn("--download", fp_cmd)
        self.assertIn("--skip-b16", fp_cmd)
        self.assertIn("--write-notice", fp_cmd)
        self.assertIn(str(Path("CustomONNX")), fp_cmd)
        self.assertIn(str(Path("CustomCoreML")), fp_cmd)
        self.assertEqual(
            commands[0][2],
            [
                "FoundationPoseRefine.mlpackage",
                "FoundationPoseScoreFeature.mlpackage",
                "FoundationPoseScoreCross.mlpackage",
            ],
        )
        self.assertEqual(commands[1][1][-2:], ["--out-name", "DINOv2Small.mlpackage"])


class ExportScriptRecoveryTests(unittest.TestCase):
    def test_load_source_redownloads_corrupt_cache_with_download(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refiner_net.onnx"
            path.write_bytes(b"truncated corrupt cache")
            valid = b"valid pinned onnx payload"
            digest = hashlib.sha256(valid).hexdigest()
            downloads = []

            def fake_urlretrieve(url, destination):
                downloads.append((url, Path(destination)))
                Path(destination).write_bytes(valid)

            fake_onnx = types.SimpleNamespace(
                load=lambda path, load_external_data=False: types.SimpleNamespace(
                    graph=types.SimpleNamespace(initializer=[], node=[])
                ),
                TensorProto=types.SimpleNamespace(EXTERNAL=1),
            )
            with patch.dict(
                fp.PINNED["files"],
                {path.name: {"sha256": digest, "size": len(valid)}},
                clear=True,
            ), patch.dict(sys.modules, {"onnx": fake_onnx}), patch.object(
                fp, "urlretrieve", side_effect=fake_urlretrieve
            ), redirect_stdout(io.StringIO()):
                model, loaded_digest = fp.load_source(
                    Path(directory), path.name, download=True
                )
            self.assertEqual(loaded_digest, digest)
            self.assertEqual(path.read_bytes(), valid)
            self.assertEqual(len(model.graph.node), 0)
            self.assertEqual(len(downloads), 1)
            self.assertIn(path.name, downloads[0][0])

    def test_load_source_keeps_rejecting_corrupt_cache_without_download(self):
        fake_onnx = types.SimpleNamespace(
            load=lambda path, load_external_data=False: types.SimpleNamespace(
                graph=types.SimpleNamespace(initializer=[], node=[])
            ),
            TensorProto=types.SimpleNamespace(EXTERNAL=1),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "refiner_net.onnx"
            path.write_bytes(b"corrupt")
            valid = b"valid pinned onnx payload"
            digest = hashlib.sha256(valid).hexdigest()
            with patch.dict(
                fp.PINNED["files"],
                {path.name: {"sha256": digest, "size": len(valid)}},
                clear=True,
            ), patch.dict(sys.modules, {"onnx": fake_onnx}):
                with self.assertRaisesRegex(ValueError, "pinned ONNX release"):
                    fp.load_source(Path(directory), path.name, download=False)

    def test_dinov2_rejects_non_positive_dimensions(self):
        for height in (0, -14):
            with self.subTest(height=height):
                with self.assertRaises(ValueError):
                    dino.export_dinov2(img_h=height, img_w=224)
                with self.assertRaises(ValueError):
                    dino.export_dinov2(img_h=224, img_w=height)
        for flag in ("--height", "--width"):
            for value in ("0", "-14"):
                with self.subTest(flag=flag, value=value):
                    with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as ctx:
                        dino.main([flag, value])
                    self.assertEqual(ctx.exception.code, 2)

    def _make_synthetic_dinov2_archive(self, revision: str) -> bytes:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(f"dinov2-{revision}/hubconf.py", "# synthetic hubconf\n")
        return buf.getvalue()

    def test_dinov2_load_pinned_backbone_verifies_archive_and_weights_offline(self):
        revision = dino.PINNED["revision"]
        archive_bytes = self._make_synthetic_dinov2_archive(revision)
        archive_digest = hashlib.sha256(archive_bytes).hexdigest()
        weight_bytes = b"synthetic pinned dinov2 checkpoint"
        weight_digest = hashlib.sha256(weight_bytes).hexdigest()

        hub_calls = []
        load_calls = []
        loaded_state = []
        eval_called = []

        class FakeBackbone:
            def load_state_dict(self, state, strict=True):
                loaded_state.append((state, strict))

            def eval(self):
                eval_called.append(True)
                return self

        fake_backbone = FakeBackbone()

        def fake_hub_load(repo_or_dir, model, **kwargs):
            hub_calls.append((repo_or_dir, model, kwargs))
            self.assertTrue((Path(repo_or_dir) / "hubconf.py").is_file())
            return fake_backbone

        def fake_torch_load(path, **kwargs):
            load_calls.append((Path(path), kwargs))
            return {"weight": 1}

        fake_torch = types.SimpleNamespace(
            hub=types.SimpleNamespace(load=fake_hub_load),
            load=fake_torch_load,
        )

        def fake_urlretrieve(url, destination):
            if url.endswith(".zip"):
                Path(destination).write_bytes(archive_bytes)
            else:
                Path(destination).write_bytes(weight_bytes)

        patched_pinned = {
            **dino.PINNED,
            "archive": {"sha256": archive_digest, "size": len(archive_bytes)},
            "weights": {
                "dinov2_vits14_reg": {
                    **dino.PINNED["weights"]["dinov2_vits14_reg"],
                    "sha256": weight_digest,
                    "size": len(weight_bytes),
                }
            },
        }
        with patch.object(dino, "PINNED", patched_pinned), patch.object(
            dino, "urlretrieve", side_effect=fake_urlretrieve
        ), patch.object(dino, "torch", fake_torch), patch.object(dino, "_HAS_TORCH", True):
            backbone, got_archive_digest, got_weight_digest = dino.load_pinned_backbone(
                "dinov2_vits14_reg"
            )

        self.assertIs(backbone, fake_backbone)
        self.assertEqual(got_archive_digest, archive_digest)
        self.assertEqual(got_weight_digest, weight_digest)
        self.assertEqual(len(hub_calls), 1)
        self.assertEqual(hub_calls[0][1], "dinov2_vits14_reg")
        self.assertEqual(hub_calls[0][2], {"source": "local", "pretrained": False})
        self.assertNotIn("trust_repo", hub_calls[0][2])
        self.assertEqual(len(load_calls), 1)
        self.assertEqual(load_calls[0][1], {"map_location": "cpu", "weights_only": True})
        self.assertEqual(loaded_state, [({"weight": 1}, True)])
        self.assertEqual(eval_called, [True])

    def test_dinov2_load_pinned_backbone_rejects_tampered_archive_and_weights(self):
        revision = dino.PINNED["revision"]
        archive_bytes = self._make_synthetic_dinov2_archive(revision)
        archive_digest = hashlib.sha256(archive_bytes).hexdigest()
        weight_bytes = b"synthetic pinned dinov2 checkpoint"
        weight_digest = hashlib.sha256(weight_bytes).hexdigest()

        patched_pinned = {
            **dino.PINNED,
            "archive": {"sha256": archive_digest, "size": len(archive_bytes)},
            "weights": {
                "dinov2_vits14": {
                    **dino.PINNED["weights"]["dinov2_vits14"],
                    "sha256": weight_digest,
                    "size": len(weight_bytes),
                }
            },
        }

        cases = [
            ("archive_bad_digest", b"x" * len(archive_bytes), weight_bytes, "source archive"),
            ("archive_bad_size", archive_bytes + b"extra", weight_bytes, "source archive"),
            ("weights_bad_digest", archive_bytes, b"y" * len(weight_bytes), "weights"),
            ("weights_bad_size", archive_bytes, weight_bytes + b"extra", "weights"),
        ]
        for name, served_archive, served_weights, expected_msg in cases:
            with self.subTest(case=name):
                hub_called = []
                torch_load_called = []
                fake_torch = types.SimpleNamespace(
                    hub=types.SimpleNamespace(load=lambda *a, **kw: hub_called.append((a, kw))),
                    load=lambda *a, **kw: torch_load_called.append((a, kw)),
                )

                def fake_urlretrieve(url, destination, _a=served_archive, _w=served_weights):
                    Path(destination).write_bytes(_a if url.endswith(".zip") else _w)

                with patch.object(dino, "PINNED", patched_pinned), patch.object(
                    dino, "urlretrieve", side_effect=fake_urlretrieve
                ), patch.object(dino, "torch", fake_torch), patch.object(
                    dino, "_HAS_TORCH", True
                ):
                    with self.assertRaisesRegex(ValueError, expected_msg):
                        dino.load_pinned_backbone("dinov2_vits14")

                self.assertEqual(hub_called, [])
                self.assertEqual(torch_load_called, [])

    def test_dinov2_extract_verified_archive_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            archive = Path(directory) / "evil.zip"
            with zipfile.ZipFile(archive, "w") as zf:
                zf.writestr("../escape.py", "print('pwned')\n")
            with self.assertRaisesRegex(ValueError, "path traversal"):
                dino._extract_verified_archive(archive, Path(directory) / "out")

    def test_dinov2_export_records_pinned_provenance_metadata(self):
        class FakeTensor:
            def __sub__(self, other):
                return self

            def __truediv__(self, other):
                return self

            def view(self, *shape):
                return self

            def abs(self):
                return self

            def max(self):
                return self

            def item(self):
                return 0.0

        class FakeNoGrad:
            def __enter__(self):
                return None

            def __exit__(self, *args):
                return False

        class FakeBackbone:
            def forward_features(self, x):
                return {"x_norm_patchtokens": FakeTensor(), "x_norm_clstoken": FakeTensor()}

        class FakeWrapper:
            def __init__(self, backbone, img_h, img_w):
                pass

            def eval(self):
                return self

            def __call__(self, x):
                return FakeTensor(), FakeTensor()

        saved_models = []

        class FakeMLModel:
            def __init__(self):
                self.author = ""
                self.license = ""
                self.short_description = ""
                self.user_defined_metadata = {}
                self.saved_to = None

            def save(self, path):
                self.saved_to = path
                Path(path).mkdir(parents=True, exist_ok=True)
                saved_models.append(self)

        fake_torch = types.SimpleNamespace(
            float32="float32",
            rand=lambda *a, **kw: FakeTensor(),
            tensor=lambda *a, **kw: FakeTensor(),
            no_grad=lambda: FakeNoGrad(),
            jit=types.SimpleNamespace(trace=lambda model, inputs: "traced"),
        )
        fake_F = types.SimpleNamespace(normalize=lambda x, dim=-1: x)
        fake_ct = types.SimpleNamespace(
            convert=lambda *a, **kw: FakeMLModel(),
            TensorType=lambda **kw: kw,
            target=types.SimpleNamespace(iOS17="iOS17"),
            precision=types.SimpleNamespace(FLOAT16="FLOAT16"),
        )
        fake_np = types.SimpleNamespace(float32="float32")

        with tempfile.TemporaryDirectory() as directory, patch.object(
            dino, "_HAS_TORCH", True
        ), patch.object(dino, "torch", fake_torch), patch.object(
            dino, "F", fake_F
        ), patch.object(
            dino, "DINOv2SmallCoreML", FakeWrapper
        ), patch.object(
            dino,
            "load_pinned_backbone",
            return_value=(FakeBackbone(), "archive-digest-fixture", "weight-digest-fixture"),
        ), patch.dict(
            sys.modules, {"coremltools": fake_ct, "numpy": fake_np}
        ), redirect_stdout(
            io.StringIO()
        ):
            out_path = dino.export_dinov2(
                img_h=224,
                img_w=224,
                out_name="DINOv2Small.mlpackage",
                backbone_name="dinov2_vits14_reg",
                out_dir=Path(directory),
                skip_verify=True,
            )

        self.assertEqual(out_path, Path(directory) / "DINOv2Small.mlpackage")
        self.assertEqual(len(saved_models), 1)
        metadata = saved_models[0].user_defined_metadata
        self.assertEqual(metadata["source_repo"], dino.PINNED["repository"])
        self.assertEqual(metadata["source_revision"], dino.PINNED["revision"])
        self.assertEqual(metadata["source_archive_sha256"], "archive-digest-fixture")
        self.assertEqual(metadata["source_sha256"], "weight-digest-fixture")
        self.assertEqual(metadata["dinov2_backbone"], "dinov2_vits14_reg")
        self.assertEqual(
            metadata["dinov2_checkpoint"],
            dino.PINNED["weights"]["dinov2_vits14_reg"]["filename"],
        )


@unittest.skipUnless(_has_modules("onnx"), "requires ONNX")
class OnnxHelperTests(unittest.TestCase):
    def _synthetic_model_file(self, directory: Path):
        import onnx
        from onnx import helper

        graph = helper.make_graph(
            [helper.make_node("Identity", ["input"], ["output"])],
            "synthetic",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 3])],
            [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 3])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
        path = directory / "refiner_net.onnx"
        onnx.save(model, str(path))
        return path, model

    def test_pure_python_onnx_graph_roundtrip(self):
        import onnx

        with tempfile.TemporaryDirectory() as directory:
            path, _ = self._synthetic_model_file(Path(directory))
            loaded = onnx.load(str(path), load_external_data=False)
            self.assertEqual([node.op_type for node in loaded.graph.node], ["Identity"])
            self.assertEqual(loaded.graph.input[0].name, "input")
            self.assertEqual(loaded.graph.output[0].name, "output")

    def test_load_source_verifies_pinned_digest_offline(self):
        with tempfile.TemporaryDirectory() as directory:
            path, _ = self._synthetic_model_file(Path(directory))
            payload = path.read_bytes()
            digest = hashlib.sha256(payload).hexdigest()
            with patch.dict(
                fp.PINNED["files"],
                {path.name: {"sha256": digest, "size": len(payload)}},
            ):
                model, loaded_digest = fp.load_source(Path(directory), path.name)
                self.assertEqual(loaded_digest, digest)
                self.assertEqual(len(model.graph.node), 1)

                path.write_bytes(b"x" * len(payload))
                with self.assertRaisesRegex(ValueError, "pinned ONNX release"):
                    fp.load_source(Path(directory), path.name)


@unittest.skipUnless(
    _has_modules("onnx", "coremltools", "numpy", "sympy"),
    "requires ONNX, Core ML Tools, NumPy and SymPy",
)
class TranslationTests(unittest.TestCase):
    def test_boundary_and_onnx_slice(self):
        import numpy as np
        from coremltools.converters.mil.mil import Builder as mb, Function
        from onnx import helper, numpy_helper

        def integer(name, value):
            return numpy_helper.from_array(np.array(value, dtype=np.int64), name)

        graph = helper.make_graph(
            [
                helper.make_node("UnsupportedUnreachable", ["undeclared"], ["boundary"]),
                helper.make_node("Slice", ["boundary", "start", "end", "axis"], ["result"]),
            ],
            "synthetic",
            [],
            [],
            [integer("start", [1]), integer("end", [2**63 - 1]), integer("axis", [-1])],
        )
        with Function({}):
            value = mb.const(val=np.arange(6, dtype=np.float32).reshape(2, 3))
            result, = fp.translate(graph, {"boundary": value}, ["result"])
        np.testing.assert_array_equal(result.val, [[1, 2], [4, 5]])

    def test_symbolic_encoder_split_and_reshape_are_static(self):
        import numpy as np
        from coremltools.converters.mil.mil import Builder as mb, Function, get_new_symbol
        from onnx import helper, numpy_helper

        def integer(name, value):
            return numpy_helper.from_array(np.asarray(value, dtype=np.int64), name)

        graph = helper.make_graph(
            [
                helper.make_node("Concat", ["a", "b"], ["both"], axis=0),
                helper.make_node("Relu", ["both"], ["encoded"]),
                helper.make_node("Shape", ["a"], ["shape"]),
                helper.make_node("Gather", ["shape", "zero"], ["batch"], axis=0),
                helper.make_node("Unsqueeze", ["batch", "zero_vector"], ["end"]),
                helper.make_node("Slice", ["encoded", "zero_vector", "end", "zero_vector"], ["left"]),
                helper.make_node("Concat", ["end", "flat"], ["target"], axis=0),
                helper.make_node("Reshape", ["left", "target"], ["result"]),
            ],
            "symbolic",
            [],
            [],
            [integer("zero", 0), integer("zero_vector", [0]), integer("flat", [6])],
        )
        batch = get_new_symbol()
        with Function({name: mb.placeholder(shape=(batch, 2, 3)) for name in ("a", "b")}) as function:
            result, = fp.translate(graph, function.inputs, ["result"])
        self.assertEqual(result.op.op_type, "reshape")
        np.testing.assert_array_equal(result.op.shape.val, [-1, 6])
        self.assertIs(result.op.x.op.x, function.inputs["a"])
        self.assertTrue(
            {"shape", "gather", "slice_by_index", "split"}.isdisjoint(
                op.op_type for op in function.operations
            )
        )

    def test_fuses_affine_layer_norm(self):
        import numpy as np
        from coremltools.converters.mil.mil import Builder as mb, Function
        from onnx import helper, numpy_helper

        params = dict(power=2, epsilon=1e-5, gamma=[1.0, 2.0, 3.0], beta=[0.1, 0.2, 0.3])
        graph = helper.make_graph(
            [
                helper.make_node("ReduceMean", ["x"], ["mean"], axes=[-1]),
                helper.make_node("Sub", ["x", "mean"], ["centered"]),
                helper.make_node("Pow", ["centered", "power"], ["squared"]),
                helper.make_node("ReduceMean", ["squared"], ["variance"], axes=[-1]),
                helper.make_node("Add", ["variance", "epsilon"], ["biased_variance"]),
                helper.make_node("Sqrt", ["biased_variance"], ["deviation"]),
                helper.make_node("Div", ["centered", "deviation"], ["normalized"]),
                helper.make_node("Mul", ["normalized", "gamma"], ["scaled"]),
                helper.make_node("Add", ["scaled", "beta"], ["out"]),
            ],
            "layer_norm",
            [],
            [],
            [
                numpy_helper.from_array(np.asarray(v, dtype=np.float32), k)
                for k, v in params.items()
            ],
        )
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        with Function({}):
            result, = fp.translate(graph, {"x": mb.const(val=x)}, ["out"])
        self.assertEqual(result.op.op_type, "layer_norm")
        expected = (x - x.mean(axis=-1, keepdims=True)) / np.sqrt(
            x.var(axis=-1, keepdims=True) + params["epsilon"]
        )
        np.testing.assert_allclose(
            result.val, expected * params["gamma"] + params["beta"], rtol=1e-6
        )

    def test_packed_attention_lowers_to_batch_major(self):
        import numpy as np
        from coremltools.converters.mil.mil import Builder as mb, Function
        from onnx import helper, numpy_helper

        rng = np.random.default_rng(42)
        x = rng.normal(size=(2, 3, 4)).astype(np.float32)
        weight = rng.normal(size=(4, 12)).astype(np.float32)
        bias = rng.normal(size=12).astype(np.float32)
        output = rng.normal(size=(4, 4)).astype(np.float32)
        nodes = [
            helper.make_node("Transpose", ["x"], ["sequence"], perm=[1, 0, 2]),
            helper.make_node("MatMul", ["sequence", "weight"], ["projection"]),
            helper.make_node("Add", ["projection", "bias"], ["packed"]),
        ]
        constants = dict(
            weight=weight,
            bias=bias,
            output=output,
            zeros=np.zeros(4, np.float32),
            axis=[-1],
            heads=[3, 4, 2],
            ratio=np.float32(np.sqrt(2)),
            flat=[6, 4],
            restored=[3, 2, 4],
        )
        for i, (part, perm) in enumerate(zip(("q", "k", "v"), ([1, 0, 2], [1, 2, 0], [1, 0, 2]))):
            constants[f"{part}_start"], constants[f"{part}_end"] = [4 * i], [4 * (i + 1)]
            nodes.extend(
                [
                    helper.make_node(
                        "Slice", ["packed", f"{part}_start", f"{part}_end", "axis"],
                        [f"{part}_slice"],
                    ),
                    helper.make_node("Reshape", [f"{part}_slice", "heads"], [f"{part}_heads"]),
                    helper.make_node("Transpose", [f"{part}_heads"], [part], perm=perm),
                ]
            )
        nodes.extend(
            [
                helper.make_node("Div", ["q", "ratio"], ["scaled"]),
                helper.make_node("MatMul", ["scaled", "k"], ["logits"]),
                helper.make_node("Softmax", ["logits"], ["probabilities"], axis=-1),
                helper.make_node("MatMul", ["probabilities", "v"], ["context"]),
                helper.make_node("Transpose", ["context"], ["sequence_context"], perm=[1, 0, 2]),
                helper.make_node("Reshape", ["sequence_context", "flat"], ["flat_context"]),
                helper.make_node("Gemm", ["flat_context", "output", "zeros"], ["out_projection"]),
                helper.make_node("Reshape", ["out_projection", "restored"], ["out_sequence"]),
                helper.make_node("Transpose", ["out_sequence"], ["result"], perm=[1, 0, 2]),
            ]
        )
        graph = helper.make_graph(
            nodes,
            "attention",
            [],
            [],
            [numpy_helper.from_array(np.asarray(value), name) for name, value in constants.items()],
        )
        with Function({}):
            result, = fp.translate(graph, {"x": mb.const(val=x)}, ["result"])
        self.assertEqual(result.op.op_type, "linear")
        self.assertEqual(result.op.x.op.x.op.op_type, "transpose")
        self.assertEqual(result.op.x.op.x.op.x.rank, 4)
        q, k, v = [
            part.reshape(2, 3, 2, 2).transpose(0, 2, 1, 3)
            for part in np.split(x @ weight + bias, 3, axis=-1)
        ]
        logits = q @ k.swapaxes(-1, -2) / np.sqrt(2)
        probabilities = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probabilities /= probabilities.sum(axis=-1, keepdims=True)
        expected = (probabilities @ v).transpose(0, 2, 1, 3).reshape(2, 3, 4) @ output
        np.testing.assert_allclose(result.val, expected, rtol=2e-6, atol=2e-6)

    def test_cross_package_contract(self):
        import coremltools as ct
        from onnx import helper

        graph = helper.make_graph(
            [
                helper.make_node(
                    "ReduceMean", [fp.CROSS_INPUT], [fp.CROSS_OUTPUT], axes=[-1], keepdims=1
                ),
            ],
            "synthetic",
            [],
            [],
        )
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            fp.export(helper.make_model(graph), "fixture-digest", output, "ScoreCross")
            model = ct.models.MLModel(
                str(output / "FoundationPoseScoreCross.mlpackage"), skip_model_load=True
            )
            description = model.get_spec().description
            self.assertEqual(description.input[0].name, "feats")
            self.assertEqual(description.output[0].name, "score_logit")
            array = description.input[0].type.multiArrayType
            self.assertEqual(list(array.shape), [1, 252, 512])
            self.assertEqual(array.dataType, ct.proto.FeatureTypes_pb2.ArrayFeatureType.FLOAT32)
            length = array.shapeRange.sizeRanges[1]
            self.assertEqual((length.lowerBound, length.upperBound), (1, 512))
            self.assertEqual(model.user_defined_metadata["license_notice"], fp.NOTICE)
            self.assertEqual(model.user_defined_metadata["source_sha256"], "fixture-digest")

    def test_unknown_reachable_operator_fails(self):
        from onnx import helper

        graph = helper.make_graph(
            [helper.make_node("Unknown", [], ["out"])], "synthetic", [], []
        )
        with self.assertRaisesRegex(ValueError, "Unsupported ONNX operator Unknown"):
            fp.translate(graph, {}, ["out"])


if __name__ == "__main__":
    unittest.main()
