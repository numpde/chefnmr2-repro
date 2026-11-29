"""Missing or altered prepared inputs must fail before model construction."""

import json
from pathlib import Path
from unittest.mock import patch

from nmr_diagnostics import Sensitivity, render, snapshot

import binding
import sanitize
from checkpoint_fixtures import CheckpointCase


class BindingAdversarialTests(CheckpointCase):
    def assert_operator_only(self, error, *facts):
        captured = snapshot(error)
        source_view = render(captured, allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}))
        operator_view = render(captured, allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.OPERATOR}))

        for fact in facts:
            self.assertNotIn(fact, str(error))
            self.assertNotIn(fact, source_view)
            self.assertIn(fact, operator_view)

    def test_invalid_parameter_dtype_fails_before_opening_checkpoints(self):
        with self.assertRaises(ValueError) as raised:
            binding.Inference(
                checkpoint_dirs=["/missing"], device="cpu", parameter_dtype="bf16", recon_workers=1,
            )

        self.assert_operator_only(raised.exception, "bf16")
        self.assertIn("float32", str(raised.exception))
        self.assertIn("bfloat16", str(raised.exception))

    def test_startup_snapshot_keeps_callsite_before_native_frames_retire(self):
        try:
            binding.Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="bf16", recon_workers=1)
        except ValueError as error:
            captured = snapshot(error)
        else:
            self.fail("An unsupported dtype must reject initialization")

        operator_view = render(captured, allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.OPERATOR}))
        source_view = render(captured, allowed=frozenset({Sensitivity.PUBLIC, Sensitivity.INPUT}))
        self.assertIn("binding.py", operator_view)
        self.assertIn("__init__", operator_view)
        self.assertIn("test_binding.py", operator_view)
        self.assertNotIn("binding.py", source_view)
        self.assertNotIn("bf16", source_view)

    def test_missing_reconstruction_pool_retains_operator_configuration(self):
        with self.assertRaises(ValueError) as raised:
            binding.Inference(checkpoint_dirs=[], device="cpu", parameter_dtype="float32", recon_workers=0)

        requested_workers = 0
        required_workers = 1
        self.assert_operator_only(raised.exception, f"{requested_workers=}")
        self.assertIn(f"{required_workers=}", str(raised.exception))

    def test_missing_receipt_refuses_before_model_constructor(self):
        (weights, _) = self.make_bundle()

        weights.parent.chmod(0o755)
        sanitize.marker_path(weights).unlink()
        worker = binding.Inference(checkpoint_dirs=[str(weights.parent)], device="cpu", parameter_dtype="float32", recon_workers=1)

        with patch("chefnmr2.infer.ChefNMR2") as constructor:
            with self.assertRaisesRegex(FileNotFoundError, "sanitization receipt is missing") as raised:
                worker.initialize(assets=None)

        constructor.assert_not_called()
        self.assertIs(type(raised.exception.__cause__), FileNotFoundError)
        self.assertEqual(raised.exception.__cause__.filename, str(sanitize.marker_path(weights)))
        self.assert_operator_only(raised.exception, str(weights))

    def test_receipt_contract_refuses_before_opening_checkpoint_inputs(self):
        for defect in ("schema", "policy", "files"):
            with self.subTest(defect=defect):
                weights, config = self.make_bundle(tag=defect)
                marker = sanitize.marker_path(weights)
                receipt = json.loads(marker.read_text())

                if defect == "schema":
                    receipt["schema"] = "unrecognized-schema-canary"
                    fact = receipt["schema"]
                elif defect == "policy":
                    receipt["policy"] = "unreviewed-policy-canary"
                    fact = receipt["policy"]
                else:
                    del receipt["files"][config.name]
                    fact = config.name

                marker.chmod(0o644)
                marker.write_text(json.dumps(receipt))
                worker = binding.Inference(checkpoint_dirs=[str(weights.parent)], device="cpu", parameter_dtype="float32", recon_workers=1)
                original_open = Path.open

                def open_receipt_only(path, *args, **kwargs):
                    self.assertNotIn(Path(path), (weights, config), "Receipt refusal must precede opening model inputs")
                    return original_open(path, *args, **kwargs)

                with patch("chefnmr2.infer.ChefNMR2") as constructor, patch.object(Path, "open", open_receipt_only):
                    with self.assertRaises(ValueError) as raised:
                        worker.initialize(assets=None)

                constructor.assert_not_called()
                self.assert_operator_only(raised.exception, str(weights), fact)

    def test_changed_weight_or_config_refuses_before_model_constructor(self):
        for filename in ("model.pt", "config.yaml"):
            with self.subTest(filename=filename):
                (weights, config) = self.make_bundle(tag=filename.replace(".", "-"))
                altered = weights if filename == "model.pt" else config
                receipt_sha256 = self.digest(altered)

                altered.chmod(0o644)
                altered.write_bytes(b"not the sanitized bytes")
                worker = binding.Inference(checkpoint_dirs=[str(weights.parent)], device="cpu", parameter_dtype="float32", recon_workers=1)

                with patch("chefnmr2.infer.ChefNMR2") as constructor:
                    with self.assertRaisesRegex(ValueError, "digest differs") as raised:
                        worker.initialize(assets=None)

                constructor.assert_not_called()
                self.assert_operator_only(raised.exception, str(altered), self.digest(altered), receipt_sha256)

    def test_receipt_replacement_while_opening_refuses_before_constructor(self):
        (weights, _) = self.make_bundle()
        marker = sanitize.marker_path(weights)
        replacement = self.directory / "replacement.json"

        replacement.write_bytes(marker.read_bytes())
        weights.parent.chmod(0o755)
        original_open = Path.open
        replaced = False

        def replace_after_payload_open(path, *args, **kwargs):
            nonlocal replaced
            stream = original_open(path, *args, **kwargs)

            if (Path(path) == weights) and (not replaced):
                replaced = True

                replacement.replace(marker)

            return stream

        worker = binding.Inference(checkpoint_dirs=[str(weights.parent)], device="cpu", parameter_dtype="float32", recon_workers=1)

        with patch("chefnmr2.infer.ChefNMR2") as constructor, patch.object(Path, "open", replace_after_payload_open):
            with self.assertRaisesRegex(ValueError, "sanitization changed while opening") as raised:
                worker.initialize(assets=None)

        self.assertTrue(replaced)
        constructor.assert_not_called()
        self.assert_operator_only(raised.exception, str(weights))
