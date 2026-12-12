"""Audit-manifest checks use synthetic files and never establish research metrics."""
import argparse
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "freeze_protocol.py"
SPEC = importlib.util.spec_from_file_location("freeze_protocol", SCRIPT)
protocol = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(protocol)


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.config = self.root / "config.json"
        self.config.write_text('{"seed":42}', encoding="utf-8")
        self.news = self.root / "news.tsv"
        self.news.write_text("N1\tsports\tfootball\tTitle\tAbstract\turl\t[]\t[]\n", encoding="utf-8")
        self.paths = {}
        for index, split in enumerate(("train", "validation", "holdout"), 1):
            path = self.root / f"{split}.tsv"
            path.write_text(f"1\tU1\t11/{index}/2019 01:00:00 AM\tN1\tN1-1 N2-0\n",
                            encoding="utf-8")
            self.paths[split] = path
        self.args = argparse.Namespace(
            manifest=self.root / "frozen.json", config=self.config,
            train_behaviors=self.paths["train"], train_news=self.news,
            validation_behaviors=self.paths["validation"], validation_news=self.news,
            holdout_behaviors=self.paths["holdout"], holdout_news=self.news,
            code=[SCRIPT], holdout_unseen=False,
            prior_inspection_note="Synthetic software fixture; no research claim",
            previously_inspected_behaviors=[], metadata_evidence=None)

    def test_freeze_verify_and_refuse_overwrite(self):
        frozen = protocol.freeze(self.args)
        self.assertEqual(frozen["holdout_status"], "exploratory")
        self.assertEqual(frozen["input_correspondence"]["status"], "unverified")
        self.assertEqual(frozen["splits"]["holdout"]["rows"], 1)
        self.assertEqual(protocol.verify(self.args.manifest), frozen)
        with self.assertRaises(FileExistsError):
            protocol.freeze(self.args)

    def standard_command(self):
        data = self.root / "data"
        training = data / "MINDsmall_train"
        training.mkdir(parents=True)
        self.args.train_behaviors = training / "behaviors.tsv"
        self.args.train_news = training / "news.tsv"
        self.args.train_behaviors.write_text(self.paths["train"].read_text(), encoding="utf-8")
        self.args.train_news.write_text(self.news.read_text(), encoding="utf-8")
        return [sys.executable, str(protocol.RUNNER), f"--data-root={data}",
                "--validation-behaviors", str(self.paths["validation"]),
                f"--test-behaviors={self.paths['holdout']}",
                "--evaluation-news", str(self.news)]

    def test_matching_standard_command_binds_inputs_and_scores(self):
        command = self.standard_command()
        scores = self.root / "neural_scores.csv"
        scores.write_text("split,impression_id,news_id,model,score\n", encoding="utf-8")
        command.append(f"--score-csv={scores}")
        self.config.write_text(json.dumps({"evaluation_command": command}), encoding="utf-8")
        self.args.holdout_unseen = True
        frozen = protocol.freeze(self.args)
        self.assertEqual(frozen["input_correspondence"]["status"], "verified")
        self.assertEqual(frozen["input_correspondence"]["score_csv_in_order"], [str(scores.resolve())])
        self.assertEqual(frozen["holdout_status"], "declared_unseen")
        self.assertEqual(protocol.verify(self.args.manifest), frozen)
        scores.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            protocol.verify(self.args.manifest)

    def test_standard_command_with_different_holdout_is_rejected(self):
        command = self.standard_command()
        command[5] = f"--test-behaviors={self.paths['validation']}"
        self.config.write_text(json.dumps({"evaluation_command": command}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "holdout_behaviors does not match"):
            protocol.freeze(self.args)
        self.assertFalse(self.args.manifest.exists())

    def test_standard_command_with_different_train_data_is_rejected(self):
        command = self.standard_command()
        command[2] = f"--data-root={self.root / 'other_data'}"
        self.config.write_text(json.dumps({"evaluation_command": command}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "train_behaviors does not match"):
            protocol.freeze(self.args)

    def test_standard_command_rejects_duplicate_singular_and_abbreviated_flags(self):
        command = self.standard_command()
        for extra in (["--test-behaviors", str(self.paths["holdout"])],
                      [f"--test-b={self.paths['holdout']}"]):
            with self.subTest(extra=extra):
                self.config.write_text(json.dumps({"evaluation_command": command + extra}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Duplicate critical|complete input option"):
                    protocol.freeze(self.args)

    def test_standard_command_rejects_extra_evaluation_catalog(self):
        command = self.standard_command() + ["--evaluation-news", str(self.args.train_news)]
        self.config.write_text(json.dumps({"evaluation_command": command}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly match declared"):
            protocol.freeze(self.args)

    def test_standard_binding_is_rechecked_before_evaluation(self):
        command = self.standard_command()
        self.config.write_text(json.dumps({"evaluation_command": command}), encoding="utf-8")
        frozen = protocol.freeze(self.args)
        frozen["input_correspondence"]["bound_roles"]["holdout_behaviors"] = "not-the-frozen-holdout"
        self.args.manifest.write_text(json.dumps(frozen), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "input correspondence changed"):
            protocol.evaluate(self.args)
        self.assertFalse(Path(str(self.args.manifest) + ".evaluation.json").exists())

    def test_custom_command_cannot_declare_unseen_holdout(self):
        self.config.write_text(json.dumps({"evaluation_command": [sys.executable, "-c", "pass"]}), encoding="utf-8")
        self.args.holdout_unseen = True
        with self.assertRaisesRegex(ValueError, "custom commands are exploratory only"):
            protocol.freeze(self.args)

    def test_changed_frozen_input_is_rejected(self):
        protocol.freeze(self.args)
        self.news.write_text("changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed or missing"):
            protocol.verify(self.args.manifest)

    def test_changed_environment_is_rejected(self):
        frozen = protocol.freeze(self.args)
        frozen["environment"]["packages"]["numpy"] = "a-different-version"
        self.args.manifest.write_text(json.dumps(frozen), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "environment differs"):
            protocol.verify(self.args.manifest)

    def test_unseen_declaration_requires_inspection_note(self):
        self.args.holdout_unseen = True
        self.args.prior_inspection_note = ""
        with self.assertRaisesRegex(ValueError, "requires --prior-inspection-note"):
            protocol.freeze(self.args)

    def test_timestamp_ties_do_not_form_fresh_boundary(self):
        self.paths["holdout"].write_text(self.paths["validation"].read_text(), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "strict chronological boundary"):
            protocol.freeze(self.args)
        self.assertFalse(self.args.manifest.exists())

    def test_previously_inspected_overlap_rejects_unseen_declaration(self):
        self.args.holdout_unseen = True
        self.args.previously_inspected_behaviors = [self.paths["holdout"]]
        with self.assertRaisesRegex(ValueError, "previously inspected"):
            protocol.freeze(self.args)

    def test_overlap_signature_ignores_id_order_and_labels(self):
        changed = self.root / "reordered.tsv"
        changed.write_text("other-id\tU1\t11/3/2019 01:00:00 AM\tN1\tN2-1 N1-0\n", encoding="utf-8")
        self.assertEqual(protocol.inspect_behaviors(changed)[1],
                         protocol.inspect_behaviors(self.paths["holdout"])[1])

    def test_evaluation_records_output_and_refuses_second_run(self):
        output = self.root / "evaluation.json"
        command = [sys.executable, "-c", "from pathlib import Path; "
                   f"Path({str(output)!r}).write_text('{{\"synthetic\":true}}')"]
        self.config.write_text(json.dumps({"evaluation_command": command,
                                          "expected_outputs": [str(output)]}), encoding="utf-8")
        protocol.freeze(self.args)
        result = protocol.evaluate(self.args)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["outputs"][0]["sha256"], protocol.digest(output))
        output.unlink()
        with self.assertRaises(FileExistsError):
            protocol.evaluate(self.args)

    def test_failed_evaluation_still_consumes_receipt(self):
        output = self.root / "absent.json"
        self.config.write_text(json.dumps({"evaluation_command": [sys.executable, "-c", "raise SystemExit(3)"],
                                          "expected_outputs": [str(output)]}), encoding="utf-8")
        protocol.freeze(self.args)
        with self.assertRaisesRegex(ValueError, "receipt remains consumed"):
            protocol.evaluate(self.args)
        receipt = json.loads(Path(str(self.args.manifest) + ".evaluation.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertEqual(receipt["exit_code"], 3)
        with self.assertRaises(FileExistsError):
            protocol.evaluate(self.args)


if __name__ == "__main__":
    unittest.main()
