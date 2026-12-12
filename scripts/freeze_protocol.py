#!/usr/bin/env python3
"""Freeze an explicit chronological experiment and retain a one-use audit receipt.

This is an audit aid, not proof that a dataset was unseen or an access-control
system. A copied manifest or an evaluation outside this utility can bypass it.
Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAT_VERSION = 1
RUNNER = ROOT / "experiments" / "MIND_Reviewer_Followups" / "run_followups.py"
SPLIT_ROLES = tuple(f"{split}_{kind}" for split in ("train", "validation", "holdout")
                    for kind in ("behaviors", "news"))
INPUT_FLAGS = {"--data-root", "--validation-behaviors", "--test-behaviors",
               "--evaluation-news", "--score-csv"}
REPEATABLE_INPUT_FLAGS = {"--evaluation-news", "--score-csv"}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def environment():
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "matplotlib"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {"python": sys.version, "executable": os.path.abspath(sys.executable),
            "prefix": os.path.abspath(sys.prefix),
            "platform": platform.platform(), "packages": packages}


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def fingerprint(path, role):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a regular file: {path}")
    return {"role": role, "path": str(path), "bytes": path.stat().st_size,
            "sha256": digest(path)}


def parse_date(value):
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%m/%d/%Y %I:%M %p",
                "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported MIND timestamp: {value!r}")


def inspect_behaviors(path):
    """Identify impressions without relying on IDs reused across MIND files.

    A signature ignores candidate order and labels so reordering a copied
    impression does not disguise it as unseen. It still cannot detect every
    possible transformation of an earlier dataset.
    """
    signatures = set()
    users = set()
    minimum = maximum = None
    count = 0
    with Path(path).open(encoding="utf-8", newline="") as stream:
        for line, row in enumerate(csv.reader(stream, delimiter="\t"), 1):
            if len(row) != 5:
                raise ValueError(f"{path}:{line}: expected five headerless fields")
            _, user, stamp, history, candidates = row
            when = parse_date(stamp)
            items = []
            for item in candidates.split():
                news_id, separator, label = item.rpartition("-")
                if not separator or not news_id or label not in ("0", "1"):
                    raise ValueError(f"{path}:{line}: require labeled candidates")
                items.append(news_id)
            if not items:
                raise ValueError(f"{path}:{line}: empty candidate list")
            identity = json.dumps([user, when.isoformat(), history.split(),
                                   sorted(items)], separators=(",", ":"))
            signatures.add(hashlib.sha256(identity.encode()).hexdigest())
            users.add(user)
            minimum = when if minimum is None else min(minimum, when)
            maximum = when if maximum is None else max(maximum, when)
            count += 1
    if not count:
        raise ValueError(f"Empty behavior split: {path}")
    return {"rows": count, "unique_impression_signatures": len(signatures),
            "unique_users": len(users), "first_timestamp": minimum.isoformat(),
            "last_timestamp": maximum.isoformat()}, signatures


def exclusive_json(path, value):
    """Create an audit artifact without replacing an earlier one."""
    path = Path(path)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(payload)


def command_path(value, expand_user=False):
    path = Path(value).expanduser() if expand_user else Path(value)
    return (ROOT / path).resolve()


def input_correspondence(command, declared_roles):
    """Bind the supported runner's actual file arguments to declared split roles.

    Shell wrappers and arbitrary Python programs cannot be inspected reliably;
    those commands are permitted only as explicitly unverified exploratory runs.
    """
    unverified = {"status": "unverified", "scope": "custom_or_missing_command",
                  "note": "Input correspondence unverified: this is not a direct supported run_followups.py command."}
    if not command or len(command) < 2 or command_path(command[1]) != RUNNER.resolve():
        return unverified
    interpreter = command[0]
    resolved_interpreter = (shutil.which(interpreter) if "/" not in interpreter
                            else os.path.abspath(ROOT / interpreter))
    frozen_python = Path(os.path.abspath(sys.executable))
    selected_python = Path(resolved_interpreter) if resolved_interpreter else None
    if (selected_python is None or selected_python.resolve() != frozen_python.resolve()
            or selected_python.parent != frozen_python.parent):
        raise ValueError("The standard runner must use the frozen Python executable/environment")

    values = {name: [] for name in INPUT_FLAGS}
    args = command[2:]
    index = 0
    while index < len(args):
        token = args[index]
        name, separator, attached = token.partition("=")
        if token == "--":
            raise ValueError("Standalone -- is not supported in a bound runner command")
        if name.startswith("--") and name not in INPUT_FLAGS and any(
                flag.startswith(name) for flag in INPUT_FLAGS):
            raise ValueError(f"Use complete input option names, not abbreviations: {name}")
        if name in INPUT_FLAGS:
            if not separator:
                index += 1
                if index >= len(args) or args[index].startswith("--"):
                    raise ValueError(f"Missing value for {name}")
                attached = args[index]
            if not attached:
                raise ValueError(f"Missing value for {name}")
            if name not in REPEATABLE_INPUT_FLAGS and values[name]:
                raise ValueError(f"Duplicate critical input option: {name}")
            path = str(command_path(attached, expand_user=name == "--data-root"))
            if path in values[name]:
                raise ValueError(f"Duplicate input path for {name}: {path}")
            values[name].append(path)
        index += 1

    for name in ("--data-root", "--validation-behaviors", "--test-behaviors"):
        if not values[name]:
            raise ValueError(f"A bound runner command requires explicit {name}")
    train_dir = Path(values["--data-root"][0]) / "MINDsmall_train"
    bound = {
        "train_behaviors": str((train_dir / "behaviors.tsv").resolve()),
        "train_news": str((train_dir / "news.tsv").resolve()),
        "validation_behaviors": values["--validation-behaviors"][0],
        "holdout_behaviors": values["--test-behaviors"][0]}
    for role, actual in bound.items():
        if actual != declared_roles[role]:
            raise ValueError(f"Frozen role {role} does not match the evaluation command: {actual}")
    expected_news = {declared_roles["validation_news"], declared_roles["holdout_news"]} - {declared_roles["train_news"]}
    if set(values["--evaluation-news"]) != expected_news:
        raise ValueError("Command --evaluation-news files must exactly match declared validation/holdout news "
                         "excluding the training catalog already loaded by --data-root")
    return {
        "status": "verified", "scope": "standard_runner_explicit_inputs",
        "runner": str(RUNNER.resolve()),
        "bound_roles": {role: declared_roles[role] for role in SPLIT_ROLES},
        "evaluation_news_in_order": values["--evaluation-news"],
        "score_csv_in_order": values["--score-csv"],
        "note": "Command input paths match frozen roles; this does not verify prior blindness, "
                "metadata timing or external-score training provenance."}


def frozen_split_roles(files):
    roles = {}
    for role in SPLIT_ROLES:
        matches = [item["path"] for item in files if item["role"] == role]
        if len(matches) != 1:
            raise ValueError(f"Require exactly one frozen file for role {role}")
        roles[role] = matches[0]
    return roles


def freeze(args):
    if args.manifest.exists():
        raise FileExistsError(f"Refusing to overwrite manifest: {args.manifest}")
    config_path = args.config.resolve(strict=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("The configuration must be a JSON object")
    command = config.get("evaluation_command")
    if command is not None and (not isinstance(command, list) or not command or
            any(not isinstance(value, str) or not value for value in command)):
        raise ValueError("evaluation_command must be a nonempty list of strings")
    if args.holdout_unseen and not args.prior_inspection_note.strip():
        raise ValueError("An unseen declaration requires --prior-inspection-note")

    files = [fingerprint(config_path, "chosen_config")]
    summaries, identities = {}, {}
    for split in ("train", "validation", "holdout"):
        behavior_path = getattr(args, f"{split}_behaviors")
        news_path = getattr(args, f"{split}_news")
        files.extend([fingerprint(behavior_path, f"{split}_behaviors"),
                      fingerprint(news_path, f"{split}_news")])
        summaries[split], identities[split] = inspect_behaviors(behavior_path)
    for earlier, later in (("train", "validation"), ("validation", "holdout")):
        if summaries[earlier]["last_timestamp"] >= summaries[later]["first_timestamp"]:
            raise ValueError(f"Require a strict chronological boundary: {earlier} < {later}; "
                             "split at timestamp boundaries rather than row counts")
    for earlier, later in (("train", "validation"), ("train", "holdout"),
                           ("validation", "holdout")):
        overlap = identities[earlier] & identities[later]
        if overlap:
            raise ValueError(f"{len(overlap)} overlapping impression signatures: {earlier}/{later}")
    overlap_checks = []
    for path in args.previously_inspected_behaviors:
        summary, inspected = inspect_behaviors(path)
        overlap = len(identities["holdout"] & inspected)
        files.append(fingerprint(path, "previously_inspected_behaviors"))
        overlap_checks.append({"path": str(path.resolve()), "holdout_overlap": overlap,
                               "rows": summary["rows"]})
        if args.holdout_unseen and overlap:
            raise ValueError(f"Holdout overlaps {overlap} previously inspected impressions in {path}")

    binding = input_correspondence(command, frozen_split_roles(files))
    if args.holdout_unseen and binding["status"] != "verified":
        raise ValueError("--holdout-unseen requires verified standard-runner input correspondence; "
                         "custom commands are exploratory only")
    if binding["status"] == "verified":
        files.extend(fingerprint(path, "external_scores") for path in binding["score_csv_in_order"])
        files.append(fingerprint(RUNNER, "executed_runner_source"))

    code_files = args.code or sorted(
        list((ROOT / "experiments").rglob("*.py")) +
        list((ROOT / "scripts").glob("*.py")) +
        list((ROOT / "scripts").glob("*.sh")) + [ROOT / "requirements.txt"])
    files.extend(fingerprint(path, "code_or_requirements") for path in code_files)
    if args.metadata_evidence:
        files.append(fingerprint(args.metadata_evidence, "metadata_availability_evidence"))
    manifest = {
        "format_version": FORMAT_VERSION, "frozen_at_utc": utc_now(),
        "repository_root": str(ROOT), "configuration": config,
        "files": files, "splits": summaries, "input_correspondence": binding,
        "holdout_status": "declared_unseen" if args.holdout_unseen else "exploratory",
        "prior_inspection_note": args.prior_inspection_note or "Not established; exploratory by default",
        "previously_inspected_overlap_checks": overlap_checks,
        "metadata_availability": {
            "note": "MIND news.tsv alone does not establish publication or field availability at impression time.",
            "external_evidence_supplied": bool(args.metadata_evidence)},
        "environment": environment(),
        "limits": ["A declaration and file hashes do not prove blindness or prevent out-of-band reruns.",
                   "MIND-large may overlap MIND-small; a larger dataset alone is not a fresh holdout.",
                   "Timestamp boundaries concern impression logs, not publication or metadata creation times."]}
    exclusive_json(args.manifest, manifest)
    return manifest


def verify(manifest_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if manifest.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported manifest format")
    if manifest["environment"] != environment():
        raise ValueError("Frozen Python/platform/package environment differs from the current environment")
    for item in manifest["files"]:
        path = Path(item["path"])
        if not path.is_file() or path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Frozen input changed or missing: {path}")
    configs = [item for item in manifest["files"] if item["role"] == "chosen_config"]
    if len(configs) != 1 or json.loads(Path(configs[0]["path"]).read_text(encoding="utf-8")) != manifest["configuration"]:
        raise ValueError("Manifest configuration differs from the frozen configuration file")
    binding = input_correspondence(manifest["configuration"].get("evaluation_command"),
                                   frozen_split_roles(manifest["files"]))
    if binding != manifest["input_correspondence"]:
        raise ValueError("Frozen command/input correspondence changed")
    if manifest["holdout_status"] == "declared_unseen" and binding["status"] != "verified":
        raise ValueError("Unverified custom commands cannot declare an unseen holdout")
    scores = [item["path"] for item in manifest["files"] if item["role"] == "external_scores"]
    if scores != binding.get("score_csv_in_order", []):
        raise ValueError("Frozen external-score files do not match the evaluation command")
    return manifest


def evaluate(args):
    """Claim a single evaluation before launching the frozen command.

    A failed/interrupted command still consumes the receipt. Deleting the
    receipt is possible but abandons this utility's one-use audit trail.
    """
    manifest = verify(args.manifest)
    command = manifest["configuration"].get("evaluation_command")
    if not command:
        raise ValueError("No evaluation_command was frozen in the JSON configuration")
    expected_outputs = manifest["configuration"].get("expected_outputs", [])
    if not isinstance(expected_outputs, list) or not expected_outputs or any(
            not isinstance(value, str) or not value for value in expected_outputs):
        raise ValueError("Freeze a nonempty expected_outputs list before evaluation")
    outputs = [(ROOT / path).resolve() for path in expected_outputs]
    if any(path.exists() for path in outputs):
        raise FileExistsError("Expected outputs already exist; use a new output directory before freezing")
    receipt = Path(str(args.manifest) + ".evaluation.json")
    result = {"manifest_sha256": digest(args.manifest), "started_at_utc": utc_now(),
              "status": "started", "evaluation_command": command,
              "holdout_status": manifest["holdout_status"],
              "input_correspondence": manifest["input_correspondence"],
              "warning": "This receipt does not establish prior blindness or prevent external evaluations."}
    exclusive_json(receipt, result)
    try:
        completed = subprocess.run(command, cwd=ROOT, check=False)
        result["exit_code"] = completed.returncode
        result["outputs"] = [fingerprint(path, "evaluation_output") for path in outputs if path.is_file()]
        missing = [str(path) for path in outputs if not path.is_file()]
        result["missing_outputs"] = missing
        result["status"] = "completed" if completed.returncode == 0 and not missing else "failed"
    except BaseException as error:
        result["status"] = "failed"
        result["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        result["finished_at_utc"] = utc_now()
        with receipt.open("w", encoding="utf-8") as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write("\n")
    if result["status"] != "completed":
        raise ValueError(f"Frozen evaluation failed; receipt remains consumed: {receipt}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="operation", required=True)
    create = sub.add_parser("freeze", help="Freeze explicit split inputs and chosen configuration")
    create.add_argument("--manifest", type=Path, required=True)
    create.add_argument("--config", type=Path, required=True)
    for split in ("train", "validation", "holdout"):
        create.add_argument(f"--{split}-behaviors", type=Path, required=True)
        create.add_argument(f"--{split}-news", type=Path, required=True)
    create.add_argument("--code", type=Path, action="append", default=[],
                        help="Code/requirements to hash; repeat. Default: experiment/script Python, Bash wrappers and requirements")
    create.add_argument("--holdout-unseen", action="store_true",
                        help="Explicit declaration only; this tool cannot prove prior noninspection")
    create.add_argument("--prior-inspection-note", default="")
    create.add_argument("--previously-inspected-behaviors", type=Path, action="append", default=[],
                        help="Check holdout overlap against an earlier inspected behavior file; repeat")
    create.add_argument("--metadata-evidence", type=Path,
                        help="Optional external evidence; its presence does not certify its contents")
    for operation in ("check", "evaluate"):
        check = sub.add_parser(operation)
        check.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.operation == "freeze":
            freeze(args)
            print(f"Frozen: {args.manifest}")
        elif args.operation == "check":
            verify(args.manifest)
            print("PASS: frozen configuration, source, dependencies file and data hashes match")
        else:
            result = evaluate(args)
            print(f"Evaluation receipt: {args.manifest}.evaluation.json ({result['status']})")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"ERROR: {error}\n")


if __name__ == "__main__":
    main()
