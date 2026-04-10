import argparse
import json
from typing import Dict, List, Set

from datasets import load_dataset

from common import get_row_label

REQUIRED_FIELDS = {
    "sample_id",
    "sample_type",
    "parent_conversation_id",
    "conversation_label",
    "target_label",
    "prefix_end_idx",
    "instruction",
    "input",
    "output",
}


def load_jsonl(path: str):
    return load_dataset("json", data_files={"data": path})["data"]


def collect_ids(ds) -> Set[int]:
    ids = set()
    for row in ds:
        cid = row.get("parent_conversation_id")
        if isinstance(cid, int):
            ids.add(cid)
    return ids


def validate_split(name: str, path: str) -> Dict[str, object]:
    ds = load_jsonl(path)
    total = len(ds)
    bad_rows: List[str] = []
    sample_types = set()

    for i, row in enumerate(ds):
        missing = [k for k in REQUIRED_FIELDS if k not in row]
        if missing:
            bad_rows.append(f"row={i}: missing_fields={missing}")
            continue

        sample_type = str(row.get("sample_type", ""))
        sample_types.add(sample_type)
        if sample_type not in {"conversation", "prefix"}:
            bad_rows.append(f"row={i}: invalid sample_type={sample_type}")

        label = get_row_label(row)
        if label not in {"0", "1"}:
            bad_rows.append(f"row={i}: invalid label from output/target_label/conversation_label")

        output_label = get_row_label({"output": row.get("output")})
        target_label = get_row_label({"target_label": row.get("target_label")})
        if output_label and target_label and output_label != target_label:
            bad_rows.append(
                f"row={i}: output({output_label}) != target_label({target_label})"
            )

        if sample_type == "conversation" and row.get("prefix_end_idx") is not None:
            bad_rows.append(f"row={i}: conversation requires prefix_end_idx=null")

        if sample_type == "prefix" and row.get("prefix_end_idx") is None:
            bad_rows.append(f"row={i}: prefix requires prefix_end_idx not null")

    return {
        "name": name,
        "path": path,
        "rows": total,
        "sample_types": sorted(sample_types),
        "issues": bad_rows,
        "parent_ids": collect_ids(ds),
    }


def validate_manifest(manifest_path: str, split_results: Dict[str, Dict[str, object]]) -> List[str]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    issues: List[str] = []

    for split_name in ("train", "valid", "test"):
        if split_name not in manifest:
            issues.append(f"manifest missing key: {split_name}")
            continue

        expected_ids = set(manifest[split_name])
        actual_ids = split_results[split_name]["parent_ids"]

        missing = sorted(expected_ids - actual_ids)
        extra = sorted(actual_ids - expected_ids)

        if missing:
            issues.append(f"{split_name}: missing parent_conversation_id from file: {missing[:20]}")
        if extra:
            issues.append(f"{split_name}: extra parent_conversation_id not in manifest: {extra[:20]}")

    return issues


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--valid_file", required=True)
    parser.add_argument("--test_file", required=True)
    parser.add_argument("--split_manifest", default="")
    args = parser.parse_args()

    results = {
        "train": validate_split("train", args.train_file),
        "valid": validate_split("valid", args.valid_file),
        "test": validate_split("test", args.test_file),
    }

    all_issues: List[str] = []
    for split_name in ("train", "valid", "test"):
        issues = results[split_name]["issues"]
        if issues:
            all_issues.extend([f"{split_name}: {x}" for x in issues])

    manifest_issues: List[str] = []
    if args.split_manifest:
        manifest_issues = validate_manifest(args.split_manifest, results)
        all_issues.extend(manifest_issues)

    summary = {
        "train": {
            "path": results["train"]["path"],
            "rows": results["train"]["rows"],
            "sample_types": results["train"]["sample_types"],
            "issues": len(results["train"]["issues"]),
        },
        "valid": {
            "path": results["valid"]["path"],
            "rows": results["valid"]["rows"],
            "sample_types": results["valid"]["sample_types"],
            "issues": len(results["valid"]["issues"]),
        },
        "test": {
            "path": results["test"]["path"],
            "rows": results["test"]["rows"],
            "sample_types": results["test"]["sample_types"],
            "issues": len(results["test"]["issues"]),
        },
        "manifest_checked": bool(args.split_manifest),
        "manifest_issues": len(manifest_issues),
    }

    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if all_issues:
        print("\n[DATA VALIDATION ERRORS]")
        for issue in all_issues[:200]:
            print(f"- {issue}")
        raise SystemExit(1)

    print("\nDataset validation passed.")


if __name__ == "__main__":
    main()
