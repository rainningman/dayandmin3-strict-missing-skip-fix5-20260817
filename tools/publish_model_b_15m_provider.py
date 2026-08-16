from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

STOP = "STOP_PROVIDER_ATOMIC_PUBLISH"
DEFAULT_TARGET = Path(r"C:\qlib-work\.qlib\qlib_data\cn_data_15min_model_b_1445")


class PublishError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tree_sha(root: Path) -> str:
    rows: list[dict[str, Any]] = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "model_b_provider_manifest.json"):
        rows.append({"path": path.relative_to(root).as_posix(), "size": path.stat().st_size, "sha256": sha256_file(path)})
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def validate_candidate(candidate: Path) -> dict[str, Any]:
    marker = candidate / "model_b_provider_manifest.json"
    if not candidate.is_dir() or not marker.exists():
        raise PublishError(f"{STOP}: candidate/manifest missing")
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS" or not payload.get("roundtrip_float32_equal") or not payload.get("calendar_exact"):
        raise PublishError(f"{STOP}: candidate marker is not PASS")
    actual = tree_sha(candidate)
    if actual != payload.get("provider_tree_sha256"):
        raise PublishError(f"{STOP}: candidate content hash mismatch")
    return payload


def publish(candidate: Path, target: Path, *, execute: bool) -> str:
    payload = validate_candidate(candidate)
    if target.exists():
        marker = target / "model_b_provider_manifest.json"
        if not marker.exists():
            raise PublishError(f"{STOP}: target exists without content-address marker; refusing overwrite")
        existing = json.loads(marker.read_text(encoding="utf-8"))
        if tree_sha(target) != existing.get("provider_tree_sha256"):
            raise PublishError(f"{STOP}: existing target hash invalid")
        if existing.get("provider_tree_sha256") != payload.get("provider_tree_sha256"):
            raise PublishError(f"{STOP}: existing target hash differs; refusing overwrite")
        return "PASS_ALREADY_PUBLISHED_IDENTICAL"
    if os.path.splitdrive(str(candidate.resolve()))[0].lower() != os.path.splitdrive(str(target.resolve()))[0].lower():
        raise PublishError(f"{STOP}: candidate and target must be on same volume for atomic rename")
    if not execute:
        return f"DRY_RUN_ONLY candidate={candidate} target={target} sha256={payload.get('provider_tree_sha256')}"
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(candidate, target)
    return "PASS_ATOMIC_PUBLISHED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Atomic publish of the dedicated Model-B 15m Provider. Dry-run unless --execute is supplied.")
    parser.add_argument("--candidate-provider", required=True)
    parser.add_argument("--target-provider", default=str(DEFAULT_TARGET))
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        print(publish(Path(args.candidate_provider), Path(args.target_provider), execute=bool(args.execute)))
    except PublishError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
