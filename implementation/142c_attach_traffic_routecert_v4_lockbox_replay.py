from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEAL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_execution_seal"
)
DEFAULT_PROTOCOL_ROOT = (
    ROOT
    / "results"
    / "realworld_metr_la"
    / "traffic_routecert_v4_lockbox_protocol_frozen"
)
DEFAULT_REPLAY_SCRIPT = (
    ROOT / "implementation" / "143_open_and_replay_traffic_routecert_v4_lockbox_once.py"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Attach the final one-time lockbox replay executable to an existing "
            "pre-lockbox seal without reading any signal or performance asset."
        )
    )
    parser.add_argument("--seal-root", type=Path, default=DEFAULT_SEAL_ROOT)
    parser.add_argument("--protocol-root", type=Path, default=DEFAULT_PROTOCOL_ROOT)
    parser.add_argument("--replay-script", type=Path, default=DEFAULT_REPLAY_SCRIPT)
    return parser.parse_args()


def resolve(path: Path) -> Path:
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else (Path.cwd() / path).resolve()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected JSON object: {path}")
    return payload


def atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def verify_csv_manifest(root: Path) -> dict[str, str]:
    manifest_path = root / "output_sha256.csv"
    table = pd.read_csv(manifest_path)
    if not {"file", "sha256"}.issubset(table.columns):
        raise RuntimeError(f"Malformed manifest: {manifest_path}")
    verified: dict[str, str] = {}
    for row in table.itertuples(index=False):
        path = root / str(row.file)
        if not path.exists():
            raise FileNotFoundError(path)
        actual = sha256_file(path)
        if actual != str(row.sha256):
            raise RuntimeError(f"Hash mismatch: {path}")
        verified[path.name] = actual
    return verified


def main() -> None:
    args = parse_args()
    seal_root = resolve(args.seal_root)
    protocol_root = resolve(args.protocol_root)
    replay_script = resolve(args.replay_script)
    seal_path = seal_root / "LOCKBOX_EXECUTION_SEAL.json"
    protocol_path = protocol_root / "FROZEN_PROTOCOL.json"
    opened_marker = seal_root / "LOCKBOX_OPENED_DO_NOT_RERUN.json"
    attestation_path = seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.json"
    attestation_sha_path = seal_root / "LOCKBOX_REPLAY_EXECUTABLE_ATTESTATION.sha256"
    status_path = seal_root / "FROZEN_REPLAY_EXECUTABLE_STATUS.md"

    if opened_marker.exists():
        raise RuntimeError(
            "Lockbox access already started; executable attachment is forbidden."
        )
    for path in (attestation_path, attestation_sha_path, status_path):
        if path.exists():
            raise FileExistsError(
                f"Executable attestation already exists and cannot be replaced: {path}"
            )
    for path in (
        seal_path,
        seal_root / "LOCKBOX_EXECUTION_SEAL.sha256",
        seal_root / "output_sha256.csv",
        protocol_path,
        protocol_root / "output_sha256.csv",
        replay_script,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    verify_csv_manifest(seal_root)
    verify_csv_manifest(protocol_root)
    seal = read_json(seal_path)
    protocol = read_json(protocol_path)
    if seal.get("status") != "SEALED_PRE_LOCKBOX_DO_NOT_RETUNE":
        raise RuntimeError("Base execution seal is not frozen")
    if protocol.get("status") != "FROZEN_PRE_LOCKBOX_DO_NOT_RETUNE":
        raise RuntimeError("Model protocol is not frozen")
    if any(bool(value) for value in seal.get("data_access", {}).values()):
        raise RuntimeError("Base seal reports prior lockbox access")
    if sha256_file(protocol_path) != seal["frozen_protocol"][
        "FROZEN_PROTOCOL_sha256"
    ]:
        raise RuntimeError("Protocol hash differs from base execution seal")

    attach_script = Path(__file__).resolve()
    payload = {
        "status": "SEALED_REPLAY_EXECUTABLE_ATTACHED_PRE_LOCKBOX",
        "attached_utc": utc_now(),
        "data_access": {
            "lockbox_episode_generated": False,
            "lockbox_label_read": False,
            "lockbox_performance_read": False,
            "lockbox_signal_read": False,
        },
        "base_execution_seal": {
            "path": str(seal_path),
            "sha256": sha256_file(seal_path),
        },
        "frozen_protocol": {
            "path": str(protocol_path),
            "sha256": sha256_file(protocol_path),
        },
        "replay_executable": {
            "path": str(replay_script),
            "sha256": sha256_file(replay_script),
        },
        "attachment_program": {
            "path": str(attach_script),
            "sha256": sha256_file(attach_script),
        },
        "rule": (
            "The one-time replay must verify this attestation and its own hash "
            "before writing the irreversible lockbox-open marker."
        ),
    }
    atomic_json(attestation_path, payload)
    attestation_sha_path.write_text(
        f"{sha256_file(attestation_path)}  {attestation_path.name}\n",
        encoding="utf-8",
    )
    status_path.write_text(
        "# Traffic ROUTECERT V4 replay executable attachment\n\n"
        f"Attached at: {payload['attached_utc']}\n\n"
        "Decision: **SEALED_REPLAY_EXECUTABLE_ATTACHED_PRE_LOCKBOX**\n\n"
        f"- Base seal SHA256: {payload['base_execution_seal']['sha256']}\n"
        f"- Replay executable SHA256: {payload['replay_executable']['sha256']}\n"
        "- Lockbox signal read: False\n"
        "- Lockbox performance read: False\n\n"
        "The attached replay executable is immutable. Any edit requires a new "
        "pre-lockbox protocol and is forbidden after the lockbox-open marker exists.\n",
        encoding="utf-8",
    )
    print(status_path.read_text(encoding="utf-8"))
    print("Attestation:", attestation_path)
    print("Attestation SHA256:", sha256_file(attestation_path))


if __name__ == "__main__":
    main()
