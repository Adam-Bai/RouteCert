#!/usr/bin/env bash
set -euo pipefail

audit_repo="${1:?Usage: bash run_native_audit.sh /absolute/path/to/tqr3_eeg}"
audit_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
audit_python="${ROUTECERT_PYTHON:-python}"
audit_stamp="$(date -u +%Y%m%dT%H%M%SZ)_$$"
audit_out="$audit_repo/results/pems_native_response_diagnostic_$audit_stamp"
audit_log="$audit_repo/logs/pems_native_response_diagnostic_$audit_stamp.log"

mkdir -p "$audit_repo/logs"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

printf 'Read-only native-response audit\nOutput: %s\nLog: %s\n' "$audit_out" "$audit_log"
if "$audit_python" -u "$audit_dir/audit_native_response.py" \
    --repo-root "$audit_repo" \
    --out-dir "$audit_out" \
    --mode native --anchors 8 --probes 6 --seed 20261030 \
    2>&1 | tee "$audit_log"; then
    audit_code=0
else
    audit_code=${PIPESTATUS[0]}
fi
printf '\nReturn code: %s\nRead: %s/STATUS.md\n' "$audit_code" "$audit_out"
if [[ -f "$audit_out/STATUS.md" ]]; then
    "$audit_python" -c 'import sys; from pathlib import Path; print(Path(sys.argv[1]).read_text(encoding="utf-8"))' "$audit_out/STATUS.md"
fi
printf 'A completed diagnostic is NOT a full-certificate PASS.\n'
exit "$audit_code"
