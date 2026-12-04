#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"

if ! command -v lake >/dev/null 2>&1; then
  printf '%s\n' 'Lake is required. Install standard elan/Lean first; see PROOF_NOTES.txt.' >&2
  exit 2
fi

lake env lean --version
if grep -nE '(^|[[:space:]])(sorry|admit)([[:space:]]|$)|^[[:space:]]*(axiom|constant)[[:space:]]' \
    RouteCert.lean RouteCert/*.lean; then
  printf '%s\n' 'Proof placeholder or new axiom found; refusing verification.' >&2
  exit 3
fi

lake build
audit="$(lake env lean RouteCert.lean 2>&1)" || { printf '%s\n' "$audit" >&2; exit 4; }
printf '%s\n' "$audit"
if printf '%s\n' "$audit" | grep -q 'sorryAx'; then
  printf '%s\n' 'An audited theorem depends on sorryAx.' >&2
  exit 5
fi
printf '%s\n' 'Lean build and the selected axiom audit passed.'
