#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."

start_at="${LEAN_CHECKER_START_AT:-}"

find ILGProof ILGTower -type f -name '*.lean' -print | LC_ALL=C sort -u |
    while IFS= read -r source; do
  if [[ -n "$start_at" && "$source" < "$start_at" ]]; then
    continue
  fi
  case "$source" in
    ILGProof/BackwardTransfer.lean | ILGProof/Paper.lean | ILGProof/Paper/*.lean)
      printf 'Skipping declaration-free aggregation %s\n' "$source"
      continue
      ;;
  esac
  module="${source%.lean}"
  module="${module//\//.}"
  lake build --wfail "$module"
  printf 'Replaying %s\n' "$module"
  lake env leanchecker "$module"
done

printf 'Building public facades and audits\n'
lake build --wfail ILGProof.Paper ILGProof ILGProofAudit ILGTower ILGTowerAudit
