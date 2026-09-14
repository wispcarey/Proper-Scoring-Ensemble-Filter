#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$REPO_ROOT"

PYTHON_BIN="${PYTHON_BIN:-python}"
DATASET="${DATASET:-lorenz63}"
DEVICE="${DEVICE:-cpu}"
case "$DATASET" in
  lorenz63) DEFAULT_SIGMA_Y=2.0 ;;
  doubling1d) DEFAULT_SIGMA_Y=0.2 ;;
  *) DEFAULT_SIGMA_Y=1.0 ;;
esac
SIGMA_Y="${SIGMA_Y:-$DEFAULT_SIGMA_Y}"
OBS_FN="${OBS_FN:-default}"
PF_N="${PF_N:-1000}"
LOCALIZATION="${LOCALIZATION:-auto}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
DRY_RUN="${DRY_RUN:-false}"

cmd=(
  "$PYTHON_BIN" -m psef.plotting.pf_results
  --dataset "$DATASET"
  --device "$DEVICE"
  --sigma_y "$SIGMA_Y"
  --obs_fn "$OBS_FN"
  --pf_N "$PF_N"
  --normal_output
)

if [[ "$LOCALIZATION" == "false" || "$DATASET" == "lorenz63" || "$DATASET" == "doubling1d" ]]; then
  cmd+=(--no_localization)
fi

if [[ -n "$EXTRA_ARGS" ]]; then
  cmd+=($EXTRA_ARGS)
fi

printf 'Running:'
printf ' %q' "${cmd[@]}"
printf '\n'

if [[ "$DRY_RUN" == "true" ]]; then
  exit 0
fi

"${cmd[@]}"
