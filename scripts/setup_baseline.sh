#!/usr/bin/env bash
# Rebuild the simulator used for the TREC 2026 UserSim runs.
#
# Clones the organisers' baseline client at the commit this work was developed
# against, applies the patch scripts in the order they were written, and
# installs the two-stage strategy.
#
# Usage:
#   scripts/setup_baseline.sh [DEST]              # code state for the runs made after patch 12
#   SKIP_PATCH12=1 scripts/setup_baseline.sh DEST # code state before patch 12
#
# See README.md for which submitted run used which state.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="${1:-trec-usersim-baseline}"
BASELINE_REPO="https://github.com/TREC-UserSim/trec-usersim-baseline.git"
BASELINE_COMMIT="e04d2ae6c0c91071dc869d17ba9f337fd5ec8c3a"   # 2026-09-22

PATCHES=(
  patch_simulator
  patch2_persona_and_retry
  patch3_stageb
  patch4_token_budget
  patch5_acts_and_stopping
  patch6_task2_stopping
  patch7_continue_after_final
  patch8_safe_504
  patch9_grounded_mode
  patch9_split_grounding
  patch10_transient_retry
  patch11_timeout
)
if [[ "${SKIP_PATCH12:-0}" != "1" ]]; then
  PATCHES+=(patch12_stopping)
fi

if [[ -e "$DEST" ]]; then
  echo "error: $DEST already exists; choose another directory" >&2
  exit 1
fi

git clone -q "$BASELINE_REPO" "$DEST"
cd "$DEST"
git checkout -q "$BASELINE_COMMIT"

# The patches edit the strategy file in place, so start from its first version.
cp "$HERE/history/two_stage_strategy_v0.py" simulator/src/two_stage_strategy.py

for p in "${PATCHES[@]}"; do
  echo "== $p"
  python3 "$HERE/patches/$p.py" | head -1
done

if [[ "${SKIP_PATCH12:-0}" != "1" ]]; then
  # Install the strategy file exactly as it ran. It differs from the file the
  # patch chain just produced only by a repeated _call_with_retry definition.
  cp "$HERE/src/two_stage_strategy.py" simulator/src/two_stage_strategy.py
fi

for f in simulator/src/two_stage_strategy.py simulator/src/user_simulator.py \
         simulator/src/api_client.py simulator/examples/complete_run.py; do
  python3 -c "import ast, sys; ast.parse(open(sys.argv[1]).read())" "$f"
done

echo
echo "Patched baseline ready in $DEST"
echo "Next: create $DEST/.env (BASE_URL, TEAM_NAME, AUTH_TOKEN, LLM_MODEL) and see README.md"
