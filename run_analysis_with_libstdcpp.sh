#!/usr/bin/env bash
# Launcher to run analysis.py while preloading a local libstdc++ if available.
# It doesn't modify system files — it only sets LD_PRELOAD for the child process.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="$SCRIPT_DIR/.pixi/envs/default/bin/python"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="/home/swx520/pynml/.pixi/envs/default/bin/python"
fi

# Candidate locations to look for a newer libstdc++.so.6
LOCAL_LIBS=(
  "$SCRIPT_DIR/lib/libstdc++.so.6"
  "$SCRIPT_DIR/.local/lib/libstdc++.so.6"
  "$SCRIPT_DIR/.pixi/envs/default/lib/libstdc++.so.6"
  "/usr/local/lib/libstdc++.so.6"
)

for l in "${LOCAL_LIBS[@]}"; do
  if [ -f "$l" ]; then
    export LD_PRELOAD="$l${LD_PRELOAD:+:$LD_PRELOAD}"
    echo "Preloading $l"
    break
  fi
done

exec "$PYTHON_BIN" "$SCRIPT_DIR/03_network_analysis/analysis.py" "$@"
