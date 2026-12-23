#!/bin/bash
# Build xgrammar from mlc-ai/xgrammar#989 plus the Qwen template-newline fix on top of it (xgrammar/README.md) and
# install it over the release vLLM pins. Without it, a maxLength on a tool's string parameter puts Qwen's XML tool
# grammar on a slow path under TOOL_STRICT=parameter: ~78 ms per token mask, decode ~170 -> ~7 tok/s.
# Needs git, a C++20 compiler and network (pip fetches the build backend). No GPU.
# usage: bash xgrammar/install.sh        env: PY (venv python, default venv/bin/python)
set -e
PY=${PY:-venv/bin/python}
HERE=$(cd "$(dirname "$0")" && pwd)
read -r REPO COMMIT < "$HERE/PIN"
W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
git -C "$W" init -q src
git -C "$W/src" fetch -q "$REPO" "$COMMIT"
# the release tags live upstream, not on the fork; the wheel's version comes from git describe
git -C "$W/src" fetch -q --tags https://github.com/mlc-ai/xgrammar
git -C "$W/src" checkout -q "$COMMIT"
[ "$(git -C "$W/src" rev-parse HEAD)" = "$COMMIT" ] || { echo "xgrammar: fetched $(git -C "$W/src" rev-parse HEAD), PIN says $COMMIT"; exit 1; }
git -C "$W/src" submodule update -q --init --recursive --depth 1   # dlpack, picojson
# The pinned core defaults to C++17 but TVM-FFI requires C++20 for the
# bindings. GCC 13's std::variant differs across these language modes and
# LTO diagnoses ODR violations. Align every target; keep LTO and -Werror.
# Fail on source drift rather than silently skipping the fix.
"$PY" - "$W/src/CMakeLists.txt" <<'PYCODE'
import pathlib
import sys
path = pathlib.Path(sys.argv[1])
source = path.read_text()
old = "set(CMAKE_CXX_STANDARD 17)"
new = "set(CMAKE_CXX_STANDARD 20)"
if source.count(old) != 1:
    raise SystemExit("xgrammar: expected exactly one C++17 setting; review pinned source")
path.write_text(source.replace(old, new))
print("xgrammar: aligned core and bindings to C++20", flush=True)
PYCODE
"$PY" -m pip wheel -q --no-deps -w "$W/dist" "$W/src"
"$PY" -m pip install -q --no-deps --force-reinstall "$W"/dist/xgrammar-*.whl
"$PY" "$HERE/check.py"
"$PY" -c "import vllm.v1.structured_output.backend_xgrammar"
