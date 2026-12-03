#!/usr/bin/env bash
# Exact ordered migration check against a disposable upstream source checkout.
# Does not change the fork pin, installed runtime, or source clone's current branch.
set -euo pipefail
if [ "$#" -lt 1 ] || [ "$#" -gt 2 ]; then
  echo "usage: bash scripts/check-vllm-migration.sh /path/to/vllm-source [v0.34.0]" >&2
  exit 2
fi
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
source=$(cd -- "$1" && pwd)
ref=v0.34.0
if [ "$#" -eq 2 ]; then ref=$2; fi
commit=$(git -C "$source" rev-parse --verify "$ref^{commit}")
work=$(mktemp -d)
added=0
cleanup() {
  if [ "$added" = 1 ]; then
    git -C "$source" worktree remove --force "$work/source" || {
      echo "Could not remove temporary worktree: $work/source" >&2
      return 1
    }
  fi
  rm -rf -- "$work"
}
trap cleanup EXIT
git -C "$source" worktree add --detach "$work/source" "$commit"
added=1
echo "Checking upstream commit $commit against $(git -C "$root" rev-parse HEAD)"
# Existing upstream helper stages every touched file, applies exact context in
# order, and stops on first conflict. Do not skip patches to fabricate a pass.
bash "$root/patches/apply.sh" "$work/source/vllm"
bash "$root/patches/apply.sh" --kvarn "$work/source/vllm"
echo "Ordered patch application passed; build, plugin install and GPU tests still required."
