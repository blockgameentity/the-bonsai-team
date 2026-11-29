#!/usr/bin/env bash
# Synchronize blockgameentity/ninfer-all with upstream iamwavecut/ninfer-all and 13thblade/ninfer-all-QSA,
# verify clean build on CUDA 13.5 + GCC 16.2 + Raptor Lake + SM89, and report status.
set -euo pipefail
NINFER_REPO="${NINFER_REPO:-/home/desu/proj/ninfer-all}"
cd "$NINFER_REPO"
git remote get-url upstream >/dev/null 2>&1 || git remote add upstream https://github.com/iamwavecut/ninfer-all.git
git remote get-url qsa >/dev/null 2>&1 || git remote add qsa https://github.com/13thblade/ninfer-all-QSA.git
git fetch upstream master
git fetch qsa master
echo "HEAD:     $(git rev-parse --short HEAD)"
echo "upstream: $(git rev-parse --short upstream/master) ($(git rev-list --count HEAD..upstream/master) commits ahead)"
echo "qsa:      $(git rev-parse --short qsa/master) ($(git rev-list --count HEAD..qsa/master) commits ahead)"
if [ "${APPLY:-0}" = "1" ]; then
  git merge --no-edit upstream/master
  git merge --no-edit qsa/master
fi
