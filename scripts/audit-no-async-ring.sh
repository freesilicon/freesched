#!/usr/bin/env bash
# Static source audit: the Android SDK surface must perform zero
# async-ring syscalls and zero async-ring feature probing.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
#
# Scope: the #19 Android SDK sources and the android/ AAR tree. The
# forbidden tokens are assembled from fragments so this audit script
# does not match itself.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

PAT='io''_uring|__NR_''io''_uring|SYS_''io''_uring|io''_uring''_setup|lib''uring'

TARGETS=(
  include/fs_android_sdk.h
  src/fs_android_sdk.cpp
  include/fs_android_ahb_nnapi.h
  src/fs_android_ahb_nnapi.cpp
  android
)

EXISTING=()
for t in "${TARGETS[@]}"; do
  if [ -e "$t" ]; then EXISTING+=("$t"); fi
done

if grep -rInE "$PAT" "${EXISTING[@]}" 2>/dev/null; then
  echo "ERROR: forbidden async-ring reference found in Android SDK surface" >&2
  exit 1
fi

echo "Async-ring audit PASSED: 0 forbidden references in Android SDK surface."
