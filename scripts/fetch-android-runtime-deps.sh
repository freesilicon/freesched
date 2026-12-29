#!/usr/bin/env bash
# Fetch pinned Android runtime dependencies into gitignored runs/android-deps/.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEPS_ROOT="${REPO_ROOT}/runs/android-deps"
mkdir -p "${DEPS_ROOT}"

LLAMA_COMMIT="7c3a2127f64eb579177cd73ac1a3d83f01a1d545"
VULKAN_HEADERS_TAG="vulkan-sdk-1.4.309.0"
SPIRV_HEADERS_TAG="vulkan-sdk-1.4.309.0"

PIN_JSON="${REPO_ROOT}/android/freepvr-icd/freepvr-pin.json"
FREEPVR_TAG="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tag"])' "${PIN_JSON}")"
FREEPVR_ASSET="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["asset_name"])' "${PIN_JSON}")"
FREEPVR_URL="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["asset_url"])' "${PIN_JSON}")"
FREEPVR_ASSET_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["asset_sha256"])' "${PIN_JSON}")"
FREEPVR_SO="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["so_name"])' "${PIN_JSON}")"
FREEPVR_SO_SHA="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["so_sha256"])' "${PIN_JSON}")"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

echo "=== [1/4] llama.cpp (${LLAMA_COMMIT}) ==="
LLAMA_DST="${DEPS_ROOT}/llama.cpp"
if [ -n "${FREESCHED_LLAMACPP_DIR:-}" ]; then
  if [ -e "${LLAMA_DST}" ] || [ -L "${LLAMA_DST}" ]; then
    rm -rf "${LLAMA_DST}"
  fi
  ln -s "${FREESCHED_LLAMACPP_DIR}" "${LLAMA_DST}"
elif [ ! -d "${LLAMA_DST}/.git" ]; then
  git init "${LLAMA_DST}"
  git -C "${LLAMA_DST}" remote add origin https://github.com/ggml-org/llama.cpp.git
  git -C "${LLAMA_DST}" fetch --depth 1 origin "${LLAMA_COMMIT}"
  git -C "${LLAMA_DST}" checkout --detach "${LLAMA_COMMIT}"
fi
ACTUAL_LLAMA="$(git -C "${LLAMA_DST}" rev-parse HEAD)"
if [ "${ACTUAL_LLAMA}" != "${LLAMA_COMMIT}" ] && [ "${FREESCHED_ALLOW_UNPINNED_LLAMACPP:-0}" != "1" ]; then
  echo "ERROR: llama.cpp HEAD ${ACTUAL_LLAMA} != pinned ${LLAMA_COMMIT}" >&2
  exit 1
fi
echo "OK llama.cpp @ ${ACTUAL_LLAMA}"
for PATCH_FILE in "${REPO_ROOT}/android/runtime-llamacpp/patches/"*.patch; do
  [ -f "${PATCH_FILE}" ] || continue
  PATCH_BASE="$(basename "${PATCH_FILE}")"
  if git -C "${LLAMA_DST}" apply --reverse --check "${PATCH_FILE}" >/dev/null 2>&1; then
    echo "OK llama.cpp patch already applied: ${PATCH_BASE}"
  else
    git -C "${LLAMA_DST}" apply "${PATCH_FILE}"
    echo "Applied llama.cpp patch: ${PATCH_BASE}"
  fi
done

echo "=== [2/4] Vulkan-Headers + bundled Vulkan-Hpp (${VULKAN_HEADERS_TAG}) ==="
VK_INC="${DEPS_ROOT}/vulkan-include"
VK_HDR_SRC="${DEPS_ROOT}/Vulkan-Headers"
if [ ! -f "${VK_INC}/vulkan/vulkan.hpp" ]; then
  mkdir -p "${VK_INC}"
  if [ ! -d "${VK_HDR_SRC}/.git" ]; then
    git clone --depth 1 --branch "${VULKAN_HEADERS_TAG}" https://github.com/KhronosGroup/Vulkan-Headers.git "${VK_HDR_SRC}"
  fi
  cp -R "${VK_HDR_SRC}/include/"* "${VK_INC}/"
fi
grep -E 'VK_HEADER_VERSION ' "${VK_INC}/vulkan/vulkan_core.h" | head -n 1

echo "=== [3/4] SPIRV-Headers (${SPIRV_HEADERS_TAG}) ==="
SPIRV_SRC="${DEPS_ROOT}/SPIRV-Headers"
if [ ! -f "${SPIRV_SRC}/include/spirv/unified1/spirv.hpp" ]; then
  git clone --depth 1 --branch "${SPIRV_HEADERS_TAG}" https://github.com/KhronosGroup/SPIRV-Headers.git "${SPIRV_SRC}"
fi
echo "OK SPIRV-Headers @ $(git -C "${SPIRV_SRC}" rev-parse --short HEAD)"

echo "=== [4/4] FreePVR ICD (${FREEPVR_TAG}) ==="
FPVR_DIR="${DEPS_ROOT}/freepvr"
mkdir -p "${FPVR_DIR}"
ZIP_PATH="${FPVR_DIR}/${FREEPVR_ASSET}"
SO_PATH="${FPVR_DIR}/${FREEPVR_SO}"
if [ ! -f "${SO_PATH}" ] || [ "$(sha256_file "${SO_PATH}")" != "${FREEPVR_SO_SHA}" ]; then
  if [ ! -f "${ZIP_PATH}" ] || [ "$(sha256_file "${ZIP_PATH}")" != "${FREEPVR_ASSET_SHA}" ]; then
    if command -v gh >/dev/null 2>&1; then
      gh release download "${FREEPVR_TAG}" -R freesilicon/mesa -p "${FREEPVR_ASSET}" -D "${FPVR_DIR}" --clobber
    else
      curl -fL --retry 3 -o "${ZIP_PATH}" "${FREEPVR_URL}"
    fi
  fi
  GOT_ZIP_SHA="$(sha256_file "${ZIP_PATH}")"
  if [ "${GOT_ZIP_SHA}" != "${FREEPVR_ASSET_SHA}" ]; then
    echo "ERROR: FreePVR zip SHA-256 mismatch: expected ${FREEPVR_ASSET_SHA}, got ${GOT_ZIP_SHA}" >&2
    exit 1
  fi
  rm -rf "${FPVR_DIR}/extract"
  mkdir -p "${FPVR_DIR}/extract"
  unzip -o -q "${ZIP_PATH}" -d "${FPVR_DIR}/extract"
  FOUND_SO="$(find "${FPVR_DIR}/extract" -name "${FREEPVR_SO}" -type f | head -n 1 || true)"
  if [ -z "${FOUND_SO}" ]; then
    echo "ERROR: ${FREEPVR_SO} not found inside ${FREEPVR_ASSET}" >&2
    exit 1
  fi
  cp "${FOUND_SO}" "${SO_PATH}"
fi
GOT_SO_SHA="$(sha256_file "${SO_PATH}")"
if [ "${GOT_SO_SHA}" != "${FREEPVR_SO_SHA}" ]; then
  echo "ERROR: FreePVR SO SHA-256 mismatch: expected ${FREEPVR_SO_SHA}, got ${GOT_SO_SHA}" >&2
  exit 1
fi
"${REPO_ROOT}/scripts/verify-android-16k-aar.sh" "${SO_PATH}"
echo "All Android runtime dependencies verified under ${DEPS_ROOT}"
