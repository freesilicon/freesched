#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Package and verify FreeSched Workbench v0.1.0 release artifacts locally.
# Outputs versioned APK + 3 AARs + SHA256SUMS.txt + release-manifest.json into
# gitignored runs/release-<version>/ without creating tags or publishing releases.
#
# Copyright 2026 FreeSilicon Contributors
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="${FREESCHED_RELEASE_VERSION:-0.1.0}"
OUT_DIR="${REPO_ROOT}/runs/release-v${VERSION}"

if [ -z "${ANDROID_HOME:-}" ] && [ -n "${ANDROID_SDK_ROOT:-}" ]; then
  export ANDROID_HOME="${ANDROID_SDK_ROOT}"
fi
if [ -z "${ANDROID_HOME:-}" ]; then
  echo "ERROR: ANDROID_HOME (or ANDROID_SDK_ROOT) must be set" >&2
  exit 1
fi

find_ndk_bin() {
  local tool="$1"
  local found
  found="$(ls -1 "${ANDROID_HOME}"/ndk/*/toolchains/llvm/prebuilt/*/bin/"${tool}" 2>/dev/null | tail -n 1 || true)"
  if [ -n "${found}" ]; then
    echo "${found}"
    return 0
  fi
  command -v "${tool}" 2>/dev/null || true
}

find_zipalign() {
  local found
  found="$(ls -1 "${ANDROID_HOME}"/build-tools/*/zipalign 2>/dev/null | tail -n 1 || true)"
  if [ -n "${found}" ]; then
    echo "${found}"
    return 0
  fi
  command -v zipalign 2>/dev/null || true
}

READELF_BIN="$(find_ndk_bin llvm-readelf)"
NM_BIN="$(find_ndk_bin llvm-nm)"
ZIPALIGN_BIN="$(find_zipalign)"
if [ -z "${READELF_BIN}" ] || [ -z "${NM_BIN}" ] || [ -z "${ZIPALIGN_BIN}" ]; then
  echo "ERROR: Missing llvm-readelf, llvm-nm, or zipalign under ANDROID_HOME=${ANDROID_HOME}" >&2
  exit 1
fi
export PATH="$(dirname "${READELF_BIN}"):$(dirname "${ZIPALIGN_BIN}"):${PATH}"

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

echo "=== [1/5] Gradle build, SDK publish, unit tests, and external consumer check ==="
gradle -p "${REPO_ROOT}/android" --no-daemon \
  :freesched-sdk:publish \
  :freesched-sdk:testDebugUnitTest \
  :freepvr-icd:assembleRelease \
  :runtime-llamacpp:assembleRelease \
  :workbench-app:assembleRelease \
  :sample-consumer:assembleDebug

SDK_AAR="${REPO_ROOT}/android/freesched-sdk/build/outputs/aar/freesched-sdk-release.aar"
RUNTIME_AAR="${REPO_ROOT}/android/runtime-llamacpp/build/outputs/aar/runtime-llamacpp-release.aar"
FREEPVR_AAR="${REPO_ROOT}/android/freepvr-icd/build/outputs/aar/freepvr-icd-release.aar"
WORKBENCH_APK="${REPO_ROOT}/android/workbench-app/build/outputs/apk/release/workbench-app-release.apk"

echo "=== [2/5] Verify 16 KiB ELF LOAD alignment and zipalign -P 16 ==="
"${REPO_ROOT}/scripts/verify-android-16k-aar.sh" "${SDK_AAR}"
"${REPO_ROOT}/scripts/verify-android-16k-aar.sh" "${RUNTIME_AAR}"
"${REPO_ROOT}/scripts/verify-android-16k-aar.sh" "${FREEPVR_AAR}"
"${REPO_ROOT}/scripts/verify-android-16k-aar.sh" "${WORKBENCH_APK}"

echo "=== [3/5] Verify zero direct libvulkan.so DT_NEEDED and 6 SME2 ABI exports ==="
TMP_AUDIT="$(mktemp -d)"
trap 'rm -rf "${TMP_AUDIT}"' EXIT
unzip -q -o "${WORKBENCH_APK}" 'lib/arm64-v8a/*.so' -d "${TMP_AUDIT}"

for so_file in "${TMP_AUDIT}"/lib/arm64-v8a/*.so; do
  if "${READELF_BIN}" -d "${so_file}" | grep -q 'libvulkan\.so'; then
    echo "ERROR: Direct DT_NEEDED libvulkan.so found in $(basename "${so_file}")" >&2
    exit 1
  fi
done
echo "OK 0 direct libvulkan.so DT_NEEDED entries across $(ls -1 "${TMP_AUDIT}"/lib/arm64-v8a/*.so | wc -l | tr -d ' ') shared libraries"

FREESCHED_SO="${TMP_AUDIT}/lib/arm64-v8a/libfreesched.so"
if [ ! -f "${FREESCHED_SO}" ]; then
  echo "ERROR: libfreesched.so missing from workbench APK" >&2
  exit 1
fi
EXPORTED_SYMS="$("${NM_BIN}" -D --defined-only "${FREESCHED_SO}")"
for sym in \
  fs_priv_sme2_supports_v1 \
  fs_priv_sme2_mul_mat_v1 \
  fs_priv_sme2_packed_size_v1 \
  fs_priv_sme2_pack_weights_v1 \
  fs_priv_sme2_mul_mat_packed_v1 \
  fs_priv_sme2_gemv_packed_slice_v1; do
  if ! printf '%s\n' "${EXPORTED_SYMS}" | grep -qw "${sym}"; then
    echo "ERROR: Missing required SME2 ABI symbol ${sym} in libfreesched.so" >&2
    exit 1
  fi
done
echo "OK all 6 frozen fs_priv_sme2_*_v1 symbols exported in libfreesched.so"

if [ ! -f "${TMP_AUDIT}/lib/arm64-v8a/libggml-freesched.so" ]; then
  echo "ERROR: libggml-freesched.so missing from workbench APK" >&2
  exit 1
fi
echo "OK libggml-freesched.so packaged in workbench APK"

echo "=== [4/5] Stage versioned artifacts and SHA256SUMS.txt ==="
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}"

cp "${WORKBENCH_APK}" "${OUT_DIR}/freesched-workbench-v${VERSION}-arm64-v8a.apk"
cp "${SDK_AAR}" "${OUT_DIR}/freesched-sdk-${VERSION}.aar"
cp "${RUNTIME_AAR}" "${OUT_DIR}/freesched-runtime-llamacpp-${VERSION}.aar"
cp "${FREEPVR_AAR}" "${OUT_DIR}/freesched-freepvr-icd-${VERSION}.aar"

(
  cd "${OUT_DIR}"
  : > SHA256SUMS.txt
  for f in \
    "freesched-workbench-v${VERSION}-arm64-v8a.apk" \
    "freesched-sdk-${VERSION}.aar" \
    "freesched-runtime-llamacpp-${VERSION}.aar" \
    "freesched-freepvr-icd-${VERSION}.aar"; do
    printf '%s  %s\n' "$(sha256_file "${f}")" "${f}" >> SHA256SUMS.txt
  done
)

echo "=== [5/5] Write release-manifest.json ==="
python3 - "${REPO_ROOT}" "${OUT_DIR}" "${VERSION}" <<'PY'
import hashlib, json, os, subprocess, sys
repo_root, out_dir, version = sys.argv[1:4]
pin = json.load(open(os.path.join(repo_root, "android", "freepvr-icd", "freepvr-pin.json")))
git_sha = subprocess.check_output(["git", "-C", repo_root, "rev-parse", "HEAD"], text=True).strip()
artifacts = []
for name in [
    f"freesched-workbench-v{version}-arm64-v8a.apk",
    f"freesched-sdk-{version}.aar",
    f"freesched-runtime-llamacpp-{version}.aar",
    f"freesched-freepvr-icd-{version}.aar",
]:
    path = os.path.join(out_dir, name)
    h = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    artifacts.append({
        "name": name,
        "bytes": os.path.getsize(path),
        "sha256": h.hexdigest(),
    })
manifest = {
    "schema": "freesched.android_release_manifest.v1",
    "version": version,
    "git_commit": git_sha,
    "abi": "arm64-v8a",
    "page_alignment_bytes": 16384,
    "freepvr_pin": {
        "tag": pin["tag"],
        "commit": pin["commit"],
        "so_sha256": pin["so_sha256"],
    },
    "artifacts": artifacts,
}
with open(os.path.join(out_dir, "release-manifest.json"), "w") as out:
    json.dump(manifest, out, indent=2)
    out.write("\n")
PY

echo "=== Release artifacts ready under ${OUT_DIR} ==="
ls -lh "${OUT_DIR}"
cat "${OUT_DIR}/SHA256SUMS.txt"
