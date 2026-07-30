#!/usr/bin/env bash
# Download and unpack a pinned OpenTTD release plus the OpenGFX base set.
#
# The version is pinned because OpenTTD's behaviour is part of the benchmark's
# identity: a run recorded against one release is not comparable with a run
# against another. Keep OPENTTD_VERSION in step with OPENTTD_PINNED_VERSION in
# benchmark/version.py.
set -euo pipefail

OPENTTD_VERSION="${OPENTTD_VERSION:-14.1}"
OPENGFX_VERSION="${OPENGFX_VERSION:-7.1}"
CACHE_DIR="${CACHE_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.cache/openttd}"

case "$(uname -m)" in
  x86_64|amd64) ARCH="amd64" ;;
  aarch64|arm64) ARCH="arm64" ;;
  *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

TARBALL="openttd-${OPENTTD_VERSION}-linux-generic-${ARCH}.tar.xz"
TARGET="${CACHE_DIR}/openttd-${OPENTTD_VERSION}-linux-generic-${ARCH}"

mkdir -p "${CACHE_DIR}"

if [[ -x "${TARGET}/openttd" ]]; then
  echo "OpenTTD ${OPENTTD_VERSION} already present at ${TARGET}"
else
  echo "Downloading OpenTTD ${OPENTTD_VERSION} (${ARCH})..."
  curl -fsSL -o "${CACHE_DIR}/${TARBALL}" \
    "https://cdn.openttd.org/openttd-releases/${OPENTTD_VERSION}/${TARBALL}"
  tar -xJf "${CACHE_DIR}/${TARBALL}" -C "${CACHE_DIR}"
  rm -f "${CACHE_DIR}/${TARBALL}"
fi

# A graphics set is required even for a dedicated server: without one OpenTTD
# exits with "Failed to find a graphics set" before it ever opens a port.
if [[ ! -d "${TARGET}/baseset/opengfx-${OPENGFX_VERSION}" ]]; then
  echo "Downloading OpenGFX ${OPENGFX_VERSION}..."
  curl -fsSL -o "${CACHE_DIR}/opengfx.zip" \
    "https://cdn.openttd.org/opengfx-releases/${OPENGFX_VERSION}/opengfx-${OPENGFX_VERSION}-all.zip"
  ( cd "${TARGET}/baseset" \
    && unzip -oq "${CACHE_DIR}/opengfx.zip" \
    && tar -xf "opengfx-${OPENGFX_VERSION}.tar" )
  rm -f "${CACHE_DIR}/opengfx.zip"
fi

echo
echo "OpenTTD binary: ${TARGET}/openttd"
echo "Export it for the benchmark with:"
echo "  export OPENTTD_BINARY=${TARGET}/openttd"
