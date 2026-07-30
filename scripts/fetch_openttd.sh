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

# OpenTTD publishes one universal macOS build and per-architecture Linux builds,
# so the platform decides both the file name and where the binary ends up inside
# it. Getting this wrong downloads a Linux ELF onto a Mac, which fails later and
# confusingly.
case "$(uname -s)" in
  Darwin)
    PLATFORM="macos-universal"
    ARCHIVE="openttd-${OPENTTD_VERSION}-macos-universal.zip"
    TARGET="${CACHE_DIR}/openttd-${OPENTTD_VERSION}-macos-universal"
    BINARY_REL="OpenTTD.app/Contents/MacOS/openttd"
    BASESET_REL="OpenTTD.app/Contents/Resources/baseset"
    ;;
  Linux)
    case "$(uname -m)" in
      x86_64|amd64) ARCH="amd64" ;;
      aarch64|arm64) ARCH="arm64" ;;
      *) echo "unsupported architecture: $(uname -m)" >&2; exit 1 ;;
    esac
    PLATFORM="linux-generic-${ARCH}"
    ARCHIVE="openttd-${OPENTTD_VERSION}-${PLATFORM}.tar.xz"
    TARGET="${CACHE_DIR}/openttd-${OPENTTD_VERSION}-${PLATFORM}"
    BINARY_REL="openttd"
    BASESET_REL="baseset"
    ;;
  *) echo "unsupported platform: $(uname -s)" >&2; exit 1 ;;
esac

mkdir -p "${CACHE_DIR}"

if [[ -x "${TARGET}/${BINARY_REL}" ]]; then
  echo "OpenTTD ${OPENTTD_VERSION} already present at ${TARGET}"
else
  echo "Downloading OpenTTD ${OPENTTD_VERSION} (${PLATFORM})..."
  curl -fsSL -o "${CACHE_DIR}/${ARCHIVE}" \
    "https://cdn.openttd.org/openttd-releases/${OPENTTD_VERSION}/${ARCHIVE}"
  mkdir -p "${TARGET}"
  case "${ARCHIVE}" in
    *.zip)   unzip -oq "${CACHE_DIR}/${ARCHIVE}" -d "${TARGET}" ;;
    *.tar.xz) tar -xJf "${CACHE_DIR}/${ARCHIVE}" -C "${CACHE_DIR}" ;;
  esac
  rm -f "${CACHE_DIR}/${ARCHIVE}"
fi

# A graphics set is required even for a dedicated server: without one OpenTTD
# exits with "Failed to find a graphics set" before it ever opens a port.
if [[ ! -d "${TARGET}/${BASESET_REL}/opengfx-${OPENGFX_VERSION}" ]]; then
  echo "Downloading OpenGFX ${OPENGFX_VERSION}..."
  curl -fsSL -o "${CACHE_DIR}/opengfx.zip" \
    "https://cdn.openttd.org/opengfx-releases/${OPENGFX_VERSION}/opengfx-${OPENGFX_VERSION}-all.zip"
  ( cd "${TARGET}/${BASESET_REL}" \
    && unzip -oq "${CACHE_DIR}/opengfx.zip" \
    && tar -xf "opengfx-${OPENGFX_VERSION}.tar" )
  rm -f "${CACHE_DIR}/opengfx.zip"
fi

# The bridge imports OpenTTD's own road pathfinder, which no longer ships with
# the game. Fetched rather than committed: three separately-licensed GPL v2
# packages have no business living in this repository.
LIBRARY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/benchmark/openttd/game/library"
if compgen -G "${LIBRARY_DIR}/*.tar" > /dev/null; then
  echo "GameScript libraries already present in ${LIBRARY_DIR}"
else
  echo "Fetching GameScript libraries (Pathfinder.Road and dependencies)..."
  OPENTTD_BINARY="${TARGET}/${BINARY_REL}" \
    python3 "$(dirname "${BASH_SOURCE[0]}")/fetch_script_libraries.py" \
    --destination "${LIBRARY_DIR}"
fi

echo
echo "OpenTTD binary: ${TARGET}/${BINARY_REL}"
echo "Export it for the benchmark with:"
echo "  export OPENTTD_BINARY=${TARGET}/${BINARY_REL}"
