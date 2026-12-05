#!/bin/zsh
# Fetches the pi coding agent (https://github.com/earendil-works/pi, MIT) that Desktop's Agent
# mode drives over RPC: the official self-contained macOS arm64 build of one pinned release,
# checked against its pinned SHA-256, extracted into build/pi/pi. The app ships this copy and
# no other copy: a new pi release is adopted by changing the pin below and re-running the checks.
set -euo pipefail

script_dir="${0:A:h}"
repo_dir="${script_dir:h}"
version="1.8.0"
archive="pi-darwin-arm64.tar.gz"
sha256="d5e34f47eea56ec0aad6ef1a3bebb7256dc33392cae5b642f51a35a8443604c4"
url="https://github.com/earendil-works/pi/releases/download/v${version}/${archive}"
cache_dir="${repo_dir}/build/pi-cache"
out_dir="${repo_dir}/build/pi"

install -d "${cache_dir}"
cached="${cache_dir}/${version}-${archive}"
if [[ ! -f "${cached}" ]] || [[ "$(shasum -a 256 "${cached}" | awk '{print $1}')" != "${sha256}" ]]; then
    rm -f "${cached}.part"
    curl --fail --location --silent --show-error --retry 3 --output "${cached}.part" "${url}"
    actual="$(shasum -a 256 "${cached}.part" | awk '{print $1}')"
    if [[ "${actual}" != "${sha256}" ]]; then
        rm -f "${cached}.part"
        print -u2 "pi ${version}: SHA-256 ${actual} instead of ${sha256}"
        exit 1
    fi
    mv "${cached}.part" "${cached}"
fi

staging="$(mktemp -d)"
trap 'rm -rf "${staging}"' EXIT
tar -xzf "${cached}" -C "${staging}"
[[ -x "${staging}/pi/pi" ]]
[[ "$("${staging}/pi/pi" --version)" == "${version}" ]]
rm -rf "${out_dir}"
install -d "${out_dir}"
mv "${staging}/pi" "${out_dir}/pi"
print "pi ${version} ready in ${out_dir}/pi"
