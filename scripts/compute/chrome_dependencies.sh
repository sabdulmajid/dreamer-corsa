#!/usr/bin/env bash
# Extract required Ubuntu libraries into a project directory. No sudo or apt install.
set -euo pipefail
: "${DC_PROJECT_ROOT:?Set persistent project directory}"
: "${CORSA_CHROME_PATH:?Set the installed Chromium executable}"
library_root="$DC_PROJECT_ROOT/env/browser-libs"
package_cache="$DC_PROJECT_ROOT/cache/browser-debs"
mkdir -p "$library_root" "$package_cache"
export LD_LIBRARY_PATH="$library_root/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ldd "$CORSA_CHROME_PATH" > "$library_root/ldd-before.txt"
if grep -q 'not found' "$library_root/ldd-before.txt"; then
  # These are the observed missing libraries and the GBM package dependencies.
  packages=()
  for pair in 'libasound.so.2:libasound2' 'libgbm.so.1:libgbm1' \
              'libwayland-server.so.0:libwayland-server0' 'libxcb-randr.so.0:libxcb-randr0'; do
    library="${pair%%:*}"; package="${pair##*:}"
    if ! ldconfig -p | grep -F "$library " >/dev/null && ! test -e "$library_root/usr/lib/x86_64-linux-gnu/$library"; then
      version="$(apt-cache policy "$package" | awk '/Candidate:/ {print $2; exit}')"
      [[ -n "$version" && "$version" != '(none)' ]] || { echo "No package candidate: $package" >&2; exit 1; }
      packages+=("$package=$version")
    fi
  done
  if (( ${#packages[@]} )); then
    (cd "$package_cache" && apt-get download "${packages[@]}")
    printf '%s\n' "${packages[@]}" >> "$library_root/package-versions.txt"
    for package_file in "$package_cache"/*.deb; do
      sha256sum "$package_file" >> "$library_root/package-sha256.txt"
      dpkg-deb -x "$package_file" "$library_root"
    done
  fi
fi
ldd "$CORSA_CHROME_PATH" > "$library_root/ldd-after.txt"
if grep -q 'not found' "$library_root/ldd-after.txt"; then cat "$library_root/ldd-after.txt" >&2; exit 1; fi
"$CORSA_CHROME_PATH" --version
