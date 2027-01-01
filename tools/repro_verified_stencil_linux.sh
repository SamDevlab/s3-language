#!/usr/bin/env bash
# End-to-end clean-Linux reproduction for S3 Verified Compute (2D 5-point stencil).
# Builds the trusted V3 native package, libs3compute_host.so, and scientific_host_demo,
# verifies bit-exact parity against the C -O2 reference oracle, and checks deterministic
# invalid-input diagnostics in an exclusive mktemp subdirectory (preserving any
# existing contents of the user-supplied base directory).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_DIR="${1:-/tmp}"
WIDTH="${S3_STENCIL_WIDTH:-64}"
HEIGHT="${S3_STENCIL_HEIGHT:-64}"

mkdir -p "$BASE_DIR"
WORKDIR="$(mktemp -d "${BASE_DIR%/}/s3-verified-stencil-XXXXXX")"
mkdir -p "$WORKDIR/packages" "$WORKDIR/dist"

echo "[0/5] Using exclusive workdir: $WORKDIR"

echo "[1/5] Building trusted native V3 package for stencil5point..."
python3 "$REPO_ROOT/tools/build_compute_packages.py" \
  --kernels stencil5point \
  --output "$WORKDIR/packages"

echo "[2/5] Building native C host API library (libs3compute_host.so)..."
python3 "$REPO_ROOT/tools/build_compute_host_api.py" \
  --output "$WORKDIR/dist/libs3compute_host.so"

echo "[3/5] Compiling standalone host runner with C -O2 reference oracle..."
gcc -O2 \
  -I"$REPO_ROOT/bootstrap/s3" \
  -I"$REPO_ROOT/examples/compute" \
  "$REPO_ROOT/examples/compute/scientific_host_demo.c" \
  "$REPO_ROOT/examples/compute/scientific_stencil_reference.c" \
  -L"$WORKDIR/dist" -ls3compute_host \
  -Wl,-rpath,'$ORIGIN' \
  -o "$WORKDIR/dist/scientific_host_demo"

cp -a "$WORKDIR/packages/stencil5point" "$WORKDIR/dist/stencil5point"

echo "[4/5] Running standalone Linux verification outside repository (${WIDTH}x${HEIGHT})..."
(
  cd "$WORKDIR/dist"
  ./scientific_host_demo ./stencil5point "$WIDTH" "$HEIGHT" ./output.i64
)

echo "[5/5] Verifying deterministic invalid-input diagnostics..."
set +e
INVALID_DIM_OUT=$(cd "$WORKDIR/dist" && ./scientific_host_demo ./stencil5point 2 "$HEIGHT" ./bad.i64 2>&1)
INVALID_DIM_RC=$?
set -e
if [ "$INVALID_DIM_RC" -ne 2 ]; then
  echo "FAIL: expected exit code 2 for width=2, got $INVALID_DIM_RC ($INVALID_DIM_OUT)" >&2
  exit 1
fi
echo "INVALID_DIM_DIAGNOSTIC rc=$INVALID_DIM_RC msg='$INVALID_DIM_OUT'"

# Also verify C host ABI rejects out-of-domain input (> 255) deterministically
cat <<'EOF' > "$WORKDIR/check_invalid_domain.c"
#include "compute_host.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 2) return 99;
    S3ComputeSession *session = NULL;
    char err[192] = {0};
    int rc = s3_compute_session_open(argv[1], "stencil5point", 4, 4, &session, err, sizeof(err));
    if (rc != S3_COMPUTE_OK) {
        fprintf(stderr, "unexpected open failure (%d): %s\n", rc, err);
        return 98;
    }
    int64_t bad_state[16] = {0};
    bad_state[5] = 300; // violates [0, 255] domain contract
    rc = s3_compute_session_reset(session, bad_state, 16);
    (void)s3_compute_session_last_error(session, err, sizeof(err));
    printf("INVALID_DOMAIN_DIAGNOSTIC rc=%d msg='%s'\n", rc, err);
    (void)s3_compute_session_close(&session);
    return rc == S3_COMPUTE_ERR_ARGUMENT ? 0 : 1;
}
EOF
gcc -O2 -I"$REPO_ROOT/bootstrap/s3" "$WORKDIR/check_invalid_domain.c" \
  -L"$WORKDIR/dist" -ls3compute_host -Wl,-rpath,"$WORKDIR/dist" \
  -o "$WORKDIR/check_invalid_domain"
"$WORKDIR/check_invalid_domain" "$WORKDIR/dist/stencil5point"

echo "VERIFIED_COMPUTE_STENCIL_LINUX_REPRO=PASS workdir=$WORKDIR/dist"
