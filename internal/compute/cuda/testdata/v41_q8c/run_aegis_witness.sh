#!/usr/bin/env bash
# run_aegis_witness.sh - build and run the v41 q8 contract witness on an Aegis CUDA node.
#
# Usage: run_aegis_witness.sh <ssh-alias> <hostiq-source-git-dir> <hostiq-commit>
#   e.g. run_aegis_witness.sh aegis C:/work/fak/.worktrees/ticket-ds41-hostiq-cpu-kernels-20261201 b1909672c7
#
# Stages the CPU reference (hostiq.c/.h and the Go grid tables, extracted with git show at the
# given commit) next to the witness, ships the bundle, and runs the build and witness on the node
# under setsid so the run survives the ssh session. Prints WITNESS_DONE when the remote run ends.
# Requires an nvlease share or measure lease on the node (acquire it before running).
set -euo pipefail

ALIAS="${1:?ssh alias}"
HOSTIQ_GIT="${2:?hostiq git worktree}"
HOSTIQ_SHA="${3:?hostiq commit}"

HERE="$(cd "$(dirname "$0")" && pwd)"
CUDA_DIR="$(cd "$HERE/../.." && pwd)"          # internal/compute/cuda
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
mkdir -p "$STAGE/testdata/v41_q8c"

# CPU reference from the hostiq lane (read-only, pinned commit).
git -C "$HOSTIQ_GIT" show "$HOSTIQ_SHA:internal/compute/hostiq/hostiq.c" > "$STAGE/testdata/v41_q8c/hostiq.c"
git -C "$HOSTIQ_GIT" show "$HOSTIQ_SHA:internal/compute/hostiq/hostiq.h" > "$STAGE/testdata/v41_q8c/hostiq.h"
git -C "$HOSTIQ_GIT" show "$HOSTIQ_SHA:internal/compute/hostiq/tables_gen.go" \
  | awk '
    /^var iq2xxsGrid/ { print "static const uint64_t ref_iq2xxs[256] = {"; p = 1; next }
    /^var iq2xsGrid/  { print "static const uint64_t ref_iq2xs[512] = {"; p = 1; next }
    /^var iq1sGrid/   { print "static const uint64_t ref_iq1s[2048] = {"; p = 1; next }
    /^var ksignsIQ2XS/ { print "static const uint8_t ref_ksigns[128] = {"; p = 1; next }
    p && /^}/ { print "};"; p = 0; next }
    p { print }' > "$STAGE/testdata/v41_q8c/ref_tables.inc"

# Device sources: the fragments and the witness, laid out as in the repo tree.
cp "$CUDA_DIR/iq_gemv.cuh" "$CUDA_DIR/v41_q8c_mmid.cuh" "$STAGE/"
cp "$HERE/v41_q8c_witness.cu" "$STAGE/testdata/v41_q8c/"

REMOTE="q8w-$(date -u +%Y%m%dT%H%M%SZ)"
ssh "$ALIAS" "mkdir -p \$HOME/$REMOTE/internal/compute/cuda/testdata/v41_q8c"
# Lay the device fragments where the witness's relative includes expect them.
scp -q "$STAGE/iq_gemv.cuh" "$STAGE/v41_q8c_mmid.cuh" "$ALIAS:$REMOTE/internal/compute/cuda/"
scp -q "$STAGE/testdata/v41_q8c/"* "$ALIAS:$REMOTE/internal/compute/cuda/testdata/v41_q8c/"

cat > "$STAGE/remote.sh" <<EOF
#!/usr/bin/env bash
set -u
cd "\$HOME/$REMOTE/internal/compute/cuda/testdata/v41_q8c"
export PATH=/opt/cuda/bin:\$PATH
{
  echo "nvcc=\$(nvcc --version | tail -1)"
  gcc -O2 -ffp-contract=off -c hostiq.c -o hostiq.o || echo BUILD_FAIL_HOSTIQ
  nvcc -O2 -arch=sm_120 -Xcompiler -ffp-contract=off -c v41_q8c_witness.cu -o witness.o || echo BUILD_FAIL_WITNESS
  nvcc -o v41_q8c_witness witness.o hostiq.o -lm || echo BUILD_FAIL_LINK
  ./v41_q8c_witness
  echo "WITNESS_EXIT=\$?"
} > run.log 2>&1
echo WITNESS_DONE >> run.log
EOF
scp -q "$STAGE/remote.sh" "$ALIAS:$REMOTE/remote.sh"
ssh "$ALIAS" "chmod +x \$HOME/$REMOTE/remote.sh && (setsid nohup \$HOME/$REMOTE/remote.sh > \$HOME/$REMOTE/driver.log 2>&1 < /dev/null &)"
echo "started remote run dir=$REMOTE on $ALIAS; poll run.log for WITNESS_DONE"
