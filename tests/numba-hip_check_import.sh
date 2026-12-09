#!/bin/bash

# This test validates that numba-hip is importable and that its core
# Python-level API surface works. Unlike numba-hip_check.sh and
# numba-hip-cuda-posing_check.sh (which JIT-compile and launch a kernel),
# this test deliberately exercises ONLY import-level functionality:
#
#   * from numba import hip               (numba/core + numba/hip namespace merge)
#   * from numba.hip import hipdrv         (driver import; exercises the
#                                           clang-version shim applied by
#                                           hip-python_setup.sh)
#   * hip.pose_as_cuda(); from numba import cuda
#                                          (CUDA-posing delegation, per
#                                           https://pypi.org/project/numba-hip/)
#
# Device JIT may be unsupported on a given SDK (the modulefile then sets
# NUMBA_HIP_DEVICE_JIT_UNSUPPORTED=1 and the two JIT tests SKIP). These
# imports, however, succeed regardless of that -- so this test is NOT gated
# on the marker and MUST pass. It is the piece that keeps numba-hip under
# test even where device JIT is skipped, and it is what catches install-
# level regressions (broken namespace merge, missing deps, a stale/
# incompatible `coverage`, a bad clang shim, or a bad PYTHONPATH).

# NOTE: this test assumes numba-hip has been installed according
# to the instructions available in the model installation repo:
# https://github.com/amd/HPCTrainingDock/blob/main/extras/scripts/hip-python_setup.sh

if [[ -n "$CRAYPE_VERSION" || -f /etc/cray-release ]]; then
   if [ -z "$CXX" ]; then
      export CXX=`which CC`
   fi
   if [ -z "$CC" ]; then
      export CC=`which cc`
   fi
   if [ -z "$FC" ]; then
      export FC=`which ftn`
   fi
else
   module -t list 2>&1 | grep -q "^rocm"
   if [ $? -eq 1 ]; then
     echo "rocm module is not loaded"
     echo "loading default rocm module"
     module load rocm
   fi
fi

module load hip-python

python3 - 2>/dev/null <<'PY'
import sys

def ok(msg):
    print("  [PASS] " + msg)

try:
    from numba import hip
    ok("import: `from numba import hip` (numba core + hip namespace merged)")

    from numba.hip import hipdrv
    ok("import: `from numba.hip import hipdrv` (HIP driver module)")

    hip.pose_as_cuda()
    from numba import cuda
    ok("pose-as-cuda: `hip.pose_as_cuda()` then `from numba import cuda`")
except Exception:
    import traceback
    print("  [FAIL] numba-hip import check raised:")
    traceback.print_exc(file=sys.stdout)
    print("numba-hip import check: FAILED")
    sys.exit(1)

print("numba-hip import check: PASSED (all import-level checks succeeded)")
PY
test $? -eq 0 && echo 'Success' || echo 'Failure'
