#!/bin/bash
# check_gpu_fills.sh [<source folder, default src>]: fails when a fill of GPU memory (cuMemsetD8*, cuMemsetD16*, cuMemsetD32*) is
# queued anywhere but in fillMemory (gpu/gpucommon.h), which makes it again where the driver had no memory for its own kernel.
set -u
cd "$(dirname "$0")/../.." || exit 2
src=${1:-src}
calls=$(grep -rnE -- '(->|\.)[[:space:]]*cuMemsetD(8|16|32)[A-Za-z0-9_]*[[:space:]]*\(' "$src")
[ $? -le 1 ] || exit 2
other=$(printf '%s\n' "$calls" | grep -v '/gpu/gpucommon\.h:' | grep .)
in=$(printf '%s\n' "$calls" | grep -c '/gpu/gpucommon\.h:')
if [ -n "$other" ]; then echo "fills of GPU memory outside fillMemory (src/gpu/gpucommon.h):"; echo "$other"; exit 1; fi
if [ "$in" != 1 ]; then echo "$src/gpu/gpucommon.h: $in calls of cuMemsetD*, not the one in fillMemory"; exit 1; fi
echo "every fill of GPU memory goes through fillMemory"
