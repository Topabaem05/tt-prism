#!/usr/bin/env bash
set -eu
cd /work/patched/intern/cycles
g++ -std=c++20 -O2 -static -ffunction-sections -fdata-sections -Wl,--gc-sections -I. -I../atomic -I/work/headers/usr/include -I/work/headers/usr/include/Imath -D'CCL_NAMESPACE_BEGIN=namespace ccl {' -D'CCL_NAMESPACE_END=}' /work/check_registry.cpp device/device.cpp device/cpu/device.cpp util/system.cpp util/guarded_allocator.cpp util/string.cpp -o /work/registry
/work/registry
