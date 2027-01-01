set -eu
cd /work/patched/intern/cycles
for f in device/cpu/device.cpp device/device.cpp integrator/path_trace_work.cpp integrator/path_trace_work_cpu.cpp integrator/shader_eval.cpp integrator/path_trace.cpp;do
 echo "$f"
 g++ -fmax-errors=3 -std=c++20 -O0 -I. -I../atomic -I/work/headers/usr/include -I/work/headers/usr/include/Imath -D'CCL_NAMESPACE_BEGIN=namespace ccl {' -D'CCL_NAMESPACE_END=}' -c "$f" -o /work/$(echo "$f"|tr / _).o
done
