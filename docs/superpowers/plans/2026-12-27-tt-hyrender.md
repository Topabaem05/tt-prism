# tt-hyrender implementation plan

Date: 2026-12-27. Authority: `docs/architecture_contract.md` and the two pasted
design documents. Execution method: parallel subagent implementation with
disjoint write scopes, followed by integration, per-gate review, and a final
whole-branch review. Concurrency cap: 10 subagents. Build caches are cleaned
after each build/test cycle and before the final verification run.

## Global constraints

- C++20, no third-party C++ dependencies, portable macOS/Linux host build.
- No `#ifdef SIM` in host or device code. The default build includes the
  portable Reference backend; TT-Metal integration is optional by build and
  runtime backend selection.
- L1 maximum CB total <= 1,260 KiB; row strides and NoC stick offsets are
  64-byte aligned; BFP8_b tile bytes exactly 1,088.
- Gate G0/G1/G2 must run without a Tenstorrent card, TT-Metal SDK, PyTorch, or
  network after the local `.venv` is prepared. NumPy is the only Python gate
  dependency.
- Keep subagent write sets disjoint. Do not touch another task's files.

## Tasks (parallel wave 1)

1. **Contracts and configs** — `include/hyrender/gbuffer_contract.hpp`,
   `include/hyrender/l1_memory_map.hpp`, `include/hyrender/igbuffer_producer.hpp`,
   `configs/profiles.yaml`, `configs/sim_env.sh`.
2. **Weight packer** — `include/hyrender/weight_packer.hpp`,
   `src/host/weight_packer.cpp`.
3. **Producers and Vulkan interop** — `src/host/igbuffer_producer.cpp`,
   `src/host/vulkan_interop.cpp`, `include/hyrender/vulkan_interop.hpp`.
4. **NoC Halo model** — `include/hyrender/noc_halo_model.hpp`,
   `src/host/noc_halo_model.cpp`.
5. **Reference engine** — `include/hyrender/hyrender_engine.hpp`,
   `src/host/hyrender_engine.cpp`.
6. **Dataflow kernels** — `kernels/dataflow/brisc_ingress_egress.cpp`,
   `kernels/dataflow/nrisc_noc_halo_sync.cpp`.
7. **Compute kernel** — `kernels/compute/trisc_neural_shade_sr.cpp`.
8. **RepVGG reparameterization** — `golden_py/model_reparam.py`,
   `golden_py/__init__.py`.
9. **Golden reference** — `golden_py/golden_ref.py`.
10. **Gate G0 test** — `tests/sim_gates/test_g0_static_l1_layout.cpp`.

## Tasks (wave 2, after integration of wave 1)

11. **CLI tools** — `tools/hyrender_cli.cpp`, `tools/weight_pack_cli.cpp`.
12. **Gate G1 test** — `tests/sim_gates/test_g1_halo_deadlock.cpp`.
13. **Gate G2 test** — `tests/sim_gates/test_g2_ttsim_numerical.py`.
14. **Build and cache scripts** — `CMakeLists.txt`, `scripts/clean_build_cache.sh`,
    `scripts/run_gates.sh`, `README.md`.
15. **Review** — per-gate spec/code review and final whole-branch review;
    fix any findings before reporting.

## Verification

Configure with Ninja, build all targets, run G0/G1/G2 through CTest, run CLI
round-trips, validate JSON/YAML/shell syntax, inspect git diff, clean build
artifacts, and report exact pass metrics plus the TT-Metal hardware limitation.
