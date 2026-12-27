# Frame-time budget evidence

Target: 16.6 ms (60 FPS). Compute uses the SDD-dense 0.5M-parameter/px
upper-bound MAC count at 8 TFLOP/s effective per-core FPU; I/O bandwidth
and NoC cycles come from the entries in `artifacts/perf/ttnpe_results.json`.

| Profile | Core px | NoC ms | PCIe ms | Compute (0.5M, 8T) ms | DRAM burst % | DRAM @60fps % | Serial + SDD host | Serial + STK host | Pipeline max | Within 16.6 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SimMicro | 4096 | 0.013 | 0.175 | 0.512 | 73.84 | 0.05 | 3.700 | 9.416 | 8.716 | True / ser=True |
| WormholeN150 | 15360 | 0.121 | 2.621 | 1.920 | 120.35 | 0.83 | 7.663 | 13.379 | 8.716 | True / ser=True |
| BlackholeP150 | 20480 | 0.074 | 2.831 | 2.560 | 431.54 | 1.77 | 8.465 | 14.181 | 8.716 | True / ser=True |

Host reference: SuperTuxKart 1.5 native profile on Apple M5 Pro,
1920x1200 OpenGL, 114.73 FPS = 8.716 ms/frame (conservative host upper bound).

`DRAM burst %` is normalized to tt-npe's own NOC-limited simulated span and may exceed 100%;
it means burst I/O must be paced or overlapped with compute. `DRAM @60fps %` normalizes the
same frame bytes across the full 16.6 ms budget and is the figure relevant to sustained FPS.
