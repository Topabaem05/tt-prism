# Frame-time budget evidence

Target: 16.6 ms (60 FPS). Compute uses the SDD-dense 0.5M-parameter/px
upper-bound MAC count at 8 TFLOP/s effective per-core FPU. NoC cycles come from the
entries in `artifacts/perf/ttnpe_results.json`; NoC link utilization is weighted by
each serialized component's estimated cycles. PCIe I/O time uses assumed effective
bandwidth (24 GB/s SimMicro/WormholeN150, 50 GB/s BlackholeP150).

| Profile | Core px | NoC ms | PCIe ms | Compute (0.5M, 8T) ms | DRAM burst % | DRAM @60fps % | Serial + SDD host | Serial + STK host | Pipeline max | Within 16.6 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| SimMicro | 4096 | 0.013 | 0.175 | 0.512 | 73.84 | 0.05 | 3.700 | 9.416 | 8.716 | True / ser=True |
| WormholeN150 | 15360 | 0.118 | 2.621 | 1.920 | 120.35 | 0.83 | 7.660 | 13.376 | 8.716 | True / ser=True |
| BlackholeP150 | 20480 | 0.070 | 2.831 | 2.560 | 431.54 | 1.77 | 8.462 | 14.178 | 8.716 | True / ser=True |

Host reference: SuperTuxKart 1.5 native profile on Apple M5 Pro,
1920x1200 OpenGL, 114.73 FPS = 8.716 ms/frame (unscaled host-input upper bound).
Host input pixel fractions vs 1920x1200: SimMicro 2.84%, WormholeN150 42.67%, BlackholeP150 96.00%. Unscaled 8.716 ms is conservative for the host input pass because all inputs are <= reference pixels;
pixel-scaled serial sensitivities are stored in frame_budget.json (`serial_with_stk_host_scaled_ms`).

`DRAM burst %` is normalized to tt-npe's own NOC-limited simulated span and may exceed 100%;
it means burst I/O must be paced or overlapped with compute. `DRAM @60fps %` normalizes the
same frame bytes across the full 16.6 ms budget and is the figure relevant to sustained FPS.
