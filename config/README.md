# Configs

Each JSON file here describes a benchmark sweep: global timing, a `defaults` matrix (backends × dtypes × layouts × batch sizes × image sizes), and a list of ops that inherit or override it. Pass one with `--config=config/<name>.json`.

| Config | Purpose |
|---|---|
| [smoke.json](smoke.json) | Quick HOST and HIP sanity check with five calls per case. |
| [example.json](example.json) | Moderate HIP sweep for day-to-day exploration. |
| [full.json](full.json) | Combined HOST and HIP sweep with three repetitions of 25 calls per case. |
| [full_host.json](full_host.json) | Timed HOST sweep with 2,744 cases and default batch sizes of 1 and 8. |
| [full_hip.json](full_hip.json) | Timed HIP sweep with 4,048 cases and default batch sizes of 1, 8 and 64. |

## Timed sweeps

Run either timed sweep from the repository root.

```sh
./build/rpp_bench --config=config/full_host.json --progress
./build/rpp_bench --config=config/full_hip.json --progress
```

Both timed sweeps run seven repetitions per case. The HIP sweep also runs the first selected case for 0.5 seconds before warmup. Each case gets at least 100 ms of untimed warmup. Two successive 50 ms windows must agree within 2% in mean latency. After six windows, measurement proceeds with `warmup_converged=0` if the case is still unstable.

After warmup, Google Benchmark calibrates the iteration count for the first repetition using a 50 ms wall-time target (`min_time_sec`). It reuses that count for the remaining repetitions, so their durations can vary. Compare the median `real_time` per call across runs. Use `--benchmark_min_time` to override the target.

## Optional HIP diagnostics

The harness measures elapsed wall time on the CPU, including HIP dispatch and stream synchronization on every call. Set `hip_buffer_sets` to an integer above one to rotate input and output allocations each call. Choose enough sets to exceed the cache for the region actually touched and check available VRAM before running large cases. The default is a single set.

The image counters include output pixels per second and total input allocation bytes. Legacy `bytes_per_second` still uses the first padded source tensor.
