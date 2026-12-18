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

## Timing modes

Set the top-level `timing_mode` to `"wall"` (default) for regression baselines or `"diagnostic"` to investigate a slowdown. Both work with HOST, HIP and mixed sweeps. For example, this creates a short diagnostic run from the smoke config without editing it.

```sh
jq '.timing_mode = "diagnostic" | .repetitions = 3' config/smoke.json > /tmp/rpp-diagnostic.json
./build/rpp_bench --config=/tmp/rpp-diagnostic.json --benchmark_out=diagnostic.json
```

Both modes restore the region of interest (ROI) before starting the timer because some operators mutate it in place. Allocation, adapter setup and harness buffer selection also happen outside the timer. The timed interval includes the adapter's run method and all RPP work inside it, including internal ROI conversion. HIP waits for the case stream to complete after every call. This measures synchronous latency with inputs already available. Warmup compares mean call latencies over elapsed wall-clock windows. Calibration and throughput counters use the measured call time.

| JSON field | Backend | Meaning per call |
|---|---|---|
| `real_time` | Both modes, both backends | Total elapsed wall time from adapter invocation through return on HOST or stream synchronization on HIP. Units follow `time_unit`. |
| `api_time_ns` | Both modes, both backends | Wall time until the adapter returns, including any blocking inside RPP. Equals total wall time on HOST. |
| `sync_time_ns` | Both modes, HIP only | Elapsed time from API return through stream synchronization. Includes stop event submission in diagnostic mode. HOST omits this field. |
| `gpu_time_ns` | Diagnostic, HIP | Elapsed time between events on the RPP stream. Can include copies, multiple kernels and idle gaps while the host submits work. Use a profiler for individual kernel durations. |
| `process_cpu_time_ns` | Diagnostic, HOST | CPU time consumed by all process threads around the call, including workers and clock sampling overhead. Parallel execution can make this larger than wall time. |
| `cpu_time` | Both modes, both backends | Google Benchmark's own thread CPU measurement over the loop. It includes harness overhead and may include active waiting on HIP. |

Default HIP timing takes one extra host clock reading at API return and records no HIP events. GPU work can start before the API returns, so the sync tail alone cannot measure kernel duration.

Each repetition reports a mean per call. On HIP, API time plus the sync tail equals total wall time for that repetition. GPU stream time overlaps these intervals, so adding it would double count work. Independent medians across repetitions can differ from the sum of the component medians.

Diagnostic clock reads and HIP event recording can perturb short calls. Compare like modes and establish fresh baselines for schema 2. Schema 1 included harness ROI restoration in the measured loop. The new benchmark name suffix is `/manual_time`.

### Comparing timings

```sh
python3 scripts/compare.py baseline.json candidate.json -o comparison.html
```

In **All matched cases**, select a row to see paired median bars for that case. All bars use the same scale within the case. The ratio divides the baseline by the candidate, so values above one indicate a shorter candidate time. Missing counters appear as dashes. The report uses total wall time for speedups, CV and regression verdicts. It warns when timing settings or schemas differ.

## HIP buffer settings

The harness measures elapsed wall time on the CPU, including HIP dispatch and stream synchronization on every call. Set `hip_buffer_sets` to an integer above one to rotate input and output allocations each call. Choose enough sets to exceed the cache for the region actually touched and check available VRAM before running large cases. The default is a single set.

The image counters include output pixels per second and total input allocation bytes. Legacy `bytes_per_second` still uses the first padded source tensor.
