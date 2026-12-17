# Configs

Each JSON file here describes a benchmark sweep: global timing, a `defaults` matrix (backends × dtypes × layouts × batch sizes × image sizes), and a list of ops that inherit or override it. Pass one with `--config=config/<name>.json`.

| Config | Purpose |
|---|---|
| [smoke.json](smoke.json) | Fast sanity check that every op runs; not for measuring performance. |
| [example.json](example.json) | Moderate HIP sweep for day-to-day exploration. |
| [sweep_host.json](sweep_host.json) | Full HOST sweep. |
| [sweep_hip.json](sweep_hip.json) | Full HIP sweep. |
| [full.json](full.json) | Periodic performance reference: both sweeps combined into one run. |
| [full_hip_duration.json](full_hip_duration.json) | Recommended HIP comparison across machines. Uses seven independent repetitions of at least 200 ms each. |

Run `./build/rpp_bench --config=config/full_hip_duration.json --progress` on each machine with matching RPP and HIP runtime versions. The duration sweep uses the HIP cases from `full.json` except for `lens_correction`, covering 4,048 cases across 84 operators. Compare median wall times for matched cases.

## Independent duration measurements

The duration sweep runs the first selected HIP case for `hip_preheat_sec` (2 seconds) before warmup. Each case gets at least `warmup_sec` (100 ms) of untimed calls after any fixed warmup iterations. Two successive 50 ms windows must agree within 2% in mean latency. After six windows, measurement proceeds with `warmup_converged=0` if the case is still unstable. The full sweep takes at least 101 minutes plus setup and extra warmup.

With `independent_repetitions` enabled, each repetition runs until `min_time_sec` elapses. The Google Benchmark name suffix `iterations:2` denotes the two internal batch accounting steps. Use the numeric `iterations` field in each raw result for the actual number of API calls and `sample_sec` for elapsed time. The build adapts Google Benchmark 1.9.1 statistics to weight each repetition equally even when call counts differ. A CLI `--benchmark_min_time` override restores Google Benchmark calibration. Existing configs default to disabled duration warmup, preheat and independent timing.

## Checking repeatability on Linux

Choose a CPU local to the GPU and pass its PCI address. For example, from the repository root run

```sh
python3 scripts/validate_hip.py results/check-01 --cpu 6 --pci 0000:43:00.0 \
  --filter='^op:(copy|brightness)/backend:HIP/dtype:U8/layout:PKD3/batch:8/size:1280x720/'
```

Use a new output directory. Five fresh processes run by default. Each trial retries cases above 5% latency CV once in a fresh process. Adjust with `--runs` and `--retries`. The script checks per-call CPU and real-time aggregates and minimum durations against the raw JSON. Each attempt retains its log, JSON and approximately 100 ms sysfs samples in native units (Hz, millidegrees Celsius, microwatts and percent). Missing sensors leave blank fields. The script leaves clocks unchanged.

`summary.csv` includes every attempt, median absolute deviation, first/last ratio and warmup status. CV bands are excellent up to 1%, good up to 2%, marginal up to 5%, then unstable or unreliable once retries are exhausted. `across_runs.csv` uses first attempts only. Eligibility requires at least two trials, between-trial CV of medians at most 2%, all within-trial CVs at most 5% and converged warmups. The measurement includes host dispatch and stream synchronization on reused buffers. The byte counter credits the first source allocation, so it cannot measure physical memory traffic.

## Optional HIP diagnostics

Set `hip_event_timing` to true to collect `hip_event_ns`, the mean device event interval around each adapter invocation on the handle stream. Dispatch gaps and transfers may contribute. Event recording and retrieval add overhead to wall time, so keep diagnostic runs separate. Set `hip_buffer_sets` to an integer above one to rotate input and output allocations each call. Choose enough sets to exceed the cache for the region actually touched and check available VRAM before running large cases. The default is a single set with event timing disabled.

The image counters include output pixels per second and total input allocation bytes. For copy, brightness, channel_permute, crop and crop_mirror_normalize, `effective_bytes_per_sec` counts logical input plus output payload, excluding padding. Crop operations use the destination extent for both. Legacy `bytes_per_second` still uses the first padded source tensor.
