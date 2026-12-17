"""Repeat HIP benchmarks in fresh processes, retaining raw trials and GPU telemetry."""

import argparse
import csv
import json
import math
import re
import statistics as stats
import subprocess
import time
from collections import defaultdict
from pathlib import Path


def read(path):
    try:
        return int(path.read_text())
    except (ValueError, OSError):
        return None


def run(args, prefix, pattern):
    device = Path("/sys/bus/pci/devices") / args.pci
    hw = next((device / "hwmon").glob("hwmon*"), device)
    sensors = [hw / name for name in ("freq1_input", "freq2_input", "temp1_input",
                                      "power1_average", "power1_input")]
    sensors.append(device / "gpu_busy_percent")
    output = prefix.with_suffix(".json")
    cmd = [args.binary, "--cpu=" + args.cpu, "--config=" + args.config,
           "--benchmark_filter=" + pattern, "--benchmark_out=" + str(output)]
    with prefix.with_suffix(".log").open("w") as log, prefix.with_suffix(".csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["unix_sec", *[p.name for p in sensors]])
        with subprocess.Popen(cmd, stdout=log, stderr=log) as proc:
            while proc.poll() is None:
                writer.writerow([time.time(), *[read(p) for p in sensors]])
                time.sleep(0.1)
            if proc.returncode:
                raise RuntimeError(f"Benchmark failed, see {log.name}")
    data = json.loads(output.read_text())
    if data["context"]["gpu_pci_bus_id"].lower() != args.pci.lower():
        raise ValueError("Telemetry PCI address differs from benchmark GPU")
    return data


def summarize(data):
    samples = defaultdict(list)
    aggregates = defaultdict(dict)
    config = data["rpp_bench_config"]
    for row in data["benchmarks"]:
        name = row["run_name"]
        if row.get("error_occurred"):
            raise ValueError(f"{name}: {row['error_message']}")
        if row["run_type"] == "iteration":
            samples[name].append(row)
        else:
            aggregates[name][row["aggregate_name"]] = row
    if not samples:
        raise ValueError("No samples")
    for name, rows in samples.items():
        if len(rows) != config["repetitions"] or len(rows) < 2:
            raise ValueError(f"Incomplete repetition set: {name}")
        for metric in ("real_time", "cpu_time"):
            values = [r[metric] for r in rows]
            mean = stats.mean(values)
            median = stats.median(values)
            sd = stats.stdev(values)
            cv = sd / mean
            for key, value in dict(mean=mean, median=median, stddev=sd, cv=cv).items():
                if not math.isclose(aggregates[name][key][metric], value, rel_tol=1e-5, abs_tol=1e-8):
                    raise ValueError(f"Incorrect {metric} {key}: {name}")
        times = [r["real_time"] for r in rows]
        median = stats.median(times)
        cv = stats.stdev(times) / stats.mean(times)
        duration = min(r["real_time"] * r["iterations"] * 1e-9 for r in rows)
        if any(r["time_unit"] != "ns" for r in rows) or duration < config["min_time_sec"]:
            raise ValueError(f"Invalid duration: {name}")
        status = "excellent" if cv <= .01 else "good" if cv <= .02 else "marginal" if cv <= .05 else "unstable"
        yield dict(case=name, median_ns=median, cv_pct=cv * 100, status=status,
                   mad_ns=stats.median(abs(t - median) for t in times),
                   first_last=times[0] / times[-1], shortest_sec=duration,
                   converged=all(r.get("warmup_converged", True) for r in rows))


def compare_trials(directory):
    """Use only the first attempt of each process trial to assess reproducibility."""
    groups = defaultdict(list)
    with (directory / "summary.csv").open() as f:
        for row in csv.DictReader(f):
            if row["attempt"] == "0":
                groups[row["case"]].append(row)
    with (directory / "across_runs.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(["case", "trials", "median_ns", "between_cv_pct",
                         "worst_within_cv_pct", "failed_warmups", "eligible"])
        for name, rows in groups.items():
            times = [float(row["median_ns"]) for row in rows]
            between = 100 * stats.stdev(times) / stats.mean(times) if len(times) > 1 else None
            worst = max(float(row["cv_pct"]) for row in rows)
            failed = sum(row["converged"] != "True" for row in rows)
            eligible = between is not None and between <= 2 and worst <= 5 and not failed
            writer.writerow([name, len(times), stats.median(times), between, worst, failed, eligible])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--config", default="config/full_hip_duration.json")
    parser.add_argument("--binary", default="build/rpp_bench")
    parser.add_argument("--filter", required=True)
    parser.add_argument("--cpu", default="auto", help="Harness affinity: auto, single, off, or a Linux CPU list")
    parser.add_argument("--pci", required=True)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--retries", type=int, default=1)
    args = parser.parse_args()
    if args.runs < 1 or args.retries < 0:
        parser.error("Require runs >= 1 and retries >= 0")
    args.output.mkdir(parents=True)
    with (args.output / "summary.csv").open("w") as f:
        writer = None
        for trial in range(args.runs):
            pattern = args.filter
            for attempt in range(args.retries + 1):
                prefix = args.output / f"run-{trial + 1}-{attempt}"
                rows = list(summarize(run(args, prefix, pattern)))
                retry = []
                for row in rows:
                    if row["status"] == "unstable":
                        if attempt == args.retries:
                            row["status"] = "unreliable"
                        else:
                            retry.append(re.escape(row["case"]))
                    record = dict(trial=trial + 1, attempt=attempt, **row)
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=record.keys())
                        writer.writeheader()
                    writer.writerow(record)
                f.flush()
                print(prefix, len(rows), "cases,", len(retry), "to retry", flush=True)
                if not retry:
                    break
                pattern = "^(" + "|".join(retry) + ")$"
    compare_trials(args.output)


if __name__ == "__main__":
    main()
