#!/usr/bin/env python3
"""Compare two rpp_bench result files and render a self-contained dark-mode HTML report.

One file is the *baseline*, the other the *candidate*. Cases are matched on the
decoded benchmark name (op/backend/dtype/layout/batch/size/dst/params - the same
NAME_KEYS contract as json2csv.py), so harness suffixes such as
"/iterations:25/repeats:3/real_time" don't affect matching and two runs with
different iteration counts still line up.

Each case is reduced to one time: the "median" aggregate when the run used
repetitions, else the median of the per-repetition real_time values. The
comparison metric is speedup = baseline_time / candidate_time (> 1 means the
candidate is faster). Groups (overall, per backend/dtype/layout/batch/size/op)
are summarised with the geometric mean of their cases' speedups, the right
average for ratios. The selected case also shows per-metric medians when either
run includes backend diagnostics.

Usage:
    uv run scripts/compare.py baseline.json candidate.json -o compare.html
    uv run scripts/compare.py base.json new.json --threshold 3 --base-label develop --new-label my-branch

Stdlib only.
"""
import argparse
import html
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Kept in sync with json2csv.py / encode_name() in common/harness/bench_name.cpp.
NAME_KEYS = ["op", "backend", "dtype", "layout", "batch", "size", "dst", "params"]

# Context keys shown side by side in the run-metadata panel, in display order.
META_KEYS = [
    "date", "host_name", "gpu_name", "gpu_arch", "gpu_perf_level", "cpu_model",
    "rpp_bench_schema", "timing_method", "timing_mode", "roi_setup_timed",
    "cpu_affinity_policy", "cpu_affinity",
    "rpp_version", "rpp_backend", "rpp_library", "rocm_version", "hip_runtime_version",
    "rpp_bench_commit", "config_path", "config_hash", "library_build_type", "command_line",
]

# Differences in these keys make the comparison apples-to-oranges; flag them loudly.
WARN_KEYS = {
    "gpu_name": "different GPUs",
    "gpu_arch": "different GPU architectures",
    "cpu_model": "different CPUs",
    "cpu_affinity": "different CPU affinity",
    "library_build_type": "different benchmark library build types",
    "gpu_perf_level": "different GPU clock policies",
}

# Diagnostic counters are always ns, independent of the reporter time unit.
TIMINGS = {"api_time_ns": "API", "sync_time_ns": "Sync tail",
           "gpu_time_ns": "GPU stream", "process_cpu_time_ns": "Process CPU"}

TIME_SCALE = {"ns": 1.0, "us": 1e3, "ms": 1e6, "s": 1e9}


# --------------------------------------------------------------------------- loading

def _salvage(text, path):
    """Recover context + complete benchmark records from a truncated/corrupt result file.

    An interrupted run can leave the "benchmarks" array unterminated. Decode the
    context object and then each array element in turn, stopping at the first
    element that doesn't parse.
    """
    dec = json.JSONDecoder()
    out = {"context": {}, "benchmarks": []}
    i = text.find('"context"')
    if i >= 0:
        j = text.find("{", i)
        try:
            out["context"], _ = dec.raw_decode(text, j)
        except json.JSONDecodeError:
            pass
    i = text.find('"benchmarks"')
    if i < 0:
        sys.exit(f"error: {path}: not a Google Benchmark result file")
    pos = text.find("[", i) + 1
    while True:
        while pos < len(text) and text[pos] in " \t\r\n,":
            pos += 1
        if pos >= len(text) or text[pos] != "{":
            break
        try:
            obj, pos = dec.raw_decode(text, pos)
        except json.JSONDecodeError:
            break
        out["benchmarks"].append(obj)
    print(f"warning: {path} is not valid JSON (run still in progress or interrupted?); "
          f"salvaged {len(out['benchmarks'])} benchmark records", file=sys.stderr)
    return out


def parse_name(name):
    """"op:brightness/backend:HOST/.../iterations:25/real_time" -> {"op": "brightness", ...}."""
    fields = {k: "" for k in NAME_KEYS}
    for token in name.split("/"):
        key, sep, val = token.partition(":")
        if sep and key in fields:
            fields[key] = val
    return fields


def case_key(fields):
    return "/".join(f"{k}:{fields[k]}" for k in NAME_KEYS if fields[k])


def load_results(path):
    """Return (context, {case_key: case}) where case holds fields, time_ns, cv, reps."""
    text = Path(path).read_text()
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = _salvage(text, path)

    raw = defaultdict(lambda: {"times": [], "median": None, "cv": None,
                               "samples": defaultdict(list), "diagnostics": {}})
    for b in data.get("benchmarks", []):
        if b.get("error_occurred"):
            continue
        run_name = b.get("run_name") or b.get("name", "")
        scale = TIME_SCALE.get(b.get("time_unit", "ns"), 1.0)
        entry = raw[run_name]
        if b.get("run_type") == "aggregate":
            agg = b.get("aggregate_name")
            if agg == "median":
                entry["median"] = b["real_time"] * scale
                entry["diagnostics"] = {k: b[k] for k in TIMINGS if k in b}
            elif agg == "cv":
                entry["cv"] = b["real_time"]  # a fraction, despite "percentage" unit
        elif "real_time" in b:
            entry["times"].append(b["real_time"] * scale)
            for k in TIMINGS:
                if k in b:
                    entry["samples"][k].append(b[k])

    cases = {}
    for run_name, e in raw.items():
        t = e["median"] if e["median"] is not None else (
            statistics.median(e["times"]) if e["times"] else None)
        if not t or t <= 0:
            continue
        cv = e["cv"]
        if cv is None and len(e["times"]) > 1:
            cv = statistics.stdev(e["times"]) / statistics.mean(e["times"])
        for k, samples in e["samples"].items():
            e["diagnostics"].setdefault(k, statistics.median(samples))
        fields = parse_name(run_name)
        cases[case_key(fields)] = {"fields": fields, "time": t, "cv": cv,
                                   "diagnostics": e["diagnostics"],
                                   "reps": max(1, len(e["times"]))}
    return data.get("context", {}), cases


# --------------------------------------------------------------------------- stats

def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def summarize(rows, thr):
    s = [r["speedup"] for r in rows]
    return {
        "n": len(s),
        "geo": geomean(s),
        "min": min(s),
        "max": max(s),
        "better": sum(1 for x in s if x > 1 + thr),
        "worse": sum(1 for x in s if x < 1 / (1 + thr)),
    }


# --------------------------------------------------------------------------- formatting

def esc(x):
    return html.escape(str(x), quote=True)


def fmt_time(ns):
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if ns >= scale:
            return f"{ns / scale:.3g} {unit}"
    return f"{ns:.3g} ns"


def fmt_x(s):
    return f"{s:.3f}×"


def verdict(s, thr):
    """(css class, glyph, word) for a speedup; text stays in ink colors, the glyph carries hue."""
    if s > 1 + thr:
        return "up", "▲", "faster"
    if s < 1 / (1 + thr):
        return "down", "▼", "slower"
    return "flat", "●", "unchanged"


def pct_text(s):
    """Speedup as a signed '% faster/slower' phrase (time-based, so it's symmetric to read)."""
    if s >= 1:
        return f"{(s - 1) * 100:.1f}% faster"
    return f"{(1 / s - 1) * 100:.1f}% slower"


def histogram(rows, thr, nbins_half=20, span=1.0):
    """SVG histogram of log2(speedup); outer bins collect everything past ±span (±2×)."""
    width = span / nbins_half
    counts = [dict(flat=0, down=0, up=0) for _ in range(2 * nbins_half)]
    for r in rows:
        v = max(-span, min(span - 1e-12, math.log2(r["speedup"])))
        index = min(int((v + span) / width), len(counts) - 1)
        counts[index][verdict(r["speedup"], thr)[0]] += 1
    W, H, padb, padt = 800, 170, 22, 8
    cmax = max(sum(bucket.values()) for bucket in counts) or 1
    bw = W / len(counts)
    bars = []
    for i, bucket in enumerate(counts):
        c = sum(bucket.values())
        lo, hi = -span + i * width, -span + (i + 1) * width
        lo_t = "≤" if i == 0 else ""
        hi_t = "≥" if i == len(counts) - 1 else ""
        rng = (f"{lo_t}{2 ** hi:.3f}×" if i == 0 else f"{hi_t}{2 ** lo:.3f}×" if hi_t
               else f"{2 ** lo:.3f}× – {2 ** hi:.3f}×")
        tip = f"{rng}\n{c} case{'s' if c != 1 else ''}"
        y = H - padb
        bars.append(f'<g class="hb" data-tip="{esc(tip)}"><rect class="hit" x="{i * bw:.1f}" y="{padt}" '
                    f'width="{bw:.1f}" height="{H - padb - padt}"/>')
        # A bin can straddle the threshold. Color each portion by its actual verdict.
        for key, cls in (("flat", "neu"), ("up", "pos"), ("down", "neg")):
            if bucket[key]:
                h = (H - padb - padt) * bucket[key] / cmax
                y -= h
                bars.append(f'<rect class="{cls}" x="{i * bw + 1:.1f}" y="{y:.1f}" '
                            f'width="{bw - 2:.1f}" height="{h:.1f}"/>')
        bars.append("</g>")
    ticks = []
    for t in (0.5, 0.71, 1.0, 1.41, 2.0):
        x = (math.log2(t) + span) / (2 * span) * W
        anchor = "start" if x < 1 else "end" if x > W - 1 else "middle"
        label = ("≤" if t == 0.5 else "≥" if t == 2.0 else "") + f"{t:g}×"
        ticks.append(f'<text x="{x:.1f}" y="{H - 6}" text-anchor="{anchor}">{label}</text>')
    x1 = W / 2
    return (f'<svg class="hist" viewBox="0 0 {W} {H}" preserveAspectRatio="none" role="img" '
            f'aria-label="Distribution of per-case speedups">'
            f'<line class="base" x1="0" x2="{W}" y1="{H - padb}" y2="{H - padb}"/>'
            f'<line class="center" x1="{x1}" x2="{x1}" y1="{padt}" y2="{H - padb}"/>'
            f'{"".join(bars)}{"".join(ticks)}</svg>')


def movers(rows, thr, n, worst):
    ordered = sorted(rows, key=lambda r: r["speedup"], reverse=not worst)
    picked = [r for r in ordered[:n] if (r["speedup"] < 1 / (1 + thr) if worst else r["speedup"] > 1 + thr)]
    if not picked:
        return f'<p class="dim">No case {"slower" if worst else "faster"} than the ±{thr * 100:g}% threshold.</p>'
    body = []
    for r in picked:
        f = r["fields"]
        cfg = " · ".join(x for x in (f["dtype"], f["layout"], f"b{f['batch']}", f["size"],
                                      f"→{f['dst']}" if f["dst"] else "") if x)
        cls, glyph, _ = verdict(r["speedup"], thr)
        body.append(
            f"<tr><td class='opname'>{esc(f['op'])} <span class='tag'>{esc(f['backend'])}</span></td>"
            f"<td class='dim small'>{esc(cfg)}{('<br>' + esc(f['params'])) if f['params'] else ''}</td>"
            f"<td class='num dim'>{fmt_time(r['base'])}</td><td class='num dim'>{fmt_time(r['new'])}</td>"
            f"<td class='num'><span class='g {cls}'>{glyph}</span> {fmt_x(r['speedup'])}</td></tr>")
    return (f'<table class="grp"><thead><tr><th>op</th><th>case</th><th class="num">baseline</th>'
            f'<th class="num">candidate</th><th class="num">speedup</th></tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table>')


def meta_panel(ctx_b, ctx_n):
    rows, extra = [], []
    for k in META_KEYS + sorted(k for k in set(ctx_b) | set(ctx_n) if k not in META_KEYS):
        vb, vn = ctx_b.get(k, "—"), ctx_n.get(k, "—")
        if isinstance(vb, (list, dict)) or isinstance(vn, (list, dict)):
            continue
        diff = vb != vn
        tr = (f"<tr class='{'diff' if diff else ''}'><td class='dim'>{esc(k)}</td>"
              f"<td>{esc(vb)}</td><td>{esc(vn)}</td></tr>")
        if k in META_KEYS:
            rows.append(tr)
        elif diff and k != "load_avg":
            extra.append(tr)
    more = (f"<details><summary>{len(extra)} other differing context keys</summary>"
            f"<table class='meta'><tbody>{''.join(extra)}</tbody></table></details>") if extra else ""
    return (f"<table class='meta'><thead><tr><th></th><th>baseline</th><th>candidate</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>{more}")


def unmatched_list(keys, title):
    if not keys:
        return ""
    by_op = defaultdict(int)
    for k in keys:
        by_op[parse_name(k)["op"]] += 1
    ops = ", ".join(f"{esc(o)} ({c})" for o, c in sorted(by_op.items()))
    items = "".join(f"<li>{esc(k)}</li>" for k in sorted(keys)[:500])
    more = f"<li class='dim'>… {len(keys) - 500} more</li>" if len(keys) > 500 else ""
    return (f"<details><summary>{len(keys)} cases {title}</summary><p class='dim small'>by op: {ops}</p>"
            f"<ul class='keys'>{items}{more}</ul></details>")


# --------------------------------------------------------------------------- page

# Inline the viewer so reports can be shared and opened offline.
VIEWER = Path(__file__).with_name("compare")


def build_html(args, ctx_b, ctx_n, base, new):
    thr = args.threshold / 100.0
    common = sorted(set(base) & set(new))
    rows = []
    for k in common:
        b, n = base[k], new[k]
        rows.append({"key": k, "fields": b["fields"], "base": b["time"], "new": n["time"],
                     "speedup": b["time"] / n["time"], "cv_b": b["cv"], "cv_n": n["cv"]})
    if not rows:
        sys.exit("error: the two files have no benchmark cases in common")
    only_b = sorted(set(base) - set(new))
    only_n = sorted(set(new) - set(base))

    overall = summarize(rows, thr)
    cls, glyph, word = verdict(overall["geo"], thr)
    label_b = args.base_label or Path(args.baseline).stem
    label_n = args.new_label or Path(args.candidate).stem

    warnings = []
    if any(ctx_b.get(k) != ctx_n.get(k) for k in
           ("rpp_bench_schema", "timing_method", "timing_mode", "roi_setup_timed")):
        warnings.append("Timing settings or schema differ. ROI preparation and instrumentation "
                        "can change total latency. Rebaseline before interpreting speedups.")
    for k, why in WARN_KEYS.items():
        if k in ctx_b and k in ctx_n and ctx_b[k] != ctx_n[k]:
            warnings.append(f"{why} ({esc(ctx_b[k])} vs {esc(ctx_n[k])})")
    if ctx_b.get("gpu_perf_level") == "auto" or ctx_n.get("gpu_perf_level") == "auto":
        warnings.append("GPU clock policy is <i>auto</i> on at least one run — clocks float, so expect extra noise")
    noisy = sum(1 for r in rows if max(r["cv_b"] or 0, r["cv_n"] or 0) > thr)
    if noisy:
        warnings.append(f"{noisy} of {len(rows)} cases have a repetition CV above the {args.threshold:g}% "
                        f"threshold. Their verdicts may be noise.")
    warn_html = ""
    if warnings:
        items = "".join(f"<li>{w}</li>" for w in warnings)
        warn_html = f'<aside class="callout"><b>Comparison notes</b><ul>{items}</ul></aside>'

    per_backend = ""
    backends = sorted({r["fields"]["backend"] for r in rows})
    if len(backends) > 1:
        for be in backends:
            st = summarize([r for r in rows if r["fields"]["backend"] == be], thr)
            c, g, _ = verdict(st["geo"], thr)
            per_backend += (f'<div class="tile"><div class="k">{esc(be)} geomean</div>'
                            f'<div class="v"><span class="g {c}">{g}</span> {fmt_x(st["geo"])}</div>'
                            f'<div class="s">{pct_text(st["geo"])} · {st["n"]} cases</div></div>')

    tiles = f"""
<div class="tiles">
  <div class="tile hero"><div class="k">Overall geomean speedup (baseline time ÷ candidate time)</div>
    <div class="v"><span class="g {cls}" style="font-size:22px">{glyph}</span> {fmt_x(overall['geo'])}</div>
    <div class="s">{pct_text(overall['geo'])} across {overall['n']} matched cases — {word} overall at ±{args.threshold:g}%</div></div>
  {per_backend}
  <div class="tile"><div class="k"><span class="up">▲</span> Faster</div><div class="v">{overall['better']}</div>
    <div class="s">{overall['better'] / overall['n'] * 100:.1f}% of cases · best {fmt_x(overall['max'])}</div></div>
  <div class="tile"><div class="k"><span class="down">▼</span> Slower</div><div class="v">{overall['worse']}</div>
    <div class="s">{overall['worse'] / overall['n'] * 100:.1f}% of cases · worst {fmt_x(overall['min'])}</div></div>
  <div class="tile"><div class="k"><span class="flat">●</span> Within ±{args.threshold:g}%</div>
    <div class="v">{overall['n'] - overall['better'] - overall['worse']}</div><div class="s">treated as unchanged</div></div>
  <div class="tile"><div class="k">Unmatched</div><div class="v">{len(only_b) + len(only_n)}</div>
    <div class="s">{len(only_b)} baseline-only · {len(only_n)} candidate-only</div></div>
</div>"""

    cases_json = json.dumps([
        [r["fields"][k] for k in NAME_KEYS] + [
            r["base"], r["new"], r["speedup"], r["cv_b"], r["cv_n"], r["key"],
            base[r["key"]]["diagnostics"], new[r["key"]]["diagnostics"]]
        for r in rows], separators=(",", ":")).replace("<", r"\u003c")

    unmatched = unmatched_list(only_b, "only in the baseline") + unmatched_list(only_n, "only in the candidate")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>rpp-bench: {esc(label_n)} vs {esc(label_b)}</title><style>{(VIEWER / 'report.css').read_text(encoding='utf-8')}</style></head>
<body><main>
<header><h1>rpp-bench <span class="dim">/</span> Run comparison</h1>
<nav><a href="#explore">Explore</a><a href="#movers">Biggest movers</a><a href="#metadata">Run metadata</a></nav></header>
<p class="sub">Baseline <b>{esc(label_b)}</b> &nbsp; → &nbsp; Candidate <b>{esc(label_n)}</b></p>
{tiles}

{warn_html}
<details class="card"><summary>Speedup distribution · {len(rows):,} matched cases</summary>
{histogram(rows, thr)}
<div class="legend"><span class="down">▼ Slower</span><span>● Within threshold</span>
<span class="up">▲ Faster</span><span>Log scale · outer bins include the tails</span></div></details>

<h2 id="explore">Explore matched cases</h2>
<noscript>Enable JavaScript for group and case tables.</noscript>
<section class="card">
<div class="controls">
<div class="switch"><button id="groups">Groups</button><button id="individual">Cases</button></div>
<input id="q" type="search" aria-label="Case name regex" placeholder="Search case names (regex)">
<select id="st" aria-label="Verdict"><option value="">All verdicts</option><option value="down">▼ Slower</option>
<option value="up">▲ Faster</option><option value="flat">● Within threshold</option></select>
<label><input id="noise" type="checkbox"> CV above {args.threshold:g}%</label>
<button id="reset">Reset</button>
</div>
<div class="controls" id="filters"></div>
<div id="cnt" role="status"></div>
<div id="matrix">
<div class="controls"><label>Group by <select id="group"></select></label>
<label>Split by <select id="split"></select></label>
<span class="dim small">Select a group or cell to inspect its cases. Ratios are geometric means.</span></div>
<div class="scroll"><table id="summary"></table></div>
</div>
<div id="individuals" hidden>
<div class="controls"><button id="back">← Back to groups</button>
<span id="range"></span><button id="prev">Previous</button><select id="page" aria-label="Page"></select><button id="next">Next</button></div>
<h3>Median time per call · select a case below</h3>
<div id="case-name"></div>
<p class="dim small">Bars share one scale per case. GPU stream and process CPU can overlap wall time.
Missing measurements appear as —. Verdicts use total wall time.</p>
<table id="timings"><thead><tr><th>Metric</th><th colspan="2">Baseline</th>
<th colspan="2">Candidate</th><th class="num">Ratio B/C</th></tr></thead><tbody></tbody></table>
<div class="scroll"><table id="cases"></table></div>
</div>
</section>
{unmatched}

<h2 id="movers">Biggest movers <span class="dim small">All matched cases</span></h2>
<div class="two">
<div class="card"><h3 class="down">▼ Top regressions</h3>{movers(rows, thr, args.top, True)}</div>
<div class="card"><h3 class="up">▲ Top improvements</h3>{movers(rows, thr, args.top, False)}</div>
</div>

<h2 id="metadata">Run metadata <span class="dim small">(differences highlighted)</span></h2>
<div class="card">{meta_panel(ctx_b, ctx_n)}</div>
<p class="dim small">Generated {datetime.now():%Y-%m-%d %H:%M} · Faster above {1+thr:.4g}× · Slower below {1/(1+thr):.4g}×</p>
</main>
<div id="tip"></div>
<script>const THR={thr};const TIMINGS={json.dumps(TIMINGS)};const CASES={cases_json};const KEYS={json.dumps(NAME_KEYS)};{(VIEWER / 'report.js').read_text(encoding='utf-8')}</script>
</body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("baseline", help="baseline Google Benchmark JSON (rpp_bench output)")
    ap.add_argument("candidate", help="candidate JSON to compare against the baseline")
    ap.add_argument("-o", "--output", default="comparison.html", help="HTML output path (default: %(default)s)")
    ap.add_argument("--threshold", type=float, default=5.0,
                    help="percent change treated as noise (default: %(default)s)")
    ap.add_argument("--top", type=int, default=15, help="rows in each biggest-movers table (default: %(default)s)")
    ap.add_argument("--base-label", help="display name for the baseline (default: file stem)")
    ap.add_argument("--new-label", help="display name for the candidate (default: file stem)")
    args = ap.parse_args()

    if not math.isfinite(args.threshold) or args.threshold < 0:
        ap.error("--threshold must be finite and non-negative")

    ctx_b, base = load_results(args.baseline)
    ctx_n, new = load_results(args.candidate)
    page = build_html(args, ctx_b, ctx_n, base, new)
    Path(args.output).write_text(page, encoding="utf-8")
    matched = len(set(base) & set(new))
    print(f"wrote {args.output}: {matched} matched cases "
          f"({len(base)} baseline, {len(new)} candidate)", file=sys.stderr)


if __name__ == "__main__":
    main()
