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

# Dimensions that get their own geomean breakdown panel ("op" gets the big table).
GROUP_KEYS = ["backend", "dtype", "layout", "batch", "size"]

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


def sort_key_value(key, v):
    """Natural ordering for group values: batch numerically, size by pixel count."""
    if key == "batch" and v.isdigit():
        return (0, int(v), v)
    if key == "size" and "x" in v:
        w, _, h = v.partition("x")
        if w.isdigit() and h.isdigit():
            return (0, int(w) * int(h), v)
    return (1, 0, v)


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


def bar(s, span, tip):
    """Diverging bar on a log2 axis centered at 1.0×, clamped to ±span."""
    v = math.log2(s)
    w = min(abs(v) / span, 1.0) * 50 if span > 0 else 0
    side = "pos" if v >= 0 else "neg"
    clip = " clip" if abs(v) > span else ""
    return (f'<div class="track" data-tip="{esc(tip)}"><div class="mid"></div>'
            f'<div class="fill {side}{clip}" style="width:{w:.2f}%"></div></div>')


def bar_span(stats, cap=2.0):
    """Symmetric log2 half-range covering the rows' geomeans (min ±10%, max ±4×)."""
    m = max((abs(math.log2(st["geo"])) for st in stats), default=0)
    return min(max(m * 1.1, math.log2(1.1)), cap)


def stat_cell(st, thr):
    cls, glyph, _ = verdict(st["geo"], thr)
    return f'<td class="num"><span class="g {cls}">{glyph}</span> {fmt_x(st["geo"])}</td>'


def counts_cell(st):
    return (f'<td class="num counts"><span class="up">▲</span>{st["better"]} '
            f'<span class="down">▼</span>{st["worse"]}</td>')


# --------------------------------------------------------------------------- sections

def group_panel(key, rows, thr):
    groups = defaultdict(list)
    for r in rows:
        groups[r["fields"][key] or "—"].append(r)
    items = sorted(groups.items(), key=lambda kv: sort_key_value(key, kv[0]))
    stats = [(k, summarize(v, thr)) for k, v in items]
    span = bar_span([st for _, st in stats])
    body = []
    for k, st in stats:
        tip = (f"{key}={k}\ngeomean {fmt_x(st['geo'])} ({pct_text(st['geo'])})\n"
               f"{st['n']} cases · {st['better']} faster · {st['worse']} slower\n"
               f"range {fmt_x(st['min'])} – {fmt_x(st['max'])}")
        body.append(f"<tr><td>{esc(k)}</td>{stat_cell(st, thr)}"
                    f"<td class='barcell'>{bar(st['geo'], span, tip)}</td>"
                    f"<td class='num dim'>{st['n']}</td>{counts_cell(st)}</tr>")
    return (f'<section class="panel"><h3>by {esc(key)}</h3><table class="grp">'
            f"<thead><tr><th>{esc(key)}</th><th class='num'>geomean</th><th></th>"
            f"<th class='num'>n</th><th class='num'>▲ / ▼</th></tr></thead>"
            f"<tbody>{''.join(body)}</tbody></table></section>")


def op_table(rows, thr):
    by_op = defaultdict(list)
    for r in rows:
        by_op[r["fields"]["op"]].append(r)
    backends = sorted({r["fields"]["backend"] for r in rows})
    stats = sorted(((op, summarize(v, thr), v) for op, v in by_op.items()),
                   key=lambda t: t[1]["geo"])
    span = bar_span([st for _, st, _ in stats])
    multi = len(backends) > 1
    head = "".join(f"<th class='num'>{esc(b)}</th>" for b in backends) if multi else ""
    body = []
    for op, st, v in stats:
        tip = (f"{op}\ngeomean {fmt_x(st['geo'])} ({pct_text(st['geo'])})\n"
               f"{st['n']} cases · {st['better']} faster · {st['worse']} slower")
        per_b = ""
        if multi:
            for b in backends:
                sub = [r for r in v if r["fields"]["backend"] == b]
                if sub:
                    g = geomean([r["speedup"] for r in sub])
                    cls, glyph, _ = verdict(g, thr)
                    per_b += f'<td class="num"><span class="g {cls}">{glyph}</span> {fmt_x(g)}</td>'
                else:
                    per_b += '<td class="num dim">—</td>'
        body.append(
            f"<tr data-op='{esc(op)}'><td class='opname'>{esc(op)}</td>{stat_cell(st, thr)}"
            f"<td class='barcell wide'>{bar(st['geo'], span, tip)}</td>{per_b}"
            f"<td class='num dim'>{fmt_x(st['min'])}</td><td class='num dim'>{fmt_x(st['max'])}</td>"
            f"<td class='num dim'>{st['n']}</td>{counts_cell(st)}</tr>")
    return (f'<table class="grp ops"><thead><tr><th>op</th><th class="num">geomean</th>'
            f'<th class="axis"><span>slower</span><span>1.0×</span><span>faster</span></th>{head}'
            f'<th class="num">min</th><th class="num">max</th><th class="num">n</th>'
            f'<th class="num">▲ / ▼</th></tr></thead><tbody>{"".join(body)}</tbody></table>')


def histogram(rows, thr, nbins_half=20, span=1.0):
    """SVG histogram of log2(speedup); outer bins collect everything past ±span (±2×)."""
    width = span / nbins_half
    counts = [0] * (2 * nbins_half)
    for r in rows:
        v = max(-span, min(span - 1e-12, math.log2(r["speedup"])))
        counts[min(int((v + span) / width), 2 * nbins_half - 1)] += 1
    W, H, padb, padt = 800, 170, 22, 8
    cmax = max(counts) or 1
    bw = W / len(counts)
    lthr = math.log2(1 + thr)
    bars = []
    for i, c in enumerate(counts):
        lo, hi = -span + i * width, -span + (i + 1) * width
        mid = (lo + hi) / 2
        cls = "pos" if mid > lthr else "neg" if mid < -lthr else "neu"
        h = (H - padb - padt) * c / cmax
        lo_t = "≤" if i == 0 else ""
        hi_t = "≥" if i == len(counts) - 1 else ""
        rng = (f"{lo_t}{2 ** hi:.3f}×" if i == 0 else f"{hi_t}{2 ** lo:.3f}×" if hi_t
               else f"{2 ** lo:.3f}× – {2 ** hi:.3f}×")
        tip = f"{rng}\n{c} case{'s' if c != 1 else ''}"
        y = H - padb - h
        bars.append(f'<g class="hb" data-tip="{esc(tip)}"><rect class="hit" x="{i * bw:.1f}" y="{padt}" '
                    f'width="{bw:.1f}" height="{H - padb - padt}"/>'
                    + (f'<rect class="{cls}" x="{i * bw + 1:.1f}" y="{y:.1f}" width="{bw - 2:.1f}" '
                       f'height="{h:.1f}" rx="2"/>' if c else "") + "</g>")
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

CSS = """
:root{color-scheme:dark;--page:#0b0b0b;--surface:#191919;--surface-2:#222;--ink:#efefef;--ink-2:#9c9c9c;
--grid:#303030;--axis:#474747;--border:rgba(255,255,255,.10);--pos:#338ced;--neg:#eb6263;--neu:#383838;
--warn:#fbb315}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1280px;margin:0 auto;padding:28px 24px 64px}
h1{font-size:22px;margin:0 0 4px;font-weight:600}
h2{font-size:16px;font-weight:600;margin:36px 0 12px}
h3{font-size:13px;font-weight:600;margin:0 0 8px;color:var(--ink-2);text-transform:uppercase;letter-spacing:.04em}
.sub{color:var(--ink-2);margin:0 0 20px}
.sub b{color:var(--ink);font-weight:600}
.dim{color:var(--ink-2)} .small{font-size:12px}
.callout{border:1px solid var(--border);border-left:3px solid var(--warn);background:var(--surface);padding:10px 14px;border-radius:6px;margin:0 0 16px}
.callout b{color:var(--warn)}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px}
.tile .k{color:var(--ink-2);font-size:12px}
.tile .v{font-size:28px;font-weight:600;margin-top:2px}
.tile .s{color:var(--ink-2);font-size:12px;margin-top:2px}
.tile.hero{grid-column:span 2}
.tile.hero .v{font-size:40px}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(400px,1fr));gap:12px}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;overflow-x:auto}
.panel .barcell{min-width:90px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:8px;padding:14px 16px;overflow-x:auto}
table{border-collapse:collapse;width:100%}
th,td{padding:4px 8px;text-align:left;white-space:nowrap}
th{font-weight:500;color:var(--ink-2);font-size:12px;border-bottom:1px solid var(--axis)}
td{border-bottom:1px solid var(--grid)}
tbody tr:hover td{background:var(--surface-2)}
.num{text-align:right;font-variant-numeric:tabular-nums}
.counts{font-size:12px;color:var(--ink-2)}
.g{font-size:10px;vertical-align:1px}
.up{color:var(--pos)} .down{color:var(--neg)} .flat{color:var(--ink-2)}
.opname{font-weight:500}
.tag{font-size:11px;color:var(--ink-2);border:1px solid var(--border);border-radius:4px;padding:0 4px;margin-left:4px;font-weight:400}
.barcell{width:30%;min-width:140px}
.barcell.wide{width:34%}
.track{position:relative;height:14px;cursor:default}
.track .mid{position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:var(--axis)}
.track .fill{position:absolute;top:2px;height:10px}
.track .fill.pos{left:calc(50% + 1px);background:var(--pos);border-radius:0 4px 4px 0}
.track .fill.neg{right:calc(50% + 1px);background:var(--neg);border-radius:4px 0 0 4px}
.track .fill.clip.pos{border-radius:0}.track .fill.clip.neg{border-radius:0}
th.axis{display:flex;justify-content:space-between;font-size:11px}
.hist{width:100%;height:170px;display:block}
.hist text{fill:var(--ink-2);font-size:11px}
.hist .pos{fill:var(--pos)} .hist .neg{fill:var(--neg)} .hist .neu{fill:#5a5a5a}
.hist .hit{fill:transparent} .hist .hb:hover .hit{fill:rgba(255,255,255,.04)}
.hist .base{stroke:var(--axis)} .hist .center{stroke:var(--axis);stroke-dasharray:3 3}
.legend{display:flex;gap:16px;color:var(--ink-2);font-size:12px;margin-top:6px}
.legend i{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:5px;vertical-align:-1px}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:12px}
table.meta td{white-space:normal;word-break:break-all;font-size:12px}
table.meta td:first-child{white-space:nowrap;word-break:normal;width:1%}
table.meta tr.diff td:not(:first-child){color:var(--warn)}
details{margin-top:10px} summary{cursor:pointer;color:var(--ink-2)}
ul.keys{font:12px ui-monospace,monospace;color:var(--ink-2);max-height:260px;overflow:auto;margin:6px 0}
.controls{display:flex;gap:10px;align-items:center;margin-bottom:10px;flex-wrap:wrap}
input,select{background:var(--surface-2);color:var(--ink);border:1px solid var(--axis);border-radius:6px;padding:6px 8px;font:inherit}
input{min-width:340px}
#cases th{cursor:pointer;user-select:none;position:sticky;top:0;background:var(--surface)}
#cases th.sorted::after{content:" ↕";color:var(--ink)}
#cases td{font-size:12.5px}
#cases button{background:none;border:0;color:#8bc0ff;cursor:pointer;font:inherit;padding:0}
#cases tr.selected{background:#203048}
#timings{margin-bottom:14px}
#case-name{overflow-wrap:anywhere;font-size:12px}
#timings td:nth-child(2),#timings td:nth-child(4){width:35%}
#timings i{display:block;height:9px;background:#aba5ff;border-radius:2px}
#timings td:nth-child(4) i{background:#4fcdb6}
.scroll{max-height:640px;overflow:auto}
#tip{position:fixed;pointer-events:none;background:#2a2a2a;color:var(--ink);border:1px solid var(--border);
border-radius:6px;padding:6px 9px;font-size:12px;white-space:pre;box-shadow:0 4px 14px rgba(0,0,0,.5);display:none;z-index:9}
"""

JS = r"""
const tip=document.getElementById('tip');
document.addEventListener('mousemove',e=>{
  const t=e.target.closest('[data-tip]');
  if(!t){tip.style.display='none';return;}
  tip.textContent=t.dataset.tip;tip.style.display='block';
  const r=tip.getBoundingClientRect();
  let x=e.clientX+14,y=e.clientY+14;
  if(x+r.width>innerWidth-8)x=e.clientX-r.width-14;
  if(y+r.height>innerHeight-8)y=e.clientY-r.height-14;
  tip.style.left=x+'px';tip.style.top=y+'px';
});
const KEYS=["op","backend","dtype","layout","batch","size","dst","params"];
const fmtT=ns=>ns>=1e9?(ns/1e9).toPrecision(3)+' s':ns>=1e6?(ns/1e6).toPrecision(3)+' ms':ns>=1e3?(ns/1e3).toPrecision(3)+' µs':ns.toPrecision(3)+' ns';
const fmtCv=c=>c==null?'—':(c*100).toFixed(1)+'%';
const tbody=document.querySelector('#cases tbody'),q=document.getElementById('q'),st=document.getElementById('st'),cnt=document.getElementById('cnt');
let sortCol=10,sortDir=1;
function cls(s){return s>1+THR?['up','▲']:s<1/(1+THR)?['down','▼']:['flat','●'];}
function showTimings(r){
  document.getElementById('case-name').textContent=r?r[13]:'No matching case';
  const body=document.querySelector('#timings tbody');
  if(!r){body.innerHTML='';return;}
  const values=[['Total wall',r[8],r[9]]];
  for(const [key,label] of Object.entries(TIMINGS)){
    const a=r[14][key],b=r[15][key];
    if(a!=null||b!=null)values.push([label,a,b]);
  }
  const max=Math.max(...values.map(([,a,b])=>Math.max(a||0,b||0)));
  const pair=v=>'<td>'+(v==null?'':'<i style="width:'+100*v/max+'%"></i>')+
    '</td><td class="num">'+(v==null?'—':fmtT(v))+'</td>';
  body.innerHTML=values.map(([label,a,b])=>'<tr><td>'+label+'</td>'+pair(a)+pair(b)+
    '<td class="num">'+(a>0&&b>0?(a/b).toFixed(3)+'×':'—')+'</td></tr>').join('');
}
function render(){
  let re=null;try{re=q.value?new RegExp(q.value,'i'):null}catch(e){re=null}
  const want=st.value;
  let rows=CASES.filter(r=>{
    if(re&&!re.test(r[13]))return false;
    if(want){const c=cls(r[10])[0];if(c!==want)return false;}
    return true;});
  rows.sort((a,b)=>{const x=a[sortCol],y=b[sortCol];return (x<y?-1:x>y?1:0)*sortDir;});
  cnt.textContent=rows.length+' of '+CASES.length+' cases';
  const out=[];
  for(const r of rows.slice(0,2000)){
    const [c,g]=cls(r[10]);
    const cells=KEYS.map((k,i)=>{
      const v=r[i].replaceAll('&','&amp;').replaceAll('<','&lt;');
      return '<td'+(i>3?' class="dim"':'')+'>'+(i?v:'<button>'+v+'</button>')+'</td>';
    });
    out.push('<tr>'+cells.join('')
      +'<td class="num dim">'+fmtT(r[8])+'</td><td class="num dim">'+fmtT(r[9])+'</td>'
      +'<td class="num"><span class="g '+c+'">'+g+'</span> '+r[10].toFixed(3)+'×</td>'
      +'<td class="num dim">'+fmtCv(r[11])+'</td><td class="num dim">'+fmtCv(r[12])+'</td></tr>');
  }
  if(rows.length>2000)out.push('<tr><td colspan="13" class="dim">… '+(rows.length-2000)+' more — refine the filter</td></tr>');
  tbody.innerHTML=out.join('');
  function select(index){
    tbody.querySelector('.selected')?.classList.remove('selected');
    if(rows[index])tbody.rows[index].classList.add('selected');
    showTimings(rows[index]);
  }
  tbody.onclick=e=>{
    const tr=e.target.closest('tr');
    if(tr&&rows[tr.sectionRowIndex])select(tr.sectionRowIndex);
  };
  select(0);
}
document.querySelectorAll('#cases th').forEach((th,i)=>th.addEventListener('click',()=>{
  sortDir=(sortCol===i)?-sortDir:1;sortCol=i;
  document.querySelectorAll('#cases th').forEach(h=>h.classList.remove('sorted'));th.classList.add('sorted');render();}));
q.addEventListener('input',render);st.addEventListener('change',render);
document.querySelectorAll('tr[data-op]').forEach(tr=>tr.addEventListener('click',()=>{
  q.value='^op:'+tr.dataset.op+'/';render();document.getElementById('all').scrollIntoView({behavior:'smooth'});}));
render();
"""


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
        warnings.append(f"{noisy} of {len(rows)} cases have a run-to-run CV above the ±{args.threshold:g}% "
                        f"threshold; their verdicts may be noise")
    warn_html = "".join(f'<div class="callout"><b>⚠ Heads up:</b> {w}</div>' for w in warnings)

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

    panels = "".join(group_panel(k, rows, thr) for k in GROUP_KEYS
                     if len({r["fields"][k] for r in rows}) > 0)
    unmatched = unmatched_list(only_b, "only in the baseline") + unmatched_list(only_n, "only in the candidate")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>rpp-bench: {esc(label_n)} vs {esc(label_b)}</title><style>{CSS}</style></head>
<body><main>
<h1>rpp-bench comparison</h1>
<p class="sub">Candidate <b>{esc(label_n)}</b> vs baseline <b>{esc(label_b)}</b> · speedup = baseline time ÷ candidate time
(&gt; 1× is faster) · groups use the geometric mean · noise threshold ±{args.threshold:g}% · generated {datetime.now():%Y-%m-%d %H:%M}</p>
{warn_html}
{tiles}

<h2>Distribution of per-case speedups</h2>
<div class="card">{histogram(rows, thr)}
<div class="legend"><span><i style="background:var(--neg)"></i>slower than −{args.threshold:g}%</span>
<span><i style="background:#5a5a5a"></i>within ±{args.threshold:g}%</span>
<span><i style="background:var(--pos)"></i>faster than +{args.threshold:g}%</span>
<span>log scale · outer bins collect everything beyond 0.5× / 2×</span></div></div>

<h2>Geomean by category</h2>
<div class="panels">{panels}</div>

<h2>Geomean by op <span class="dim small">(worst first · click a row to list its cases)</span></h2>
<div class="card">{op_table(rows, thr)}</div>

<h2>Biggest movers</h2>
<div class="two">
<div class="card"><h3><span class="down">▼</span> Top regressions</h3>{movers(rows, thr, args.top, True)}</div>
<div class="card"><h3><span class="up">▲</span> Top improvements</h3>{movers(rows, thr, args.top, False)}</div>
</div>

<h2 id="all">All matched cases</h2>
<div class="card">
<div class="controls"><input id="q" placeholder="regex over the case name, e.g. backend:HIP/dtype:F32">
<select id="st"><option value="">all verdicts</option><option value="down">▼ slower</option>
<option value="up">▲ faster</option><option value="flat">● unchanged</option></select><span id="cnt" class="dim small"></span></div>
<h3>Median time per call · select a case below</h3>
<div id="case-name"></div>
<p class="dim small">Bars share one scale per case. GPU stream and process CPU can overlap wall time.
Missing measurements appear as —. Verdicts use total wall time.</p>
<table id="timings"><thead><tr><th>Metric</th><th colspan="2">Baseline</th>
<th colspan="2">Candidate</th><th class="num">Ratio B/C</th></tr></thead><tbody></tbody></table>
<div class="scroll"><table id="cases"><thead><tr>
<th>op</th><th>backend</th><th>dtype</th><th>layout</th><th>batch</th><th>size</th><th>dst</th><th>params</th>
<th class="num">wall base</th><th class="num">wall cand</th><th class="num sorted">speedup</th>
<th class="num">CV base</th><th class="num">CV cand</th></tr></thead><tbody></tbody></table></div>
{unmatched}
</div>

<h2>Run metadata <span class="dim small">(differences highlighted)</span></h2>
<div class="card">{meta_panel(ctx_b, ctx_n)}</div>
</main>
<div id="tip"></div>
<script>const THR={thr};const TIMINGS={json.dumps(TIMINGS)};const CASES={cases_json};{JS}</script>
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

    ctx_b, base = load_results(args.baseline)
    ctx_n, new = load_results(args.candidate)
    page = build_html(args, ctx_b, ctx_n, base, new)
    Path(args.output).write_text(page, encoding="utf-8")
    matched = len(set(base) & set(new))
    print(f"wrote {args.output}: {matched} matched cases "
          f"({len(base)} baseline, {len(new)} candidate)", file=sys.stderr)


if __name__ == "__main__":
    main()
