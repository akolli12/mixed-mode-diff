"""Summarise finished Idea 2 runs (step 6 of docs/idea2_runs.md). No LLM or Julia calls.

    python/.venv/bin/python python/idea2/summarize.py results/idea2/channels64-precond-* \\
        --out results/idea2/summary-precond

Runs are grouped by (family, N, frame) and compared by mode. For each group it writes to
--out (and prints) summary.md with
  - final quality: each run's best program on the test split (work score, iterations-only
    score, cost), the mean per mode, ranks, and exact permutation tests between modes;
  - search efficiency: the best validation score after each LLM call, mean per mode;
  - reliability: how often candidates failed, by stage;
  - use of the gradient report: whether the next program acts on what the report flags
    (`ours`, which sees the report, against `score_only`, whose tuning produces the same
    report but is not shown it);
  - cost: calls, tokens and dollars;
and two plots: test iterations (and work) by contrast, and validation score by LLM call.

--rescored uses <run>/test_rescored.json (from rescore.py) where it exists.
"""

import argparse
import itertools
import json
import math
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

PRICE_IN, PRICE_OUT = 0.95e-6, 4e-6        # Kimi, $ per token (used if llm.py cannot be imported)
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "idea1"))
    from llm import cost_of
except Exception:  # noqa: BLE001 - e.g. litellm not installed: read the price table from llm.py itself
    def cost_of(spec, tin, tout, _cache={}):
        if "prices" not in _cache:
            import ast
            import re as _re
            src = (Path(__file__).resolve().parents[1] / "idea1" / "llm.py").read_text()
            m = _re.search(r"^PRICES = (\{.*?^\})", src, _re.S | _re.M)
            _cache["prices"] = ast.literal_eval(m.group(1)) if m else {}
        if spec.startswith("prime:"):
            rest = spec[len("prime:"):]
            name = rest.partition("@")[0] if "@" in rest else (
                rest.rpartition(":")[0] if rest.rpartition(":")[2] in ("minimal", "low", "medium", "high") else rest)
        else:
            name = spec.partition(":")[0]
        price = _cache["prices"].get(name)
        return None if price is None else (tin * price[0] + tout * price[1]) / 1e6


def run_cost(spec, tin, tout):
    if cost_of is not None:
        c = cost_of(spec, tin, tout)
        if c is not None:
            return c
    return tin * PRICE_IN + tout * PRICE_OUT
MODES = ("ours", "score_only", "llm_only")


# ---------------------------------------------------------------- loading

def load_run(path, rescored):
    path = Path(path)
    cfg = json.loads((path / "config.json").read_text())
    rows = [json.loads(line) for line in (path / "candidates.jsonl").open()]
    test_file = path / ("test_rescored.json" if rescored and (path / "test_rescored.json").exists() else "test.json")
    test = json.loads(test_file.read_text()) if test_file.exists() else None
    return {"name": path.name, "path": path, "cfg": cfg, "rows": rows, "test": test,
            "test_file": test_file.name, "group": (cfg["family"], cfg["N"], cfg["frame"]), "mode": cfg["mode"]}


def finite(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


# ---------------------------------------------------------------- statistics

def permutation_p(a, b):
    """Exact two-sided permutation test on the difference of means (small samples only)."""
    pooled, n = a + b, len(a)
    obs = abs(st.mean(a) - st.mean(b))
    hits = total = 0
    for idx in itertools.combinations(range(len(pooled)), n):
        x = [pooled[i] for i in idx]
        y = [pooled[i] for i in range(len(pooled)) if i not in idx]
        total += 1
        hits += abs(st.mean(x) - st.mean(y)) >= obs - 1e-12
    return hits / total


def fmt(x, d=3):
    return f"{x:.{d}f}" if finite(x) else "–"


# ---------------------------------------------------------------- report usage

def parse_program(code):
    """THETA_NAMES, LOWER, UPPER from a program, or None if they cannot be read."""
    if not code:
        return None

    def vec(name):
        m = re.search(rf"const {name}\s*=\s*(?:Float64)?\[(.*?)\]", code, re.S)
        if not m:
            return None
        try:
            return [float(eval(x.strip(), {"__builtins__": {}}, {"pi": math.pi}))
                    for x in m.group(1).replace("\n", " ").split(",") if x.strip()]
        except Exception:
            return None
    m = re.search(r"const THETA_NAMES\s*=\s*(?:String)?\[(.*?)\]", code, re.S)
    names = re.findall(r'"([^"]*)"', m.group(1)) if m else None
    lo, hi = vec("LOWER"), vec("UPPER")
    if not names or lo is None or hi is None or not (len(names) == len(lo) == len(hi)):
        return None
    return {n: (l, h) for n, l, h in zip(names, lo, hi)}


REPORT_WORDS = re.compile(r"sensitiv|stuck|no effect|gradient report|at (its|the) (upper|lower) bound", re.I)


def report_usage(run):
    """Per flagged parameter in the parent's report, what the next program did with it.
    Unflagged parameters of the same parents are the control for ordinary churn."""
    rows = {r["iteration"]: r for r in run["rows"]}
    out = Counter()
    for r in run["rows"][1:]:
        parent = rows.get(r.get("parent"))
        rep = ((parent or {}).get("eval") or {}).get("report")
        new = parse_program(r.get("code"))
        if not rep:
            continue
        if r.get("reply"):
            out["replies"] += 1
            out["replies mentioning the report's terms"] += bool(REPORT_WORDS.search(r["reply"]))
        if new is None:
            continue
        for p in rep["params"]:
            name, kept = p["name"], p["name"] in new
            if p["at_bound"] in ("upper", "lower"):
                side = p["at_bound"]
                out["stuck at a bound"] += 1
                if kept:
                    lo, hi = new[name]
                    widened = hi > p["upper"] + 1e-12 if side == "upper" else lo < p["lower"] - 1e-12
                    out["stuck: bound widened"] += widened
                    out["stuck: kept, bound not widened"] += not widened
                else:
                    out["stuck: name gone"] += 1
            elif p["no_effect"]:
                out["no effect"] += 1
                out["no effect: name gone"] += not kept
            else:
                out["unflagged"] += 1
                out["unflagged: name gone"] += not kept
                if kept:
                    lo, hi = new[name]
                    out["unflagged: kept"] += 1
                    out["unflagged: a bound widened"] += (hi > p["upper"] + 1e-12) or (lo < p["lower"] - 1e-12)
    return out


# ---------------------------------------------------------------- summary of one group

def summarize_group(group, runs, out_dir, lines):
    family, N, frame = group
    lines.append(f"## {family}, N = {N}, frame `{frame}`\n")
    by_mode = defaultdict(list)
    for r in runs:
        by_mode[r["mode"]].append(r)
    modes = [m for m in MODES if m in by_mode] + [m for m in by_mode if m not in MODES]

    # final quality
    scored = [r for r in runs if r["test"] and r["test"]["best"].get("ok", True) and finite(r["test"]["best"].get("score"))]
    order = sorted(scored, key=lambda r: r["test"]["best"]["score"])
    rank = {r["name"]: i + 1 for i, r in enumerate(order)}
    lines.append("### Final quality (test split, best program of each run; lower is better)\n")
    lines.append("Score = mean log10 work in matvec equivalents (or iterations, for runs scored before "
                 "the work score). Rank is among the runs in this table.\n")
    lines.append("| Run | Mode | Start | Best | Iterations only | Cost per iteration | Prepare + setup | Unconverged test problems | Rank | From |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(scored, key=lambda r: (modes.index(r["mode"]), r["name"])):
        b, s = r["test"]["best"], r["test"]["start"]
        cpi = 1 + b["cost_per_iteration"] if "cost_per_iteration" in b else None
        fixed = b.get("prepare_cost", 0) + b.get("setup_cost", 0) if "prepare_cost" in b else None
        lines.append(f"| {r['name']} | {r['mode']} | {fmt(s['score'])} | {fmt(b['score'])} | {fmt(b.get('iteration_score'))} "
                     f"| {fmt(cpi, 1)} | {fmt(fixed, 0)} | {b.get('failed', '–')} | {rank[r['name']]} | {r['test_file']} |")
    lines.append("")
    lines.append("| Mode | Runs | Mean best | SD | Mean start | Ranks |")
    lines.append("|---|---|---|---|---|---|")
    scores = {}
    for m in modes:
        rs = [r for r in scored if r["mode"] == m]
        if not rs:
            continue
        v = [r["test"]["best"]["score"] for r in rs]
        scores[m] = v
        sd = st.stdev(v) if len(v) > 1 else float("nan")
        lines.append(f"| {m} | {len(v)} | {fmt(st.mean(v))} | {fmt(sd)} | {fmt(st.mean(r['test']['start']['score'] for r in rs))} "
                     f"| {', '.join(str(rank[r['name']]) for r in sorted(rs, key=lambda r: rank[r['name']]))} |")
    lines.append("")
    pairs = [(a, b) for a, b in itertools.combinations(scores, 2) if len(scores[a]) > 1 and len(scores[b]) > 1]
    if pairs:
        lines.append("Exact permutation tests (two-sided, difference of mean best scores):\n")
        for a, b in pairs:
            lines.append(f"- {a} vs {b}: difference {st.mean(scores[a]) - st.mean(scores[b]):+.3f}, "
                         f"p = {permutation_p(scores[a], scores[b]):.2f}")
        lines.append("")

    # search efficiency
    lines.append("### Search efficiency (best validation score after each LLM call)\n")
    curves = {}
    for r in runs:
        best, curve = math.inf, []
        for row in r["rows"]:
            s = row.get("score")
            if finite(s):
                best = min(best, s)
            curve.append(best)
        curves[r["name"]] = curve
    n_max = max(len(c) for c in curves.values())
    marks = [k for k in (0, 5, 10, 15, 20, 30, 40) if k < n_max]
    lines.append("| Mode | " + " | ".join(f"after {k}" for k in marks) + " |")
    lines.append("|---|" + "---|" * len(marks))
    for m in modes:
        cs = [curves[r["name"]] for r in by_mode[m]]
        vals = []
        for k in marks:
            v = [c[min(k, len(c) - 1)] for c in cs if finite(c[min(k, len(c) - 1)])]
            vals.append(fmt(st.mean(v)) if v else "–")
        lines.append(f"| {m} | " + " | ".join(vals) + " |")
    lines.append("")

    # reliability
    lines.append("### Reliability (candidates by outcome)\n")
    stages = Counter()
    per_mode = defaultdict(Counter)
    for r in runs:
        for row in r["rows"][1:]:
            ev = row.get("eval") or {}
            key = "ok" if ev.get("ok") else ev.get("stage", "?")
            per_mode[r["mode"]][key] += 1
            stages[key] += 1
    cols = ["ok"] + [k for k, _ in stages.most_common() if k != "ok"]
    lines.append("| Mode | " + " | ".join(cols) + " |")
    lines.append("|---|" + "---|" * len(cols))
    for m in modes:
        lines.append(f"| {m} | " + " | ".join(str(per_mode[m][k]) for k in cols) + " |")
    lines.append("")

    # report usage
    use = {m: Counter() for m in ("ours", "score_only") if m in by_mode}
    for m in use:
        for r in by_mode[m]:
            use[m] += report_usage(r)
    if use:
        lines.append("### Use of the gradient report\n")
        lines.append("For every parameter of the parent program, what the next program did with it. "
                     "`ours` is shown the report; `score_only` gets the same report computed but not shown, "
                     "so it is the control. Programs whose THETA_NAMES/LOWER/UPPER cannot be read are skipped.\n")

        def rate(c, num, den):
            return f"{c[num]}/{c[den]} ({100 * c[num] / c[den]:.0f}%)" if c[den] else "–"
        lines.append("| | " + " | ".join(use) + " |")
        lines.append("|---|" + "---|" * len(use))
        for label, num, den in [
            ("stuck at a bound → bound widened", "stuck: bound widened", "stuck at a bound"),
            ("stuck at a bound → parameter gone", "stuck: name gone", "stuck at a bound"),
            ("no effect → parameter gone", "no effect: name gone", "no effect"),
            ("unflagged → parameter gone (control)", "unflagged: name gone", "unflagged"),
            ("unflagged, kept → a bound widened (control)", "unflagged: a bound widened", "unflagged: kept"),
            ("replies using the report's terms", "replies mentioning the report's terms", "replies"),
        ]:
            lines.append(f"| {label} | " + " | ".join(rate(use[m], num, den) for m in use) + " |")
        lines.append("")

    # cost
    lines.append("### Cost\n")
    lines.append("| Mode | Calls | Tokens in | Tokens out | Dollars |")
    lines.append("|---|---|---|---|---|")
    for m in modes:
        calls = tin = tout = 0
        dollars = 0.0
        for r in by_mode[m]:
            last = r["rows"][-1]
            ti, to = last.get("prompt_tokens") or 0, last.get("completion_tokens") or 0
            calls += last.get("calls") or 0
            tin += ti
            tout += to
            dollars += run_cost(r["cfg"].get("model", "kimi-k2.6"), ti, to)
        lines.append(f"| {m} | {calls} | {tin / 1e3:.0f}k | {tout / 1e3:.0f}k | ${dollars:.2f} |")
    lines.append("")

    plot_group(group, runs, scored, curves, modes, out_dir, lines)


def plot_group(group, runs, scored, curves, modes, out_dir, lines):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        lines.append("(matplotlib not available: no plots)\n")
        return
    tag = "-".join(str(x) for x in group)
    colors = {"ours": "#d1495b", "score_only": "#2e86ab", "llm_only": "#6a994e"}
    has_work = any("median_work_by_contrast" in r["test"]["best"] for r in scored)
    fig, axes = plt.subplots(1, 2 if has_work else 1, figsize=(11 if has_work else 6, 4.2), squeeze=False)
    keys = [("median_iterations_by_contrast", "median iterations to 1e-8")]
    if has_work:
        keys.append(("median_work_by_contrast", "median work (matvecs)"))
    for ax, (key, label) in zip(axes[0], keys):
        for r in scored:
            d = r["test"]["best"].get(key)
            if not d:
                continue
            xs = sorted(d, key=float)
            ax.plot([float(x) for x in xs], [d[x] for x in xs], color=colors.get(r["mode"], "gray"),
                    alpha=0.8, marker="o", ms=3, label=r["mode"])
        d = scored[0]["test"]["start"].get(key) if scored else None
        if d:
            xs = sorted(d, key=float)
            ax.plot([float(x) for x in xs], [d[x] for x in xs], "k--", label="starting program")
        ax.set_yscale("log"); ax.set_xlabel("contrast level"); ax.set_ylabel(label)
        h, l = ax.get_legend_handles_labels()
        uniq = dict(zip(l, h))
        ax.legend(uniq.values(), uniq.keys(), fontsize=8)
    fig.suptitle(f"Best program per run on the test split: {group[0]}, N = {group[1]}, {group[2]}")
    fig.tight_layout()
    f1 = out_dir / f"test-by-contrast-{tag}.png"
    fig.savefig(f1, dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.2))
    for r in runs:
        c = curves[r["name"]]
        ax.plot(range(len(c)), c, color=colors.get(r["mode"], "gray"), alpha=0.8, label=r["mode"])
    h, l = ax.get_legend_handles_labels()
    uniq = dict(zip(l, h))
    ax.legend(uniq.values(), uniq.keys(), fontsize=8)
    ax.set_xlabel("LLM calls"); ax.set_ylabel("best validation score so far")
    ax.set_title(f"Search efficiency: {group[0]}, N = {group[1]}, {group[2]}")
    fig.tight_layout()
    f2 = out_dir / f"search-{tag}.png"
    fig.savefig(f2, dpi=150); plt.close(fig)
    lines.append(f"Plots: `{f1.name}`, `{f2.name}`\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run folders (results/idea2/<name>)")
    ap.add_argument("--out", default="results/idea2/summary", help="folder for summary.md and the plots")
    ap.add_argument("--rescored", action="store_true", help="use test_rescored.json where it exists")
    args = ap.parse_args()
    runs = [load_run(p, args.rescored) for p in args.runs if (Path(p) / "candidates.jsonl").exists()]
    if not runs:
        raise SystemExit("no run folders with candidates.jsonl given")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)
    lines = [f"# Idea 2 summary ({len(runs)} runs)\n"]
    for g in sorted(groups):
        summarize_group(g, groups[g], out_dir, lines)
    text = "\n".join(lines)
    (out_dir / "summary.md").write_text(text)
    print(text)
    print(f"\nWritten to {out_dir}/")


if __name__ == "__main__":
    main()
