"""Compares whole TextGrad runs with different --step-rule settings (step A1, stage 3) with
uncorrected TextGrad and the derivative-free baselines, at equal numbers of loss evaluations
and at equal numbers of LLM steps. No LLM calls.

    python/.venv/bin/python python/idea1/compare_step_rules.py \\
        results/idea1/long results/idea1/steprule-accept results/idea1/steprule-backtrack3 \\
        results/idea1/steprule-search3

Every run is scored by the best loss it has seen so far, as the normalized gap
(f − f*) / (f(θ0) − f*) (1 = no progress, 0 = optimal; f* from the answer key), and the
table shows the median over problems of log10 of that gap (lower is better). Only problems
present in every folder are compared. The derivative-free baselines come from
results/idea1/dfo/dfo.jsonl (es: median over its seeds; nm: Nelder–Mead).
Writes results/idea1/stepsize/step-rules.md.
"""

import argparse
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else math.inf
    except (TypeError, ValueError):
        return math.inf


def meta_of(m):
    return m if isinstance(m, dict) else json.loads(m.replace("'", '"').replace("None", "null")) if m else {}


def load_runs(folder):
    """{(program, rule): [(loss_evals, llm_step, best_so_far), ...]} for finished runs."""
    folder = Path(folder)
    finished = {json.loads(l)["run_id"] for l in (folder / "runs.jsonl").open()}
    f0, fstar, curves = {}, {}, defaultdict(list)
    for line in (folder / "gd.jsonl").open():
        g = json.loads(line)
        fstar[g["program"]] = meta_of(g.get("meta")).get("f_star")
        losses = g["losses"] if isinstance(g["losses"], list) else json.loads(g["losses"])
        f0[g["program"]] = num(losses[0])
    rows = defaultdict(list)
    for line in (folder / "steps.jsonl").open():
        r = json.loads(line)
        if r["run_id"] in finished and str(r.get("sample", 0)) == "0":
            rows[r["run_id"]].append(r)
    for run_id, rs in rows.items():
        rs.sort(key=lambda r: int(r["step"]))
        prog, rule = rs[0]["program"], rs[0].get("step_rule") or "none"
        best = num(rs[0]["loss_before"])
        curve = []
        for i, r in enumerate(rs):
            best = min(best, num(r.get("loss_after")), num(r.get("step_loss")))
            evals = int(r["loss_evals"]) if r.get("loss_evals") is not None else i + 1
            curve.append((evals, i + 1, best))
        curves[(prog, rule)].append(curve)
    return curves, f0, fstar


def gap(v, f0, fs):
    if fs is None or not f0 > fs:
        return None
    return max((v - fs) / (f0 - fs), 1e-12)


def at_evals(curve, k):
    vals = [b for e, _, b in curve if e <= k]
    return vals[-1] if vals else None


def at_steps(curve, k):
    vals = [b for _, s, b in curve if s <= k]
    return vals[-1] if len(vals) >= k else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 30, 60])
    ap.add_argument("--steps", type=int, nargs="+", default=[10, 20])
    args = ap.parse_args()
    curves, f0, fstar = {}, {}, {}
    for folder in args.folders:
        c, a, b = load_runs(REPO / folder if not Path(folder).is_absolute() else folder)
        for k, v in c.items():
            curves.setdefault(k, []).extend(v)
        f0.update(a)
        fstar.update(b)
    rules = sorted({r for _, r in curves}, key=lambda r: ["none", "accept", "backtrack3", "search3"].index(r)
                   if r in ("none", "accept", "backtrack3", "search3") else 9)
    programs = sorted(p for p in {p for p, _ in curves} if all((p, r) in curves for r in rules))
    dfo = {}
    for line in (REPO / "results" / "idea1" / "dfo" / "dfo.jsonl").open():
        d = json.loads(line)
        es = d["es"] if isinstance(d["es"], list) else json.loads(d["es"])
        nm = d["nm"] if isinstance(d["nm"], list) else json.loads(d["nm"])
        dfo[d["program"]] = {"es": [st.median(num(run[k]) for run in es) for k in range(len(es[0]))],
                             "nm": [num(v) for v in nm]}

    def summarize(values):
        vals = [math.log10(v) for v in values if v is not None]
        return f"{st.median(vals):.2f}" if vals else "–"

    lines = [f"# Step rules vs uncorrected TextGrad and derivative-free baselines ({len(programs)} problems)\n",
             "Median over problems of log10((f_best − f*) / (f(θ0) − f*)); lower is better.\n",
             "| Method | " + " | ".join(f"{k} evaluations" for k in args.budgets) + " | "
             + " | ".join(f"{k} LLM steps" for k in args.steps) + " |",
             "|---|" + "---|" * (len(args.budgets) + len(args.steps))]
    for rule in rules:
        cells = []
        for k in args.budgets:
            cells.append(summarize([gap(at_evals(c, k), f0[p], fstar[p]) for p in programs
                                    for c in curves[(p, rule)] if at_evals(c, k) is not None]))
        for k in args.steps:
            cells.append(summarize([gap(at_steps(c, k), f0[p], fstar[p]) for p in programs
                                    for c in curves[(p, rule)] if at_steps(c, k) is not None]))
        name = "TextGrad, uncorrected" if rule == "none" else f"TextGrad + {rule}"
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    for key, name in (("es", "(1+1)-ES (median of seeds)"), ("nm", "Nelder–Mead")):
        cells = [summarize([gap(min(dfo[p][key][:k + 1]), f0[p], fstar[p]) for p in programs if p in dfo])
                 for k in args.budgets] + ["–"] * len(args.steps)
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines)
    out = REPO / "results" / "idea1" / "stepsize" / "step-rules.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
