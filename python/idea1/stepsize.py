"""Step-length corrections for TextGrad proposals (step A1 in docs/idea2_runs.md). No LLM calls.

Every scored proposal in results/idea1/*/steps.jsonl is a direction d = θ_new − θ with a
length the LLM chose. julia/idea1/step_grid.jl evaluates f(θ + α d) on a grid of multipliers
α (0, 1/64, ..., 1, 2, 4, 8); this script compares ways of choosing α, at the number of loss
evaluations each one needs, against the best α on the grid (an 11-evaluation line search):

    none          α = 1, the LLM's own step                                   1 evaluation
    constant      α = β, one rescaling learned on the other families           1
    accept        α = 1 if it lowers the loss, else stay (α = 0)             1
    calibrated    α from the step's size relative to |θ| (learned on the other families:
                  log2 α ≈ a + b log2(|d| / |θ|)); α = 1 where |θ| is ~0      1
    calibrated+accept   the same, staying put if the calibrated step raises the loss   1
    backtrack-k   α = 1, halved until the loss drops, at most k evaluations    ≤ k
    search-3      best of α ∈ {1/2, 1, 2} (and staying put)                   3
    search-5      best of α ∈ {1/4, 1/2, 1, 2, 4}                              5
    oracle        best α on the whole grid                                    11

The learned ones (constant, calibrated) are fitted leave-one-family-out: the numbers used on
a family come only from the other families, which is how a correction learned where exact
gradients exist would be used on a new task.

    python/.venv/bin/python python/idea1/stepsize.py             # TextGrad proposals
    python/.venv/bin/python python/idea1/stepsize.py --method all

Per step, "gain" is the loss decrease divided by the oracle's, clipped to [-1, 1]
(1 = as good as the best α on the grid; negative = the loss went up). Steps where no α on
the grid lowers the loss are counted only in "worse" (how often the loss went up).
Writes results/idea1/stepsize/summary-<method>.md.
"""

import argparse
import glob
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "results" / "idea1" / "stepsize"


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def vec(x):
    return x if isinstance(x, list) else json.loads(x)


def load(method):
    grid = {}
    for line in (OUT / "grid.jsonl").open():
        g = json.loads(line)
        grid[(g["folder"], g["run_id"], str(g["step"]), str(g["sample"]))] = g
    steps = []
    for f in glob.glob(str(REPO / "results" / "idea1" / "*" / "steps.jsonl")):
        folder = Path(f).parent.name
        for line in open(f):
            r = json.loads(line)
            m = r.get("method") or ("opro" if folder == "opro" else "direct" if folder == "direct" else "textgrad")
            if method != "all" and m != method:
                continue
            g = grid.get((folder, r["run_id"], str(r["step"]), str(r.get("sample", 0))))
            if g is None:
                continue
            f0 = num(r.get("loss_before"))
            if f0 is None:
                continue
            theta, new = vec(r["theta"]), vec(r["theta_new"])
            step = math.dist(theta, new)
            size = math.sqrt(sum(x * x for x in theta))
            if step == 0:
                continue
            losses = [math.inf if v is None else v for v in g["losses"]]
            steps.append({"family": r["family"], "folder": folder, "f0": f0, "alphas": g["alphas"],
                          "f": dict(zip(g["alphas"], losses)), "rel": step / max(size, 1e-12)})
    return steps


# ------------------------------------------------------------------ policies: (alpha, evaluations)

def f_at(s, a):
    return s["f"].get(a, math.inf)


def accept(s, a):
    return a if f_at(s, a) < s["f0"] else 0.0


def backtrack(s, k):
    a = 1.0
    for _ in range(k):
        if f_at(s, a) < s["f0"]:
            return a
        a /= 2
    return 0.0


def backtrack_from(s, a, k):
    """Backtracking that starts from a calibrated multiplier instead of 1."""
    for _ in range(k):
        if f_at(s, a) < s["f0"]:
            return a
        a = snap(a / 2, s["alphas"])
    return 0.0


def search(s, alphas):
    best = min(alphas, key=lambda a: f_at(s, a))
    return best if f_at(s, best) < s["f0"] else 0.0


def snap(a, alphas):
    """The grid multiplier nearest to a in log scale (positive ones only)."""
    pos = [x for x in alphas if x > 0]
    return min(pos, key=lambda x: abs(math.log2(x) - math.log2(a)))


def fit_constant(train):
    """The single grid multiplier with the best mean gain on the training steps."""
    alphas = [a for a in train[0]["alphas"] if a > 0]
    return max(alphas, key=lambda a: st.mean(gain(s, a) for s in train))


REL_MAX = 1e3   # |d|/|θ| above this means θ is ~0 (e.g. a zero starting point): no calibration


def fit_calibration(train):
    """Least squares log2(best α) ≈ a + b log2(|d|/|θ|) over training steps whose best α is
    positive and whose |θ| is not ~0 (those would dominate the fit with meaningless ratios)."""
    pts = []
    for s in train:
        best = min(s["alphas"], key=lambda a: f_at(s, a))
        if best > 0 and f_at(s, best) < s["f0"] and s["rel"] < REL_MAX:
            pts.append((math.log2(s["rel"]), math.log2(best)))
    xs, ys = zip(*pts)
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


def gain(s, a):
    best = min(s["f"].values())
    top = s["f0"] - best
    if not top > 0:
        return 0.0
    return max(-1.0, min(1.0, (s["f0"] - f_at(s, a)) / top))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="textgrad", help="textgrad, opro, direct or all")
    args = ap.parse_args()
    steps = load(args.method)
    if not steps:
        raise SystemExit("no steps: run julia/idea1/step_grid.jl first")
    families = sorted({s["family"] for s in steps})
    choices = defaultdict(list)        # policy -> [(step, alpha)]
    evals = {"none": 1, "constant": 1, "accept": 1, "calibrated": 1, "calibrated+accept": 1,
             "backtrack-3": 3, "calibrated+backtrack-3": 3, "search-3": 3, "search-5": 5, "oracle": 11}
    fitted = {}
    for fam in families:
        train = [s for s in steps if s["family"] != fam]
        test = [s for s in steps if s["family"] == fam]
        beta = fit_constant(train)
        a, b = fit_calibration(train)
        fitted[fam] = (beta, a, b)
        for s in test:
            alphas = s["alphas"]
            choices["none"].append((s, 1.0))
            choices["constant"].append((s, beta))
            choices["accept"].append((s, accept(s, 1.0)))
            cal = snap(2 ** (a + b * math.log2(s["rel"])), alphas) if s["rel"] < REL_MAX else 1.0
            choices["calibrated"].append((s, cal))
            choices["calibrated+accept"].append((s, accept(s, cal)))
            choices["backtrack-3"].append((s, backtrack(s, 3)))
            choices["calibrated+backtrack-3"].append((s, backtrack_from(s, cal, 3)))
            choices["search-3"].append((s, search(s, [0.5, 1.0, 2.0])))
            choices["search-5"].append((s, search(s, [0.25, 0.5, 1.0, 2.0, 4.0])))
            choices["oracle"].append((s, min(alphas, key=lambda x: f_at(s, x))))

    lines = [f"# Step-length corrections ({args.method} proposals, {len(steps)} steps, "
             f"{len(families)} families)\n",
             "Gain: loss decrease as a fraction of the best α on the grid (clipped to [-1, 1]); "
             "worse: fraction of steps where the loss went up. Learned rows are fitted leave-one-family-out.\n",
             "| Policy | Loss evaluations per step | Mean gain | Median gain | Worse |",
             "|---|---|---|---|---|"]
    for pol, rows in choices.items():
        gains = [gain(s, a) for s, a in rows]
        worse = sum(f_at(s, a) > s["f0"] for s, a in rows) / len(rows)
        lines.append(f"| {pol} | {evals[pol]} | {st.mean(gains):.3f} | {st.median(gains):.3f} | {worse:.2f} |")
    lines.append("")
    lines.append("Mean gain by family (rows: policies):\n")
    lines.append("| Policy | " + " | ".join(families) + " |")
    lines.append("|---|" + "---|" * len(families))
    for pol, rows in choices.items():
        cells = []
        for fam in families:
            g = [gain(s, a) for s, a in rows if s["family"] == fam]
            cells.append(f"{st.mean(g):.2f}" if g else "–")
        lines.append(f"| {pol} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Fitted on the other families (β = constant multiplier; calibration log2 α ≈ a + b log2(|d|/|θ|)):\n")
    lines.append("| Held-out family | β | a | b | Steps |")
    lines.append("|---|---|---|---|---|")
    for fam, (beta, a, b) in fitted.items():
        lines.append(f"| {fam} | {beta:g} | {a:.2f} | {b:.2f} | {sum(s['family'] == fam for s in steps)} |")
    text = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"summary-{args.method}.md").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
