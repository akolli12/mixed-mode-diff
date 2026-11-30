"""Try a new LLM on the Idea 2 pipeline before using it in a run: a tiny call (does the API
answer at all?), then one real search step (the system and user prompt of an `ours` run, with
the tuned starting program and its gradient report as the parent), then (unless
--no-evaluate) that program compiled, tuned and scored by the Julia harness exactly as in
search.py. Prints time, tokens and cost per call, and saves each reply to
results/idea2/model-tests/.

    python/.venv/bin/python python/idea2/test_model.py --model prime:google/gemini-4-carbon:medium
    python/.venv/bin/python python/idea2/test_model.py --model prime:google/gemini-4-carbon:medium \\
        prime:anthropic/claude-sonnet-5.5:medium --frame precond

The parent program and its evaluation come from an existing run (--parent-run, iteration 0),
so no Julia is needed to build the prompt. Costs a few cents to about a dollar per model,
depending on how much it writes.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "idea1"))
from llm import cost_of, get_engine  # noqa: E402
from prompts import system_prompt, user_prompt  # noqa: E402
from search import REPO_ROOT, JuliaWorker, extract_code  # noqa: E402

DEFAULT_PARENT = {"precond": "results/idea2/channels64-precond-ours-r1",
                  "solver": "results/idea2/channels64-solver-ours-r1"}


def timed_call(engine, user, system):
    calls0, pin0, pout0 = engine.calls, engine.prompt_tokens, engine.completion_tokens
    t0 = time.time()
    try:
        reply, err = engine.lite_llm_generate(user, system_prompt=system), None
    except Exception as e:  # noqa: BLE001 - report any API error
        reply, err = None, f"{type(e).__name__}: {str(e)[:500]}"
    pin, pout = engine.prompt_tokens - pin0, engine.completion_tokens - pout0
    return reply, err, time.time() - t0, pin, pout


def money(spec, pin, pout):
    c = cost_of(spec, pin, pout)
    return f"${c:.3f}" if c is not None else "price unknown (add it to PRICES in python/idea1/llm.py)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, help="model specs, e.g. prime:google/gemini-4-carbon:medium")
    ap.add_argument("--frame", choices=("precond", "solver"), default="precond")
    ap.add_argument("--parent-run", help="run folder whose starting program (with its evaluation) is the parent")
    ap.add_argument("--no-evaluate", action="store_true", help="skip compiling and scoring the program in Julia")
    args = ap.parse_args()

    parent_dir = REPO_ROOT / (args.parent_run or DEFAULT_PARENT[args.frame])
    cfg = json.loads((parent_dir / "config.json").read_text())
    row0 = json.loads((parent_dir / "candidates.jsonl").open().readline())
    parent = {"iteration": 0, "code": row0["code"], "eval": row0["eval"]}
    levels = sorted(float(k) for k in parent["eval"]["val"]["median_iterations_by_contrast"])
    system = system_prompt("ours", args.frame, cfg["family"], cfg["N"], levels)
    user = user_prompt("ours", parent, levels)
    print(f"Parent: starting program of {parent_dir.name} (validation score {parent['eval']['val']['score']:.3f}); "
          f"prompt {len(system) + len(user)} characters.\n", flush=True)

    out_dir = REPO_ROOT / "results" / "idea2" / "model-tests"
    out_dir.mkdir(parents=True, exist_ok=True)
    julia = None
    for spec in args.model:
        print(f"=== {spec}", flush=True)
        engine = get_engine(spec)
        reply, err, secs, pin, pout = timed_call(engine, "Reply with the single word OK.", "You are a helpful assistant.")
        if err:
            print(f"  tiny call FAILED after {secs:.0f} s: {err}\n", flush=True)
            continue
        print(f"  tiny call: {secs:.1f} s, {pin} in / {pout} out tokens, {money(spec, pin, pout)}; reply {reply.strip()[:40]!r}",
              flush=True)

        reply, err, secs, pin, pout = timed_call(engine, user, system)
        if err:
            print(f"  search step FAILED after {secs:.0f} s: {err}\n", flush=True)
            continue
        code, n_blocks = extract_code(reply)
        name = re.sub(r"[^A-Za-z0-9.-]+", "_", spec)
        (out_dir / f"{name}-{args.frame}.md").write_text(reply)
        print(f"  search step: {secs:.0f} s, {pin} in / {pout} out tokens, {money(spec, pin, pout)}; "
              f"{len(reply)} characters, {n_blocks} julia block(s), "
              f"{'a complete program' if code else 'NO complete program'}", flush=True)
        idea = reply.split("```")[0].strip().replace("\n", " ")
        print(f"  idea: {idea[:400]}", flush=True)
        if code is None or args.no_evaluate:
            print(flush=True)
            continue
        if julia is None:
            print("  starting Julia ...", flush=True)
            julia = JuliaWorker({"cmd": "setup", "family": cfg["family"], "N": cfg["N"], "train": cfg["train"],
                                 "val": cfg["val"], "levels": cfg["levels"], "m": cfg["m"], "maxit": cfg["maxit"]})
        ev = julia.call({"cmd": "evaluate", "code": code, "frame": args.frame, "tune": True,
                         "tune_steps": cfg["tune_steps"]}, timeout=cfg["timeout"])
        if ev.get("ok"):
            v = ev["val"]
            print(f"  evaluated: validation score {v['score']:.3f} (parent {parent['eval']['val']['score']:.3f}); "
                  f"cost {1 + v['cost_per_iteration']:.1f} matvecs per iteration, prepare + setup "
                  f"{v['prepare_cost'] + v['setup_cost']:.0f}; median iterations "
                  f"{ {k: round(x) for k, x in v['median_iterations_by_contrast'].items()} }\n", flush=True)
        else:
            print(f"  evaluation failed while {ev.get('stage')}: {str(ev.get('error'))[:500]}\n", flush=True)
    if julia is not None:
        julia.close()
    print(f"Replies saved in {out_dir.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
