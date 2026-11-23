"""Score finished Idea 2 runs again on their test instances with the current harness, without
calling any LLM. Use it after a change to the score (e.g. when prepare and setup started to
count as work) so that runs made before and after the change can be compared on the test
split. Each run's best and starting program, with the θ it used, are scored as `search.py`
does at the end of a run; the result goes to <run>/test_rescored.json, next to the original
test.json (which is left alone). Runs with the same family and N share one Julia process.

    python/.venv/bin/python python/idea2/rescore.py results/idea2/channels64-precond-*

Note that the search itself (which program became the best) still used the score of its
time; only the test numbers are recomputed.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import JuliaWorker  # noqa: E402


def main():
    runs = [Path(p) for p in sys.argv[1:] if (Path(p) / "test.json").exists()]
    if not runs:
        sys.exit("usage: rescore.py RUN_DIR [RUN_DIR ...]  (folders with candidates.jsonl and test.json)")
    groups = {}
    for run in runs:
        cfg = json.loads((run / "config.json").read_text())
        groups.setdefault((cfg["family"], cfg["N"]), []).append((run, cfg))
    for (family, N), items in groups.items():
        cfg0 = items[0][1]
        julia = JuliaWorker({"cmd": "setup", "family": family, "N": N, "train": cfg0["train"][:1],
                             "val": cfg0["val"][:1], "levels": "every_other", "m": cfg0["m"],
                             "maxit": cfg0["maxit"]})
        for run, cfg in items:
            rows = {}
            for line in (run / "candidates.jsonl").open():
                r = json.loads(line)
                rows[r["iteration"]] = r
            old = json.loads((run / "test.json").read_text())
            out = {}
            for label in ("best", "start"):
                prog = rows[old[label]["iteration"]]
                r = julia.call({"cmd": "test", "code": prog["code"], "frame": cfg["frame"],
                                "theta": old[label]["theta"], "instances": cfg["test"], "maxit": cfg["maxit"]},
                               timeout=3600)
                out[label] = {"iteration": old[label]["iteration"], "theta": old[label]["theta"], **r}
            (run / "test_rescored.json").write_text(json.dumps(out, indent=2))
            b, s = out["best"], out["start"]
            if b.get("ok") and s.get("ok"):
                print(f"{run.name}: test score {s['score']:.3f} -> {b['score']:.3f} (was {old['start']['score']:.3f} -> "
                      f"{old['best']['score']:.3f}); best: prepare {b['prepare_cost']:.0f} + setup {b['setup_cost']:.0f} "
                      f"matvecs, {1 + b['cost_per_iteration']:.1f} per iteration", flush=True)
            else:
                print(f"{run.name}: failed: {b if not b.get('ok') else s}", flush=True)
        julia.close()


if __name__ == "__main__":
    main()
