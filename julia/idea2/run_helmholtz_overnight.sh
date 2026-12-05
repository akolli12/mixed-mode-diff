#!/usr/bin/env bash
# Helmholtz 3-mode comparison (step 18), one run at a time, unattended.
#
# Runs ours / score_only / llm_only with Sonnet 5.5 on helmholtz_inclusions, round by round
# (r1 of all three modes, then r2, then r3), then rescores every finished run's best program
# alone on the test split (helmholtz_baselines.jl), so timed costs are not distorted.
#
# Run from the repo root, with the Mac kept awake (plugged in; caffeinate stops sleep):
#   caffeinate -is bash julia/idea2/run_helmholtz_overnight.sh 2>&1 | tee -a results/idea2/helmholtz-overnight.log
#
# Settings by environment variable (defaults in brackets):
#   ROUNDS ["1 2 3"]   repeats to run, e.g. ROUNDS="1" for one round only
#   CALLS  [15]        LLM calls per run
#   MODES  ["ours score_only llm_only"]
#   SEED   [the default Helmholtz seed]  starting program, a file in julia/idea2/seeds/
#   RUNTAG [""]  added to the run names (helmholtz-inclusions-<mode>-sonnet<RUNTAG>-r<n>) and to
#                the rescoring table, so runs from another seed are kept apart. Step 18b:
#   SEED=precond_helmholtz_best_ours_r2.jl RUNTAG=-fromr2 ROUNDS="1" caffeinate -is bash julia/idea2/run_helmholtz_overnight.sh
# Resuming: a finished run (its test.json exists) is skipped, so rerunning the same command
# continues where it stopped. A run that was interrupted (folder without test.json) is moved
# aside to <name>-incomplete-<time> and started again; its calls are not reused.
# Each run: ~2-2.5 h (5-8 min per call + ~15 min test scoring), ~$1.2 for 15 calls.
# One round (3 runs) ~7 h; all three rounds ~20 h.

cd "$(dirname "$0")/../.."
export PATH="$HOME/.juliaup/bin:$PATH"
export JULIAUP_CHANNEL=1.11
export OPENBLAS_NUM_THREADS=1
PY=python/.venv/bin/python
ROUNDS=${ROUNDS:-"1 2 3"}
CALLS=${CALLS:-15}
MODES=${MODES:-"ours score_only llm_only"}
SEED=${SEED:-}
RUNTAG=${RUNTAG:-}
SEEDARG=()
[ -n "$SEED" ] && SEEDARG=(--seed "$SEED")
MODEL="prime:anthropic/claude-sonnet-5.5@medium"

stamp() { date "+%Y-%m-%d %H:%M:%S"; }
echo "[$(stamp)] start: rounds $ROUNDS, modes $MODES, $CALLS calls per run, seed ${SEED:-default}, tag ${RUNTAG:-none}"

for r in $ROUNDS; do
    for mode in $MODES; do
        name="helmholtz-inclusions-$mode-sonnet$RUNTAG-r$r"
        dir="results/idea2/$name"
        if [ -f "$dir/test.json" ]; then
            echo "[$(stamp)] skip $name (finished)"
            continue
        fi
        if [ -e "$dir" ]; then
            mv "$dir" "$dir-incomplete-$(date +%Y%m%d-%H%M%S)"
            echo "[$(stamp)] moved an interrupted $name aside"
        fi
        echo "[$(stamp)] start $name"
        $PY python/idea2/search.py --family helmholtz_inclusions --mode "$mode" --model "$MODEL" \
            --iterations "$CALLS" --m 20 --levels 2,4,8,16 --maxit 1000 --timeout 1500 --explore \
            "${SEEDARG[@]}" --name "$name" > "results/idea2/$name.log" 2>&1
        status=$?
        echo "[$(stamp)] end $name (exit $status); last lines:"
        tail -n 4 "results/idea2/$name.log"
    done
done

# Rescore every finished run alone on the test split, next to the baselines.
done_dirs=$(for d in results/idea2/helmholtz-inclusions-*-sonnet$RUNTAG-r*; do
                [ -f "$d/test.json" ] && echo "$d"; done)
if [ -n "$done_dirs" ]; then
    echo "[$(stamp)] rescoring: $(echo $done_dirs | wc -w | tr -d ' ') runs"
    start_dirs="results/idea2/helmholtz-inclusions-seed-tuned"
    [ -n "$RUNTAG" ] && start_dirs="$start_dirs results/idea2/helmholtz-inclusions-ours-sonnet-r2"   # the strong seed's own run
    TAG=-runs$RUNTAG julia --project=julia julia/idea2/helmholtz_baselines.jl inclusions \
        $start_dirs $done_dirs
fi
echo "[$(stamp)] all done. Table: results/idea2/baselines-work/helmholtz_inclusions-runs$RUNTAG.md"
