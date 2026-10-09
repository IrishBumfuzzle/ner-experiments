#!/bin/bash
# Run both annotation passes against the gold-llm server job. Runs as a step
# INSIDE the server job (the ada login node's python3 3.6 aborts creating the
# thread pool: "libgcc_s.so.1 must be installed for pthread_cancel to work"):
#
#   nohup srun --jobid=<jobid> --overlap ~/gold_annot/run_passes.sh \
#       > ~/gold_annot/run_passes.log 2>&1 < /dev/null &
#
# Resumable: re-running skips records already written for each pass.
set -u
DIR="$(cd "$(dirname "$0")" && pwd)"
INPUT="${INPUT:-$DIR/gold_inputs_evalfirst.jsonl}"   # test, dev, then train
WORKERS="${WORKERS:-48}"

SERVER="${SERVER:-http://localhost:8080}"
until curl -sf "$SERVER/health" >/dev/null; do echo "waiting for $SERVER"; sleep 15; done

for PASS in a b; do
    echo "=== pass $PASS  $(date)"
    python3 "$DIR/annotate.py" --input "$INPUT" --output "$DIR/raw_pass_$PASS.jsonl" \
        --server "$SERVER" --pass-name "$PASS" --workers "$WORKERS"
    # one retry sweep for transient failures (errors are not marked done)
    python3 "$DIR/annotate.py" --input "$INPUT" --output "$DIR/raw_pass_$PASS.jsonl" \
        --server "$SERVER" --pass-name "$PASS" --workers "$WORKERS"
done
echo "=== done $(date)"
