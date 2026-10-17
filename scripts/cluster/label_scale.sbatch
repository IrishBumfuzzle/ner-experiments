#!/bin/bash
#SBATCH --job-name=label-scale
#SBATCH --partition=u22
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=4-00:00:00
#SBATCH --output=/home2/%u/label_scale_%j.log
# =============================================================================
# CLIENT of the large-scale 9B labelling run (BADGE-vs-random-at-scale study).
# It drives N already-running 1-GPU Qwen3.5-9B llama.cpp servers
# (scripts/llm_gold/serve_llm_1gpu.sbatch) with scripts/llm_gold/label_at_scale.py.
#
# CPU budget: 4 servers x 8 CPUs + this client (2) = 34 of the 40-CPU cap.
# stdlib-only Python (the login node's python3 cannot run thread pools, so this
# runs as a normal batch job on a compute node, never on the login node).
#
#   # 1. four servers on four GPUs, distinct ports (each needs its model sbcast, see CLUSTER.md):
#   for P in 8080 8081 8082 8083; do
#       sbatch --time=2-00:00:00 --export=ALL,PORT=$P scripts/llm_gold/serve_llm_1gpu.sbatch
#   done
#   squeue -u $USER -n study-llm-1gpu -o "%i %N"            # job id + node of each
#   sbcast --jobid=<id> -f /share1/$USER/qwen3.5-9b-ud-q5_k_xl.gguf /ssd_scratch/$USER/qwen3.5-9b-ud-q5_k_xl.gguf
#
#   # 2. the client (re-submit the same line to resume; finished titles are skipped).
#   #    With 4 servers at --mem=24G Slurm gives each 10 CPUs = the whole 40-CPU QOS, so a separate
#   #    client job pends forever (QOSMaxCpuPerUserLimit): run this script as an
#   #    `srun --jobid=<server job> --overlap` step instead (CLUSTER.md, "CPU-cap trap").
#   sbatch --export=ALL,SERVERS="http://gnodeA:8080 http://gnodeB:8081 http://gnodeC:8082 http://gnodeD:8083" \
#          scripts/cluster/label_scale.sbatch
#
# Environment: SERVERS (required), INPUT, OUTPUT (default under /home2/$USER/scale), WORKERS (per server, 12 =
# the servers' --parallel), EXTRA (more label_at_scale.py args, e.g. "--limit 500").
# Annotator check (500 gold_test titles): INPUT=.../annotator_check/inputs.jsonl OUTPUT=.../annotator_check/labels.jsonl
# Exit code: 0 all titles labelled, 1 some failed (re-submit retries them), 2 aborted (every server retired).
# =============================================================================
REPO=/home2/$USER/pipeline
DATA=${DATA_DIR:-/home2/$USER/scale}
INPUT=${INPUT:-$DATA/label_inputs.jsonl}
OUTPUT=${OUTPUT:-$DATA/labels.jsonl}
WORKERS=${WORKERS:-12}
source /etc/profile >/dev/null 2>&1
module load u22/python/3.12.4
set -eu   # only after /etc/profile + modules: they reference unset variables
[ -n "${SERVERS:-}" ] || { echo "FATAL: set SERVERS=\"http://host:port ...\" (sbatch --export=ALL,SERVERS=...)"; exit 64; }
echo "== $(date) on $HOSTNAME: input=$INPUT output=$OUTPUT servers=$SERVERS"
# wait up to 2 h for every server's /health (the model arrives by sbcast after the job starts)
for S in $SERVERS; do
    for i in $(seq 1 240); do
        curl -sf "$S/health" >/dev/null 2>&1 && break
        [ $((i % 10)) = 1 ] && echo "waiting for $S"
        sleep 30
    done
    curl -sf "$S/health" >/dev/null 2>&1 || { echo "FATAL: $S never became healthy"; exit 65; }
done
mkdir -p "$(dirname "$OUTPUT")"
set +e
python3 "$REPO/scripts/llm_gold/label_at_scale.py" --input "$INPUT" --output "$OUTPUT" --servers $SERVERS \
    --workers-per-server "$WORKERS" ${EXTRA:-}
CODE=$?
echo "== label_at_scale exit $CODE at $(date)"
exit $CODE
