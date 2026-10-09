#!/bin/bash
#SBATCH --job-name=study-llm
#SBATCH --partition=u22
#SBATCH --gres=gpu:4
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=16
#SBATCH --mem=80G
#SBATCH --time=24:00:00
#SBATCH --exclude=gnode066,gnode069   # CUDA init fails on these ("unknown error")
#SBATCH --output=/home2/%u/study_llm_%j.log

# =============================================================================
# llama.cpp server for LLM gold annotation (scripts/llm_gold/annotate.py).
#
# Model: Qwen3.6-35B-A3B UD-Q4_K_XL (22.4 GB, MoE, 3B active params). Chosen over
# the 27B dense Qwen3.8 used by ~/run-llama.sh because per-token cost is ~1/9th;
# annotation is short-prompt / short-output / many-requests, so throughput
# (parallel slots) matters, not long context.
#
#  * 22.4 GB does not fit 2x 11 GB with any KV, so one instance spans 4 GPUs
#    (default layer split) and serves many slots batched together.
#  * --parallel 48 x 4096 ctx per slot: prompt is ~2.5K tokens (guidelines +
#    few-shot, identical prefix -> cached per slot), output < 400 tokens.
#  * Reasoning off: NER on titles does not need it and it costs 10x tokens.
#  * qwen35moe is hybrid (Gated DeltaNet + attention): its recurrent state can
#    only be rewound to a saved checkpoint (62.8 MiB each), and by default one
#    lands ~1K tokens before the prompt end, so every request re-prefilled ~1K
#    tokens of the shared prefix. Checkpoints are taken at ubatch boundaries
#    (the last one at prompt_len - ubatch), so -ub 256 puts one just before the
#    per-title user message and only ~256 tokens are re-prefilled per request
#    (measured: -ub 1024 re-prefilled ~1030 of ~2500 tokens -> 0.95 rec/s).
#  * Uses the GGUF's embedded chat template (NOT the qwen3.8 template file).
#
# Logs MUST be on /home2 (see CLUSTER.md: /share1 --output => exit 53, no log).
# Reach it from a workstation with:
#   ssh -N -L 8090:<node>:8080 ojas.k@ada     (node from `squeue -u $USER`)
# =============================================================================

USER="${USER:-$(whoami)}"
SRC_MODEL="/share1/$USER/qwen3.6-35b-a3b-q4_k_xl.gguf"
GGUF_PATH="/ssd_scratch/$USER/qwen3.6-35b-a3b-q4_k_xl.gguf"
EXPECTED_SIZE=22360456160
SIF="/home2/$USER/llama_server/llama-cpp-cuda.sif"
PARALLEL="${PARALLEL:-48}"
UBATCH="${UBATCH:-256}"

mkdir -p "/ssd_scratch/$USER/"
source /etc/profile >/dev/null 2>&1
module load u22/singularity-ce

# Compute nodes can no longer ssh back to ada (key auth refused since Oct 2026),
# so the login node pushes the model in with sbcast after the job starts:
#   sbcast --jobid=$SLURM_JOB_ID /share1/$USER/qwen3.6-35b-a3b-q4_k_xl.gguf $GGUF_PATH
# Here we just wait (up to 2 h) for the file to arrive at full size.
for i in $(seq 1 240); do
    HAVE_SIZE=$(stat -c %s "$GGUF_PATH" 2>/dev/null || echo 0)
    [ "$HAVE_SIZE" = "$EXPECTED_SIZE" ] && break
    [ $((i % 10)) = 1 ] && echo "waiting for model on $HOSTNAME (have=$HAVE_SIZE want=$EXPECTED_SIZE)"
    sleep 30
done
[ "$HAVE_SIZE" = "$EXPECTED_SIZE" ] || { echo "FATAL: model never arrived"; exit 1; }
echo "Model ready. Starting llama-server on $HOSTNAME:8080 (job $SLURM_JOB_ID, parallel=$PARALLEL)"

singularity exec --nv -B /ssd_scratch:/ssd_scratch -B "/home2/$USER:/home2/$USER" "$SIF" bash -c \
'export LD_LIBRARY_PATH=/app:/usr/local/lib:/usr/local/lib64:$LD_LIBRARY_PATH && \
 /app/llama-server \
 -m '"$GGUF_PATH"' \
 --alias qwen3.6-35b-a3b \
 --host 0.0.0.0 --port 8080 \
 --n-gpu-layers 999 \
 -fa on \
 -ctk q8_0 -ctv q8_0 \
 --parallel '"$PARALLEL"' \
 --ctx-size '"$((PARALLEL * 4096))"' \
 -b 4096 -ub '"$UBATCH"' \
 --reasoning off \
 --checkpoint-every-n-tokens 512 \
 --ctx-checkpoints 8 \
 --no-mmproj \
 --fit off \
 --metrics'
