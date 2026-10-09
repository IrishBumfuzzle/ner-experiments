#!/bin/bash
#SBATCH --job-name=study-llm-1gpu
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --exclude=gnode066,gnode069   # CUDA init fails on these ("unknown error")
#SBATCH --output=/home2/%u/study_llm_1gpu_%j.log

# =============================================================================
# 1-GPU llama.cpp server for the LLM Judge, synthetic data and Phase-4 gold
# (Oct 2026). Replaces the 4-GPU Qwen3.6-35B-A3B server so the other 3 GPUs of
# the account's 4-GPU QOS are free for training jobs.
#
# Model: Qwen3.5-9B UD-Q5_K_XL (6.74 GB, same hybrid Gated-DeltaNet family as
# Qwen3.6, so the same chat template / reasoning-off / checkpoint flags apply).
# It is a DIFFERENT model from the one that labelled data_processed/gold, which
# is what the Judge needs (no shared blind spots with the gold annotator).
#
#  * 11 GB 2080 Ti: 6.7 GB weights + KV (q8, attention layers only) + recurrent
#    state checkpoints; PARALLEL slots x CTX tokens, 2 checkpoints per slot.
#  * Compute nodes cannot ssh back to ada, so the login node pushes the model:
#      sbcast --jobid=<id> -f /share1/$USER/qwen3.5-9b-ud-q5_k_xl.gguf \
#             /ssd_scratch/$USER/qwen3.5-9b-ud-q5_k_xl.gguf
#  * Tunnel: ssh -N -L 8090:<node>:8080 ojas.k@ada ; alias "qwen3.5-9b".
# =============================================================================

USER="${USER:-$(whoami)}"
SRC_MODEL="/share1/$USER/qwen3.5-9b-ud-q5_k_xl.gguf"
GGUF_PATH="/ssd_scratch/$USER/qwen3.5-9b-ud-q5_k_xl.gguf"
EXPECTED_SIZE=6743680224
SIF="/home2/$USER/llama_server/llama-cpp-cuda.sif"
PARALLEL="${PARALLEL:-12}"
CTX="${CTX:-6144}"
PORT="${PORT:-8080}"   # second instance on the same node: sbatch --export=ALL,PORT=8081
UBATCH="${UBATCH:-256}"

mkdir -p "/ssd_scratch/$USER/"
source /etc/profile >/dev/null 2>&1
module load u22/singularity-ce

# Compute nodes can no longer ssh back to ada (key auth refused since Oct 2026),
# so the login node pushes the model in with sbcast after the job starts:
#   sbcast --jobid=$SLURM_JOB_ID -f $SRC_MODEL $GGUF_PATH
# Here we just wait (up to 2 h) for the file to arrive at full size.
for i in $(seq 1 240); do
    HAVE_SIZE=$(stat -c %s "$GGUF_PATH" 2>/dev/null || echo 0)
    [ "$HAVE_SIZE" = "$EXPECTED_SIZE" ] && break
    [ $((i % 10)) = 1 ] && echo "waiting for model on $HOSTNAME (have=$HAVE_SIZE want=$EXPECTED_SIZE)"
    sleep 30
done
[ "$HAVE_SIZE" = "$EXPECTED_SIZE" ] || { echo "FATAL: model never arrived"; exit 1; }
echo "Model ready. Starting llama-server on $HOSTNAME:$PORT (job $SLURM_JOB_ID, parallel=$PARALLEL)"

singularity exec --nv -B /ssd_scratch:/ssd_scratch -B "/home2/$USER:/home2/$USER" "$SIF" bash -c \
'export LD_LIBRARY_PATH=/app:/usr/local/lib:/usr/local/lib64:$LD_LIBRARY_PATH && \
 /app/llama-server \
 -m '"$GGUF_PATH"' \
 --alias qwen3.5-9b \
 --host 0.0.0.0 --port '"$PORT"' \
 --n-gpu-layers 999 \
 -fa on \
 -ctk q8_0 -ctv q8_0 \
 --parallel '"$PARALLEL"' \
 --ctx-size '"$((PARALLEL * CTX))"' \
 -b 4096 -ub '"$UBATCH"' \
 --reasoning off \
 --checkpoint-every-n-tokens 512 \
 --ctx-checkpoints 2 \
 --no-mmproj \
 --fit off \
 --metrics'
