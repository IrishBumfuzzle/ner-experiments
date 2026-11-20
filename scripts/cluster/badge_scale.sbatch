#!/bin/bash
#SBATCH --job-name=badge-scale
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=10
#SBATCH --mem=30G
#SBATCH --time=4-00:00:00
#SBATCH --exclude=gnode066,gnode069
#SBATCH --output=/home2/%u/badge_scale_%j.log
# =============================================================================
# BADGE-vs-random-at-scale study jobs (design: docs/superpowers/specs/2026-10-16-badge-vs-random-at-scale-design.md).
# One job = one GPU + 10 CPUs; the QOS (4 GPUs / 40 CPUs / 125 GB) allows four of them at once, but not next to the
# 9B labelling servers (8 CPUs each): run labelling first, then these.
#
#  * spaCy backbone: training is CPU-bound, so one job runs several runs in parallel (one thread each); the GPU
#    only does the k-means++ picks (one worker at a time, under a lock). Host memory per worker, measured for a late
#    round: 2.9 GB, 4.8 GB while it holds its BADGE matrix (~2 GB of float32 pool embeddings). 8 workers overflowed
#    30 GB (jobs 27411/27412); use --workers 7 --embed-slots 2 (at most 2 workers hold a matrix at once, ~25 GB).
#  * transformer backbone: --workers 1 (roberta-base on the 2080 Ti: fp16, no bf16; the 8,064-d float16
#    embeddings of the pool need 7 GB on the GPU while picking).
#
# The command comes from STUDY_CMD (run from the repo bundle), e.g.
#   sbatch --export=ALL,STUDY_CMD="python experiments/badge_scale.py run --backbone spacy --batches 10000 \
#       --seeds 0 1 2 3 4 5 6 7 --workers 7 --embed-slots 2 --data-dir /home2/$USER/scale/labelled --out-dir /home2/$USER/scale/runs \
#       --cache-dir /ssd_scratch/$USER/scale_base" scripts/cluster/badge_scale.sbatch
# Resubmit the same line after a failure or the 4-day limit: finished runs are skipped, partial runs resume.
#
# Repo bundle: /home2/$USER/pipeline (code); labelled data + results on /home2/$USER/scale (small: the run JSONs are
# ~100 KB each); base models on node-local /ssd_scratch (a transformer base model is 500 MB per seed).
# Venv on /ssd_scratch, built once per node (torch cu124 wheels include sm_75).
# =============================================================================
REPO=/home2/$USER/pipeline
# venv-badge2: cupy pinned to 13.6.0. cupy 14.x toDlpack() capsules are rejected by torch 2.6
# ("from_dlpack received an invalid capsule" in thinc.util.xp2torch, i.e. every transformer backward pass);
# the old unpinned venv-badge is left alone for jobs still running from it.
VENV=/ssd_scratch/$USER/venv-badge2
export HF_HOME=/ssd_scratch/$USER/hf PIP_CACHE_DIR=/ssd_scratch/$USER/pip-cache
# A fresh node downloads ~3 GB of wheels over a slow link; one stalled read killed job 30435 (pip's default: 15 s, 5 retries).
export PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
mkdir -p /ssd_scratch/$USER
source /etc/profile >/dev/null 2>&1
module load u22/python/3.12.4 u22/cuda/12.4
set -eu   # only after /etc/profile + modules: they reference unset variables
# u22/python/3.12.4 prepends its site-packages (pip 24.0 only) to PYTHONPATH, which shadows the venv: a fresh venv's
# upgraded pip then imports the old pip._internal and every build fails (jobs 95448/95449, 20 Nov 2026).
unset PYTHONPATH
[ -n "${STUDY_CMD:-}" ] || { echo "FATAL: set STUDY_CMD (sbatch --export=ALL,STUDY_CMD=...)"; exit 64; }
# Two jobs on one node share $VENV: build it under a lock (the second job waits, then finds it complete).
exec 9>"$VENV.lock"
flock 9
venv_ok() { [ -x "$VENV/bin/python" ] && "$VENV/bin/python" -c "import spacy_transformers, torch, cupy, en_core_web_sm" 2>/dev/null; }
build_venv() {   # explicit `|| return 1`: set -e does not apply inside a function called from a condition
    rm -rf "$VENV"
    python3 -m venv "$VENV" || return 1
    "$VENV/bin/pip" install -q --upgrade pip || return 1
    "$VENV/bin/pip" install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124 || return 1
    "$VENV/bin/pip" install -q spacy==3.8.15 thinc==8.3.13 spacy-transformers==1.4.0 cupy-cuda12x==13.6.0 \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl || return 1
    "$VENV/bin/pip" install -q numpy pandas scikit-learn scipy matplotlib rich tqdm fastapi uvicorn pydantic || return 1
}
# pip's own retries do not outlast a network outage (DNS was down on ada ~09:45 22 Oct and killed job 30538's build):
# retry the whole build up to six times, 10 min apart (the 22 Oct outage lasted over 30 min).
for attempt in 1 2 3 4 5 6; do
    venv_ok && break
    build_venv && venv_ok && break
    echo "venv build failed (attempt $attempt of 6)"
    [ "$attempt" -lt 6 ] || { echo "FATAL: could not build $VENV"; exit 1; }
    sleep 600
done
flock -u 9
# The repo is used from the bundle via PYTHONPATH: `pip install -e` is not needed (and its flat layout is awkward).
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export BADGE_SCALE_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True   # less fragmentation next to the ~7 GB fp16 pool
"$VENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
# fail fast if the cupy -> torch GPU handoff (used by spacy-transformers' backward pass) is broken
"$VENV/bin/python" -c "import cupy; from thinc.util import xp2torch; assert float(xp2torch(cupy.ones(3)).sum()) == 3.0; print('cupy', cupy.__version__, 'xp2torch ok')"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
cd "$REPO"
source "$VENV/bin/activate"
# Optional base-model mirror: BASE_CACHE (the node-local --cache-dir) is seeded from BASE_MIRROR (on /home2) and
# copied back on exit, so a resubmitted job on another node does not retrain the base models (spaCy: ~4 MB and
# ~45 min each). Only finished models are copied (staging dirs and locks start with a dot).
if [ -n "${BASE_MIRROR:-}" ]; then
    : "${BASE_CACHE:?set BASE_CACHE to the --cache-dir of STUDY_CMD}"
    mkdir -p "$BASE_MIRROR" "$BASE_CACHE"
    rsync -a --ignore-existing --exclude='.*' "$BASE_MIRROR"/ "$BASE_CACHE"/
    trap 'rsync -a --ignore-existing --exclude=".*" "$BASE_CACHE"/ "$BASE_MIRROR"/' EXIT
fi
# Transformer runs use roberta-base from the node's HF cache, OFFLINE. Every retrain asked huggingface.co for the
# tokenizer config even with the model cached, and the 22 Oct DNS outage killed jobs 30534-30536 15+ h into their runs.
# The cache is tried offline first: online, transformers 4.53 also lists the repo tree and does not fall back to the
# cache when that call fails (job 34357 gave up on a node that had the model). Fetch online only when it is missing.
case "$STUDY_CMD" in *transformer*)
    LOAD="from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('roberta-base'); AutoModel.from_pretrained('roberta-base')"
    if HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -c "$LOAD" >/dev/null 2>&1; then
        echo "roberta-base: cached"
    else
        for attempt in 1 2 3 4 5 6; do
            python -c "$LOAD" && break
            [ "$attempt" -lt 6 ] || { echo "FATAL: could not fetch roberta-base"; exit 1; }
            sleep 600
        done
    fi
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ;;
esac
echo "== $(date) on $HOSTNAME: $STUDY_CMD"
eval "$STUDY_CMD"
echo "== done $(date)"
