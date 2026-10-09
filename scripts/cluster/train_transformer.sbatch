#!/bin/bash
#SBATCH --job-name=ner-trf
#SBATCH --partition=u22
#SBATCH --gres=gpu:1
#SBATCH --constraint=2080ti
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --exclude=gnode066,gnode069
#SBATCH --output=/home2/%u/ner_trf_%j.log
# Transformer-backbone NER (roberta-base + ner) on one 2080 Ti.
# The repo bundle lives at /home2/$USER/pipeline (code + data_processed/gold + models/ner_gold);
# the venv is built on node-local SSD (reused if the job lands on the same node again).
# 2080 Ti = compute 7.5: fp16 mixed precision OK, no bf16. torch cu124 wheels include sm_75.
REPO=/home2/$USER/pipeline
VENV=/ssd_scratch/$USER/venv-trf
export HF_HOME=/ssd_scratch/$USER/hf PIP_CACHE_DIR=/ssd_scratch/$USER/pip-cache
mkdir -p /ssd_scratch/$USER
source /etc/profile >/dev/null 2>&1
module load u22/python/3.12.4 u22/cuda/12.4
set -eu   # only after /etc/profile + modules: they reference unset variables
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import spacy_transformers, torch" 2>/dev/null; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
    "$VENV/bin/pip" install -q spacy==3.8.15 thinc==8.3.13 "spacy-transformers>=1.3" cupy-cuda12x \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
    "$VENV/bin/pip" install -q numpy pandas scikit-learn scipy rich tqdm fastapi uvicorn pydantic
fi
# The repo is used from the bundle via PYTHONPATH: `pip install -e` fails on the bundle's
# flat layout (models/, data_processed/ next to the package).
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
"$VENV/bin/python" -c "import torch; from importlib.metadata import version as v; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0), *[(p, v(p)) for p in ('spacy', 'spacy-transformers', 'transformers', 'cupy-cuda12x')])"
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
cd "$REPO"
echo "== full $(date)"
"$VENV/bin/python" experiments/train_transformer.py full ${TRF_ARGS:-}
echo "== lowlabel $(date)"
"$VENV/bin/python" experiments/train_transformer.py lowlabel --n 400 --seeds 0 1 2 ${TRF_ARGS:-}
echo "== done $(date)"
