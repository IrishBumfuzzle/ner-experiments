#!/bin/bash
#SBATCH --job-name=study-cpu
#SBATCH --partition=u22
#SBATCH --cpus-per-task=16
#SBATCH --mem=28G
#SBATCH --time=24:00:00
#SBATCH --output=/home2/%u/study_cpu_%j.log
# CPU-only study sweeps (Level 2 / Level 3 simulated Judge) on a compute node.
# Repo bundle: /home2/$USER/pipeline (code + data_processed/gold + start models + tuned.json).
# The venv is built on node-local SSD. Pass the runner command via STUDY_CMD, e.g.
#   sbatch --export=ALL,STUDY_CMD="python experiments/level2_samplers.py --tuned ... --workers 14" study_cpu.sbatch
REPO=/home2/$USER/pipeline
VENV=/ssd_scratch/$USER/venv-cpu
mkdir -p /ssd_scratch/$USER
source /etc/profile >/dev/null 2>&1
module load u22/python/3.12.4
set -eu
# The repo is used from the bundle via PYTHONPATH (`pip install -e` fails on its flat layout).
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
if [ ! -x "$VENV/bin/python" ] || ! "$VENV/bin/python" -c "import spacy, sklearn, en_core_web_sm" 2>/dev/null; then
    python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q spacy==3.8.15 thinc==8.3.13 numpy==2.5.2 pandas scikit-learn==1.9.0 scipy rich tqdm fastapi uvicorn pydantic \
        https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
fi
cd "$REPO"
source "$VENV/bin/activate"
echo "== $(date) on $HOSTNAME: $STUDY_CMD"
eval "$STUDY_CMD"
echo "== done $(date)"
