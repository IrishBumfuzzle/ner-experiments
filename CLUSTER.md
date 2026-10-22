# Ada: what this project actually has

Measured on 2026-09-18 from the `ojas.k` account; updated 2026-10-09 (compute nodes can no longer reach ada, see below). These numbers, not generic
A100 assumptions, drive every budget decision in the repo.

| Fact | Value | Consequence |
|---|---|---|
| Account / QOS | `research` / `medium` | 4 GPUs, 40 CPUs, 125 GB RAM, **4-day walltime**, 8 queued jobs |
| Partition available | `u22` only | `ihub`, `plafnet2`, `rrc` need other accounts |
| GPU | **u22 is MIXED**: nodes with feature `2080ti` are RTX 2080 Ti (11 GB, compute **7.5**, Turing); nodes advertising **no feature are GTX 1080 Ti** (11 GB, compute **6.1**, Pascal) | **always submit `--constraint=2080ti`**; on 2080 Ti there is still **no bfloat16** — use fp16 + GradScaler, or fp32 |
| Node-local scratch | `/scratch`, 1.8 TB | where token shards and HF caches belong |
| **`/share1` is login-node-only** | not *mounted* on compute nodes. **Since Oct 2026 compute nodes can no longer `ssh`/`rsync` back to `ada` either** (key auth refused) | job StdOut and anything opened by path must be on `/home2`; large blobs live on `/share1` and are **pushed from the login node with `sbcast`** after the job starts (see "Moving files since Oct 2026") |
| `/share1/$USER` space | **103 GB used vs a 100 GB soft quota (106 GB hard; 6-day grace from 2026-10-09)** after adding the 6.7 GB 9B model; 3,000-inode quota | something must be freed (for example the unused 25 GB `curr-qwen3.8-q6_k_xl.gguf`; the owner's decision). Few large files, never many small ones |
| Node-local SSD | `/ssd_scratch`, 880 GB | staging target; persists on a node between jobs, so only the first job on a node pays the transfer |
| Compute-visible persistent | `/home2/$USER` (NFS), 30 GB quota, 25.7 GB used | **~5 GB free** — the binding storage constraint; `~/.cache` holds 5.3 GB of reclaimable pip/HF cache |
| Inode quota on `/share1` | 3,000 files | the built env is **47,361 files**, so it ships as a single tarball |
| `/share7`, `/cvit_contrib_packages` | NFS, compute-visible, **read-only** | not usable for output |
| Compute-node internet | yes (`huggingface.co` reachable) | stream/tokenise directly on the node |
| Python / CUDA | `module load u22/python/3.12.4 u22/cuda/12.4` | torch cu124 wheels include sm_75 |
| LLaDA-8B at `/share1/ishita/llada_model` | 15 GB, group-readable | was `rsync`ed from `ada` at job start; that no longer works from a compute node, use `sbcast` from the login node |
| Interactive `srun` | capped at 6 h | batch jobs get the full 4 days |

## The other trap: you will silently get a 1080 Ti

`sinfo -p u22` shows most nodes with `AVAIL_FEATURES=(null)`. Those are **GTX
1080 Ti**, compute capability 6.1. Nothing warns you: a job without
`--constraint=2080ti` schedules there happily and then either fails deep inside a
library or, worse, succeeds while producing numbers that are not comparable with
2080 Ti runs. Concretely on a 1080 Ti:

- **bitsandbytes NF4 4-bit does not work** — it needs compute >= 7.5.
- **No fp16 tensor cores** (needs >= 7.0), so the throughput budget is wrong by
  several times.


## The trap that costs a day

`sbatch` jobs whose `--output` path is on `/share1` fail instantly with
`Reason=JobLaunchFailure`, exit code 53, elapsed `00:00:00` and **no log file at
all** — because SLURM cannot create the log. There is nothing to read and nothing
to debug. If a job dies this way, check `scontrol show job <id> | grep StdOut`
and confirm the path is on `/home2`.

The distinction that matters: `/share1` is not *mounted* on compute nodes, so
nothing can `open()` it there. It used to be reachable by `ssh`/`rsync` from the
node (which is how `run-llama.sh` fetched its 25 GB model), but key auth from
compute nodes to `ada` has been refused since Oct 2026. So `/share1` is a fine
place to *store* large files; they reach a node only through `sbcast`.

## Consequences worth stating plainly

1. **bf16 is unavailable.** 

3. **A requeued job can land on a different node**, so `/ssd_scratch` is not
   durable.

## Found while serving the gold-annotation LLM (2026-09-26)

- **gnode066 / gnode069: CUDA init fails** (`ggml_cuda_init: failed to initialize
  CUDA: unknown error`) and llama.cpp then *silently runs on CPU* — always
  `--exclude=gnode066,gnode069` (both `run-llama.sh` and
  `scripts/llm_gold/serve_llm.sbatch` do).
- **The login node's python3 (3.6.8) aborts on any thread pool**
  (`libgcc_s.so.1 must be installed for pthread_cancel to work`). Run clients as
  a step inside the GPU job: `srun --jobid=<id> --overlap ...` (compute nodes
  have python3 3.10, or `module load u22/python/3.12.4`).
- `pkill -f <pattern>` / `pgrep -f` from a shell whose own command line contains the pattern
  kills (or matches) that shell, over `ssh ada '...'` or locally. Use a bracketed pattern
  (`pkill -f "run_ll[m].sh"`) or kill by PID.
- Qwen3.6-35B-A3B UD-Q4_K_XL lives at `/share1/ojas.k/qwen3.6-35b-a3b-q4_k_xl.gguf`
  (22.4 GB). On 4x 2080 Ti with 48 slots it does ~1.4 short NER requests/s;
  hybrid-recurrent arch means prefix-cache reuse depends on `-ub` (see the
  sbatch header). `-ub 16` is ~10x slower — don't.

## Moving files since Oct 2026 (compute nodes cannot reach ada)

Key auth from compute nodes back to `ada` is refused, so nothing can `ssh`/`rsync` out of a job.
Push from the **login node** after the job has started:

```bash
sbcast --jobid=<id> -f /share1/$USER/qwen3.5-9b-ud-q5_k_xl.gguf /ssd_scratch/$USER/qwen3.5-9b-ud-q5_k_xl.gguf
```

`scripts/llm_gold/serve_llm_sbcast.sbatch` (35B, 4 GPUs) and `serve_llm_1gpu.sbatch` (9B, 1 GPU)
wait up to 2 h for the file to arrive at its expected size before starting llama-server. Results
leave a node the same way they always did: write to `/home2` (NFS, compute-visible) and copy from
the login node.

## Sbatch and shell pitfalls (found Oct 2026)

- **Do not `set -u` before `source /etc/profile`.** The profile and the module scripts reference
  unset variables, so the job dies within about 1 s and leaves an **empty log**. Source the profile
  and `module load` first, then `set -eu` (as `scripts/cluster/*.sbatch` do).
- **`pkill -f` / `pgrep -f`**: see above; bracket the pattern or use PIDs.
- **HF metadata streams over HTTP/2 die mid-stream when fetched from the workstation**
  (`curl` exit 92). Filter big files on the `ada` login node instead (for example
  `<metadata jsonl> | subset_tools.py filter-meta`), then copy the small result.
- **QOS** is 4 GPUs and 40 CPUs in total across all jobs, so GPU servers and training compete.

## Jobs for the study (Oct 2026)

| Job | Script | Resources | Notes |
|---|---|---|---|
| Judge / synthetic / full-text gold LLM | `scripts/llm_gold/serve_llm_1gpu.sbatch` | 1x 2080 Ti, 8 CPUs, 32 GB, 24 h | Qwen3.5-9B UD-Q5_K_XL (6.74 GB), alias `qwen3.5-9b`; `PORT` env (`sbatch --export=ALL,PORT=8081 …`) for a second instance. Two instances run: Judge on `:8090`, annotation on `:8091` (ssh tunnels `ssh -N -L 8090:<node>:8080 ojas.k@ada`). Measured ~1.06 rec/s warm on titles |
| Title gold LLM (done) | `scripts/llm_gold/serve_llm.sbatch` / `serve_llm_sbcast.sbatch` | 4x 2080 Ti, 16 CPUs, 80 GB | Qwen3.6-35B-A3B; takes the whole QOS, so it is not run alongside the other jobs |
| Transformer NER | `scripts/cluster/train_transformer.sbatch` | 1x 2080 Ti, 8 CPUs, 32 GB, 12 h | torch 2.6.0 cu124 + spacy-transformers venv built on `/ssd_scratch` (reused on the same node); `TRF_ARGS` env passes runner args |
| CPU study sweeps | `scripts/cluster/study_cpu.sbatch` | 16 CPUs, 28 GB, 24 h | venv on `/ssd_scratch`; the command comes from the `STUDY_CMD` env, e.g. `sbatch --export=ALL,STUDY_CMD="python experiments/level2_samplers.py --tuned … --workers 14" scripts/cluster/study_cpu.sbatch` |

**Repo bundle for compute jobs:** `/home2/$USER/pipeline` (code, `data_processed/gold`, the start
models and `tuned.json`); the venvs are built per node on `/ssd_scratch`, so only the first job on a
node pays the install.

## Jobs for the BADGE-vs-random-at-scale study (Oct 2026)

Design: `docs/superpowers/specs/2026-10-16-badge-vs-random-at-scale-design.md`. The labelling and the training jobs
do not run side by side: the QOS is 4 GPUs / 40 CPUs / 125 GB in total.

| Job | Script | Resources | Notes |
|---|---|---|---|
| 9B labelling servers (x4) | `scripts/llm_gold/serve_llm_1gpu.sbatch` | 1x 2080 Ti, 8 CPUs, 32 GB each, `--time=2-00:00:00` | distinct `PORT` (8080-8083); the login node `sbcast`s the model to each (see "Moving files since Oct 2026") |
| 9B labelling client | `scripts/cluster/label_scale.sbatch` (run as an `srun --overlap` step, see below) | 2 CPUs, 6 GB, 4 days | stdlib only; `SERVERS="http://nodeA:8080 ..."`; resumable; exit 1 = some titles failed (re-submit), 2 = every server retired |
| BADGE / random study | `scripts/cluster/badge_scale.sbatch` | 1x 2080 Ti, 10 CPUs, 30 GB, 4 days | `STUDY_CMD` like `study_cpu.sbatch`; venv (torch cu124 + spacy-transformers) on `/ssd_scratch`; base models in `/ssd_scratch/$USER/scale_base`; labelled data and run JSONs on `/home2/$USER/scale` (about 300 MB + 100 KB per run: mind the 30 GB quota). Export `BASE_MIRROR=/home2/$USER/scale/base_mirror,BASE_CACHE=<the --cache-dir>` to keep spaCy base models across nodes. spaCy grid: `--workers 7 --embed-slots 2` (8 workers overflowed 30 GB, jobs 27411/27412) |

**Network outages (22 Oct 2026, ~09:45 IST, DNS down on the compute nodes).** They kill anything that touches the internet mid-job: two transformer runs 15 h in (spacy-transformers asks huggingface.co for roberta-base's tokenizer config at every retrain, cached or not) and a venv build. `badge_scale.sbatch` now loads roberta-base from the node's HF cache with `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` (online first does NOT work during an outage: transformers 4.53 also lists the repo tree and does not fall back to the cache), fetches it online only when the cache lacks it (6 tries, 10 min apart), runs offline, and retries the whole venv build 6 times 10 min apart. The outage lasted beyond 10:20. Nodes with venv-badge2 + roberta-base cached: gnode043, 048 (and 049 for the model). Runs are resumable: resubmit the same command.

**Editing an sbatch script does not touch submitted jobs (20 Oct 2026).** Slurm stores a copy of the script at `sbatch` time, so PENDING jobs keep the old version: cancel and resubmit them to pick up a fix. `badge_scale.sbatch` sets `PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10` since a stalled wheel download on a fresh node killed job 30435 after 44 min of venv building.

**Reading a job's memory (20 Oct 2026).** `sstat`/`sacct` MaxRSS sums the RSS of every process in the step, so shared
library pages (torch, cupy) count once per worker: job 29532 showed 28.9 GB of its 30 GB while its processes held 17.5 GB.
The limit is enforced by the job's cgroup (v2), which also counts reclaimable page cache. The real numbers:

```bash
srun --jobid=<id> --overlap -n1 bash -c 'cd /sys/fs/cgroup/system.slice/slurmstepd.scope; for d in */; do
  [ -f $d/memory.max ] && echo $d max=$(cat $d/memory.max) cur=$(cat $d/memory.current) $(grep -E "^anon " $d/memory.stat) $(grep oom_kill $d/memory.events); done'
```

(the job's directory is the one whose `memory.max` equals its `--mem`; `anon` is what can get it killed.)

**CPU-cap trap (found 17 Oct 2026, cost 8 idle GPU-hours).** Four 9B servers at `--mem=24G` (32G would breach the
125 GB cap) are each raised from 8 to **10 CPUs** by Slurm's memory-per-CPU rule, which uses all 40 CPUs of the QOS.
A separately submitted client then pends forever with `Reason=QOSMaxCpuPerUserLimit`. Run the client as a step inside
one server job instead; `--overlap` shares that job's CPUs. From the login node, detached:

```bash
cd /home2/$USER/pipeline && SERVERS="http://gnodeA:8080 ..." EXTRA="--max-tokens 1536" \
  setsid nohup srun --jobid=<server job> --overlap -n1 -c1 --export=ALL bash scripts/cluster/label_scale.sbatch \
  > /home2/$USER/label_scale_full.log 2>&1 < /dev/null &
```

Check any new job really started (`squeue`, `Reason`) instead of assuming it did.
