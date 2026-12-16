# Kavier

Simulating performance, sustainability, and efficiency of LLM Ecosystems under inference and training.

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Documentation](https://img.shields.io/badge/docs-main-green.svg)](docs/content/index.md)
[![CI](https://github.com/atlarge-research/kavier/actions/workflows/ci.yml/badge.svg)](https://github.com/atlarge-research/kavier/actions/workflows/ci.yml)

---

This repository is the home of Kavier, the first scientific instrument for
predicting performance, sustainability, and efficiency of LLM ecosystems under
inference and training.

Kavier helps operators, researchers, and engineers predict:
* **Performance** — inference latencies, training throughput, GPU utilization
* **Sustainability** — energy consumption, carbon emissions (gCO2/Mtoken)
* **Efficiency** — financial and energy cost per token/sample given GPU-hour prices

## Quick start

Kavier is developed with [uv](https://docs.astral.sh/uv/). Install uv, then:

```bash
git clone https://github.com/atlarge-research/kavier.git
cd kavier

uv sync            # create .venv and install Kavier + dev tools from uv.lock
uv sync --extra plot
```

Run your first simulation against the tiny bundled synthetic example trace:

```bash
uv run kavier inference --trace src/kavier/sdk/inference/data/input/input_example.csv
```

Congrats! You have just run your first simulation with Kavier! 🎉

Kavier is one CLI with several subcommands — `inference`, `training`, `cluster`, `energy`, `carbon`:

```bash
uv run kavier --help
uv run kavier training --help
```

Or launch the **interactive UI** and pick a simulator, model and GPU from guided
menus, then chain into energy/carbon or export OpenDC:

```bash
uv run kavier-ui
```

> The interactive UI is POSIX-only (Linux/macOS — it drives the terminal via `termios`);
> on Windows, use the one-shot CLI (`kavier inference`, `kavier training`, …) instead.

Both entrypoints are also reachable as modules: `python -m kavier` (CLI) and `python -m kavier.ui`.

If you installed Kavier from PyPI (`pip install kavier`) you have no `src/`
directory; the same synthetic example trace ships inside the package, so resolve
its path via `importlib.resources`:

```bash
TRACE=$(python -c "from importlib.resources import files; print(files('kavier.sdk.inference')/'data/input/input_example.csv')")
kavier inference --trace "$TRACE"
```

## Simulating a cluster

`kavier cluster` is a FIFO/backfill **queuing simulator**: give it a CSV trace of jobs (arrival
time, GPUs requested, GPU-locked duration) and a fixed cluster size, and it schedules them and
reports per-job timings (wait, start/end, runtime, energy) plus cluster metrics (makespan,
utilization, goodput, peak queue). A tiny example trace ships with Kavier — swap in your own:

```bash
uv run kavier cluster --jobs src/kavier/sdk/cluster/data/input/trace_example.csv \
  --policy consolidated-backfill --num-nodes 4 --node-gpus 8 \
  --out per_jobs.csv --out-nodes per_nodes.csv --plot timeline.pdf
```

The input CSV columns:

| Column | Required | Description |
|---|---|---|
| `submit_s` | ✓ | Job arrival time in seconds |
| `gpus` | ✓ | Number of GPUs requested |
| `duration_s` | ✓ | GPU-locked wall time in seconds |
| `job_id` | | Unique identifier, defaults to row index |
| `nodes` | | Number of nodes for gang placement (honoured by `consolidated-*` policies only) |
| `power_w_per_gpu` | | Per-GPU power draw in watts; used for energy estimates |
| `min_gpus` | | Fewest GPUs the job can run on without OOM. Only used by `--admission-policy fair-gpu`: the policy never shrinks the job below it. Blank/absent = unknown, no OOM check (the job may shrink down to 1 GPU). |
| `dependencies` | | JSON-encoded array of `job_id` strings this job waits for, e.g. `["job-1","job-2"]`. Each dependency must have a strictly earlier `submit_s`. The job becomes eligible to run only after all dependencies finish — `wait_s` is measured from that point. |
| `metadata.*` | | Any number of columns whose names start with `metadata.` (e.g. `metadata.owner`). Values are carried through unchanged to the output CSV. |

Four `--policy` values pick the scheduling discipline **and** the placement mode. `distributed-fcfs`
(strict First-Come-First-Served) and `distributed-backfill` (FIFO + aggressive backfill so small jobs
jump the queue) both **spread**-place tight-packed for a fast start and **ignore** the `nodes` column (a
10-GPU job on 8-GPU nodes runs 8+2). `consolidated-fcfs` (the **default**) and `consolidated-backfill`
add **consolidated (gang)**
placement that **honours** each job's `nodes`: a job of `gpus` GPUs asking for `nodes` replicas lands
on exactly that many distinct, co-located nodes (evenly split, one replica per node), never scattered
wider — waiting until such a placement is free rather than fragmenting across nodes.

**Admission policy (optional).** By default every job runs exactly as submitted. `--admission-policy
fair-gpu` (or `job-halt`) adds a policy that acts on each newly-submitted job. Jobs are grouped by GPU count into
categories (table below). At every job arrival the policy takes the p90 (`--admission-percentile`, default 90) of the queue time of
the pending jobs of each category; once any category exceeds its threshold (`--admission-base-threshold-s`, default 10 s,
times the category's upper GPU bound, so bigger jobs may wait longer) it switches on, records the dominant starved category, with each category's weight set to its share of the summed p90 queue time.

With `fair-gpu`, each arriving job's GPU count is replaced by the count that maximises the weighted Jain fairness index of the GPUs allocated to
the categories (pending + running). The count is at most 2× the requested GPUs and never exceeds the cluster
size or the job's VC quota. It is at least the job's optional `min_gpus` input column (the fewest GPUs that
avoid OOM); a job **without** `min_gpus` has no OOM check and may shrink down to 1 GPU. The duration is
rescaled linearly with the GPU count (`new = old × old_gpus / new_gpus`: +100% GPUs → duration ÷ 2,
+50% → ÷ 1.5), so GPU-time is conserved.

With `hold` (alias `job-halt`), each job is sized like `fair-gpu` does it (asking `--admission-recommender-url` if given), but never resized: a job whose size would change (grow or shrink) is halted (not allowed to enter the queue, original size kept) until starvation resolves. Works with all four `--policy` values, including
`distributed-backfill` and `consolidated-backfill`.

A trace can have the training columns (`metadata.model_name`, `metadata.method`, `metadata.tokens_per_sample`, `metadata.batch_size`)
but leave all of them empty for some jobs. The throughput of these jobs is unknown, so the recommendation service is never asked about them.
`fair-gpu` and `fair-gpu-jobcount` let them pass unchanged. `hold` still halts them if their fairest size differs from the requested one.
A job with only some of these columns empty stops the simulation with an error.

| Job Category | GPU Range |
|:--|:--|
| XS | 1–2 |
| S | 3–8 |
| M | 9–16 |
| L | 17–32 |
| XL | > 32 |

The categories are configurable: give an ordered `name: min_gpus` mapping (the first is `1`; a category ends
before the next one's minimum and the last is unbounded), either inline under `admission_categories` in the `--config` YAML or in a separate YAML file
passed with `--admission-categories`. Names are free-form and the number of categories is not fixed:

```yaml
# run.yaml  (kavier cluster --jobs jobs.csv --num-nodes 4 --node-gpus 8 --config run.yaml)
admission_policy: fair-gpu
admission_base_threshold_s: 300
admission_categories:
  XS: 1
  S: 3
  M: 9
  L: 17
  XL: 33   # last category: no upper bound
```

With a policy active, `--out` gains these columns (`gpus` and `runtime_s` already hold the configuration
that actually ran, i.e. the new one):

| Column | Description |
|:--|:--|
| `resized` | `True` when the policy changed the job's GPUs (and duration) |
| `orig_gpus` / `new_gpus` | GPUs requested vs. GPUs run (equal when not resized) |
| `orig_duration_s` / `new_duration_s` | Duration before vs. after rescaling (equal when not resized) |
| `orig_category` / `new_category` | Job category before vs. after |

The stdout summary also reports `admission`, `n_resized` and `n_resized_details` (one entry per resized job: original and new category, original and new GPUs and duration, queue time, wait behind jobs, wait for GPUs, queue length at submit, `jain_index_before` and `jain_index`, the weighted Jain index with the original and the new GPU count, and `target_gpu`, the GPU count the policy picked under its limits (growth cap, `min_gpus`; before any recommendation), `capped_reason` (`min_gpus`, `growth_limit`, `cluster_or_vc_limit` or `none`: what kept the job from its target), `jain_weights`, a dict of category to weight for the categories with weight above 0, all at the moment of resizing; floats are rounded to 2 decimals).

The cluster is a homogeneous `--num-nodes × --node-gpus` datacenter (both required). Per-job results go
to `--out` (CSV). The output contains all input columns plus the following:

| Column | Description |
|---|---|
| `start_s` | Time the job started running (seconds) |
| `end_s` | Time the job finished (seconds) |
| `wait_s` | Time spent queued after becoming eligible — measured from `submit_s` or the last dependency's `end_s`, whichever is later |
| `runtime_s` | Actual wall time on the cluster (equals `duration_s`) |
| `turnaround_s` | `wait_s + runtime_s` — total elapsed time from eligibility to completion |
| `energy_kwh` | Energy consumed (`power_w_per_gpu × gpus × runtime_s`); empty when no power is known |
| `node:gpus` | Node assignment, e.g. `0:8;1:2` (node\_id:gpus, semicolon-separated) |
| `placement` | Human-readable placement, e.g. `8 GPUs on node 0 + 2 GPUs on node 1` |
| `metadata.*` | Input `metadata.*` columns carried through verbatim |

Per-node results go to `--out-nodes` (utilisation, jobs hosted, peak GPUs, idle time, energy). The
cluster summary prints as JSON.
`--plot timeline.pdf` renders the operational timeline — needs the `[plot]` extra (`uv sync --extra
plot`). Programmatic use: `from kavier.sdk.cluster import schedule` — call
`schedule(pd.read_csv("trace.csv"), policy="distributed-backfill", num_nodes=4, node_gpus=8)`, read `result.jobs` /
`result.cluster` / `result.nodes`, and optionally `plot_timeline(result, "timeline.pdf")`.

## Structure

Kavier is a single importable package, `kavier`:

```
src/kavier/
├── cli/              # the unified `kavier` CLI (subcommands: inference/training/cluster/energy/carbon)
├── ui/               # the interactive REPL (the `kavier-ui` command)
└── sdk/              # the functionality — one subpackage per domain
    ├── inference/    # per-request inference simulator + the verb facade (facade.py)
    ├── training/     # analytical training model + calibration + the verb facade (facade.py)
    ├── cluster/      # FIFO/backfill cluster queuing simulator + the schedule() facade
    ├── energy/       # GPU power / efficiency
    ├── co2/          # carbon emissions
    ├── io/           # trace I/O + OpenDC export (io/opendc/)
    └── library/      # shared GPU & LLM specifications
tests/                # test suites (run with `uv run pytest`)
```

The layout is layered:

* **Public verbs** — `kavier.inference.performance / energy / efficiency / carbon` (and the training
  equivalents) are the batch predictors; each takes a workload batch (DataFrame, `list[dict]`, or a
  single `dict`) and returns the input rows plus predicted columns. `kavier.inference` /
  `kavier.training` are convenience aliases for `kavier.sdk.inference` / `kavier.sdk.training`, where
  the verbs live (in `facade.py`). `import kavier` is lazy, so it stays cheap until you touch a verb.
* **Engines** — each `kavier.sdk.*` package holds the actual simulators, calibration, and specs. It's a
  pure library: all argument parsing lives in `kavier.cli` (one module per subcommand), which calls into
  these engines. The unified `kavier` command dispatches to those `cli/` modules.

## Development

`uv sync` (from [Quick start](#quick-start)) installs the project plus the dev tools (pytest, ruff,
mypy). Before pushing, run the same gates CI enforces on every push/PR
([.github/workflows/ci.yml](.github/workflows/ci.yml)):

```bash
uv run pytest                 # test suite
uv run ruff check .           # lint
uv run ruff format --check .  # formatting (CI pins ruff==0.15.15; fix with: uv run ruff format .)

# Strict typing is gated incrementally (the full tree is not strict-clean yet):
uv run mypy --strict -p kavier.cli -p kavier.ui -p kavier.sdk.co2
uv run mypy --strict --follow-imports=skip \
  src/kavier/__init__.py src/kavier/__main__.py \
  src/kavier/sdk/training/calibration/__init__.py \
  src/kavier/sdk/training/core/engine.py
```

Add the `calibration` extra (`uv sync --extra calibration`) to run the scipy/scikit-learn
calibration-refit tests; without it, `test_engine_regen.py` and friends `importorskip`-skip.

A multi-stage [Dockerfile](Dockerfile) and [docker-compose.yml](docker-compose.yml) are provided for
containerized runs (they build a wheel and install it — no source tree, no `PYTHONPATH`), but Docker
is optional — every tutorial and the workflow above use `uv`:

```bash
docker build --target cli -t kavier:cli .   # the unified CLI
docker run --rm kavier:cli inference --help
docker build --target ui -t kavier:ui .     # the interactive REPL
docker run --rm -it kavier:ui
```

### Your first change

A good starter task: add a GPU to the built-in spec library.

1. Open [src/kavier/sdk/library/gpu.py](src/kavier/sdk/library/gpu.py) — `GPU_SPEC_LIBRARY` is a plain
   dict of `GPUSpec` entries. Copy an existing entry, tweak the numbers, and make the dict key
   match the `gpu_name` field.
2. Run the library tests — they parametrize over every entry, so your GPU is validated
   automatically (positive specs, `idle_power_w <= max_power_w`, key == name, unit conversions):

   ```bash
   uv run pytest tests/test_library
   ```

3. Simulate on your new GPU with the bundled example trace:

   ```bash
   uv run kavier inference --gpu "YourGPU" --trace src/kavier/sdk/inference/data/input/input_example.csv
   ```

Finish with the full gate set above, then open a PR — see the
[contributing guide](docs/content/contributing.md).

## Documentation

The documentation is a [MkDocs](https://www.mkdocs.org/) (Material) site under
[`docs/`](docs/). Start reading at [`docs/content/index.md`](docs/content/index.md): getting
started, the Kavier CLI (`kavier inference`, `kavier training`, `kavier energy`, `kavier carbon`)
and the `kavier-ui` interactive UI, the per-component pages (performance, energy, CO2, efficiency,
library), and the contributing guide.

Build and serve it locally:

```bash
cd docs
pip install -r requirements.txt
mkdocs serve            # live site on http://localhost:8000
mkdocs build            # or emit the static site to docs/site/
```

Or with Docker (documentation only):

```bash
docker build -t kavier-docs docs/
docker run --rm -p 8000:8000 kavier-docs
```

## Contributing

Questions, suggestions and contributions are welcome and appreciated!
Please refer to the [contributing guide](docs/content/contributing.md) for more details.

## License

Kavier is distributed under the MIT license. See [LICENSE.txt](/LICENSE.txt).
