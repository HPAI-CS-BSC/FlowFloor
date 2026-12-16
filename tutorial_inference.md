# Running FlowFloor inference

A step-by-step guide to reproducing FlowFloor's floorplans on the FloorSet-Lite
test benchmarks. Everything is driven by one script and one config file:

```bash
python FlowFloor_inference.py
```

The script loads one or more trained flow-matching checkpoints, generates
several candidate floorplans per test case, scores them, and writes metrics
plus diagnostic figures. **No legalizer or post-processing is applied**: every
reported number comes from the raw model output. Legalization is a separate,
optional step run afterwards on the saved candidates (`FlowFloor_legalize.py`,
see §7).

---

## 1. Requirements

### Software

Python 3.11 or newer, with the packages in `requirements.txt` (§3 installs
them).

`FloorSet/` is a Git submodule: clone the repository with `--recursive`, or
run `git submodule update --init` in an existing clone. No other set-up is
needed: the script puts the repository root and `FloorSet/`
on `sys.path` itself, so you do **not** have to export `PYTHONPATH`, install
the project, or run from any particular directory. (A config path given on
the command line resolves against your current directory; the paths *inside*
the config resolve against the repository root.)

### Hardware

A GPU is used automatically when `torch.cuda.is_available()`, otherwise the run
falls back to CPU. CPU is perfectly workable for a handful of samples:

| measured on a 14-core CPU | |
|---|---|
| one candidate, 50 ODE steps, `midpoint` | ≈ 14 s |
| one test sample at the shipped defaults (5 candidates + all figures) | ≈ 1.4 min |
| the shipped default config (4 samples) | ≈ 6 min |
| peak memory | ≈ 2.1 GB RAM |

The candidates of one test case are integrated together as one batch, so on a
GPU a larger `n_candidates` costs far less than proportionally more time.

---

## 2. Data layout

Two things must be in place before the first run, at the paths the shipped
config points to: the model checkpoint, from the Hugging Face Hub, and the
FloorSet-Lite test partition, from FloorSet's GitHub repository (§3 has the
commands):

```
FlowFloor/
├── FlowFloor_inference.py
├── configs/FlowFloor_inference.yml
├── checkpoints/
│   └── flow3_const.pt                   # trained FlowFloor model (the paper's), from the Hub
├── data/
│   └── LiteTensorDataTest/              # FloorSet-Lite test partition, from FloorSet's GitHub
│       ├── config_21/
│       │   ├── litedata_1.pth           # inputs  (constraints, connectivity, pins)
│       │   └── litelabel_1.pth          # reference solution + its metrics
│       ├── config_22/
│       └── ...                          # config_21 … config_120 = 100 test circuits
├── lite_floorplanning/                  # the core package
└── FloorSet/                            # Intel Labs' FloorSet (Git submodule): cost metrics
```

The loader scans `config_21` … `config_120`, so index `0` is `config_21` and
index `99` is `config_120`. To keep the data elsewhere, edit the paths in the
config (§5).

---

## 3. Quick start

```bash
git clone --recursive https://github.com/HPAI-CS-BSC/FlowFloor.git
cd FlowFloor
pip install -r requirements.txt
pip install -U huggingface_hub     # the `hf` command needs a recent version
hf download HPAI-CS-BSC/FlowFloor flow3_const.pt --local-dir checkpoints
mkdir -p data && cd data
wget https://github.com/IntelLabs/FloorSet/archive/62734a5c14fc50c963dfb994a02e6d4a67695aa1.tar.gz -O FloorSet.tar.gz
tar -xzf FloorSet.tar.gz --strip-components=1 FloorSet-62734a5c14fc50c963dfb994a02e6d4a67695aa1/LiteTensorDataTest && cd ..
python FlowFloor_inference.py
```

That runs the shipped defaults: one model, test samples `[10, 40, 70, 99]`, 5
candidates each, all figures on.

To reproduce the paper's numbers, use the paper-scale config instead:

```bash
python FlowFloor_inference.py configs/FlowFloor_inference_all.yml
```

It runs all 100 test circuits with 200 candidates each (seed 42, 50 `midpoint`
steps, the paper's selection weights), saves every candidate for
`FlowFloor_legalize.py` (§7), and draws figures for samples 0, 20, 40, 60 and
80 only. 200 candidates × 100 circuits is 20,000 sampled layouts: it needs a
GPU.

To use a different config, pass it as the first argument:

```bash
python FlowFloor_inference.py configs/my_experiment.yml
```

Each run creates its own timestamped, randomly suffixed directory under
`output_dir`, so repeated runs never overwrite one another.

---

## 4. What you get

```
outputs/FlowFloor_inference_<timestamp>_<rand>/
├── inference_report.txt                 # human-readable run summary + full config dump
├── summary.json                         # run roll-up (HPWL, overlap, timings, wins per model)
├── all_metrics.json                     # one record per sample, incl. every candidate
├── aggregated_metrics.json              # aggregate over the samples
├── sample_0010/
│   ├── metrics.json                     # the selected candidate's full metrics
│   ├── pred_vs_gt.png                   # prediction vs reference, metrics annotated
│   ├── denoising.gif                    # the denoising trajectory, step by step
│   ├── filmstrip.png                    # snapshots at evenly spaced times
│   ├── velocity_quiver.png              # the predicted velocity field at several times
│   ├── center_traces.png                # path each block center travels, colored by time
│   ├── Layout_10_predicted.png          # FloorSet polygon + connectivity view
│   └── Layout_10_ground_truth.png
└── saved_layouts/                       # save_results: true (the shipped default)
    └── flowfloor_flow3_const/sample_0010/   # one tree per entry in `models:`
        ├── input.pth                    # the model input (shared by all candidates)
        ├── cand_00000_label.pth         # one per candidate (final layout, t = 1)
        ├── cand_00000_label/            # save_trajectories: true only — the same
        │   ├── time00.pth               #   candidate at every solver step:
        │   ├── time01.pth               #   time00 = prior draw x_0 (t = 0),
        │   ├── ...                      #   step i is at t = i / n_steps,
        │   └── time50.pth               #   the last one equals cand_00000_label.pth
        └── cand_00001_label.pth
```

`input.pth` and every `*_label.pth` use FloorSet-Lite's own file format: pair
`input.pth` (as a `litedata_*.pth`) with any label file (as a `litelabel_*.pth`)
to load that layout with FloorSet's tools. The polygons are stored in fp32, not
FloorSet's fp16, so the saved layout is the one that was scored. To re-score it
with `estimate_cost`, also pass the reference polygons from the circuit's
original `litelabel_*.pth` (`target_poly`, used for the fixed/preplaced
checks); the label file's `metrics` field already holds the reference metrics.

### Reading the metrics

`metrics.json` holds the FloorSet cost metrics for the **selected** candidate,
plus a few extras:

| Field | Meaning |
|-------|---------|
| `pre_abs.hpwl` | absolute weighted half-perimeter wirelength, b2b + p2b |
| `pre_abs.area` | bounding-box area of the layout |
| `pre_abs.violations` | constraint violations as fractions, `0.0` = satisfied |
| `boundary_distance`, `mib_distance`, `cluster_distance`, `overlap`, `area_budget` | the continuous constraint metrics — how *far* from legal, not just pass/fail |
| `baseline_abs` | the same quantities for the reference solution — the number to beat |
| `wl_difference_normalized` | FloorSet's wirelength delta (`wl_difference`) divided by the reference wirelength (negative = better) |
| `layout_area_difference` | area delta vs the reference (negative = better) |
| `model`, `best_candidate` | the model entry that produced the selected candidate, and its index within that entry |
| `candidates` | every pooled candidate's model, index, score, HPWL and overlap; `selected: true` marks the reported one |
| `inference_time_s` | sampling time for all candidates of this sample, over all model entries |
| `base_noise_mode` | the base distribution the selected candidate was drawn from |

The reference solution is used **only** at the reporting boundary. Candidate
selection is reference-free, so nothing about the ground truth leaks into which
layout the model reports. (The prior does read the *constraint spec* of fixed
and preplaced blocks — their required shape and position — which is part of
the problem input.)

---

## 5. Configuring a run

All knobs live in `configs/FlowFloor_inference.yml`.

### Pointing at your data

```yaml
models:
  - name: "flowfloor_flow3_const"
    checkpoint_path: "checkpoints/flow3_const.pt"

dataset:
  test_path: "data/LiteTensorDataTest"

output_dir: "outputs/FlowFloor_inference"
```

Paths may be relative (resolved against the repository root) or absolute.

### Choosing what to run on

```yaml
generation:
  sample_indices: [10, 40, 70, 99]   # any subset of 0 … 99, or `all`

visualization:
  sample_indices: [10, 40]           # optional: figures for a subset only
```

`sample_indices: all` runs the whole 100-circuit test set, as in the paper. The
figures of §4 then add up quickly, so `visualization.sample_indices` restricts
them to a subset of the circuits that are run (omit it to draw every one;
`visualization.enabled: false` turns them off). Metrics are computed for every
circuit either way.

### Sampling quality vs cost

```yaml
sampling:
  n_steps: 50            # ODE integration steps
  solver: midpoint       # "euler" | "midpoint" | "rk4"
  cfg_scale: 0.0         # >0 enables classifier-free guidance
  guidance_scale: 0.0    # >0 enables geometry guidance (see below)
  n_candidates: 5        # candidates generated per model entry and sample
  # candidate_batch_size: 5
  select_best_by: score  # "score" | "hpwl" | "overlap"
```

- **`n_steps`** — the main quality/time dial. 50 is the default; fewer steps run
  proportionally faster and produce coarser layouts.
- **`solver`** — `euler` takes 1 model evaluation per step, `midpoint` 2, `rk4` 4.
  `midpoint` (the setting used in the paper) is the explicit midpoint rule, a
  2nd-order Runge–Kutta scheme.
- **`n_candidates`** — best-of-K. The model is stochastic (each candidate starts
  from a different draw of `x_0`), so generating several and keeping the best is
  the cheapest available quality win.
- **`candidate_batch_size`** — how many candidates are integrated together.
  Defaults to all of them; lower it if GPU memory runs out. It does not change
  which candidates are generated.
- **`select_best_by`** — how the reported candidate is picked:
  - `score` — the pool-relative rule: min-max normalized HPWL and area plus
    weighted constraint-violation penalties (weights under `selection:`; the
    shipped configs set the weights used in the paper, and omitting the block
    falls back to the code defaults, which select different candidates).
  - `hpwl` — lowest absolute weighted HPWL, ignoring violations.
  - `overlap` — lowest block-overlap percentage, ties broken by HPWL.

### Geometry guidance (optional)

Off by default. It takes both a `sampling.guidance:` block (below) and a
non-zero `guidance_scale`; either one alone does nothing. When enabled, every
solver evaluation adds the negated gradient of analytic geometry penalties to
the model's velocity, `v ← v + guidance_scale · g(x, t, v)`, with the model
frozen. It is independent of `cfg_scale`, which reweights the model's own
velocity.

```yaml
sampling:
  guidance_scale: 1.0
  guidance:
    eval_point: x1               # score where the flow is heading (x1) or where it is (xt)
    guide_sizes: true            # also resize w/h (needs an area term)
    normalize_terms: first_step  # first_step | per_step | off
    terms:                       # overlap | hpwl_b2b | hpwl_p2b | area | global_area
      hpwl_b2b:    {schedule: ramp_down, w0: 0.55, w1: 0.0}
      hpwl_p2b:    {schedule: ramp_down, w0: 0.25, w1: 0.0}
      overlap:     {schedule: ramp_up,   w0: 0.0,  w1: 0.65}
      area:        {schedule: ramp_up,   w0: 0.10, w1: 0.25}
      global_area: 0.10
```

A term weight is a number (constant in `t`) or a schedule: `const`, `ramp_up`,
`ramp_down` or `gate`. The schedule above favors wirelength early and overlap
late, so the trajectory finishes legal. Each term costs one small backward pass
per solver evaluation and no extra network forwards.

Calibrate `guidance_scale` so that `guidance_scale · |g|` is roughly 10–30 % of
`|v|`; `guidance: {debug: true}` prints both at every evaluation. Guidance
draws no random numbers, so candidate *k* starts from the same `x_0` with and
without it, and a guided run is directly comparable to an unguided one.

The guidance penalties are not smooth, so under guidance changing
`candidate_batch_size` can occasionally change a candidate visibly. Rerunning
the same config still reproduces the same layouts.

### Saving layouts

```yaml
save_results: true        # every candidate as a FloorSet-Lite label .pth
save_trajectories: false  # also every denoising step of every candidate
```

`save_trajectories` writes `n_steps + 1` files per candidate, so keep it off
unless you need the intermediate layouts.

### Comparing several models, and ensembles

`models:` is a list; every entry samples the same samples from the same base
noise, and per sample the candidates of **all** entries are pooled: the
selection scores are computed over the whole pool and one candidate is
reported (its model is recorded in `metrics.json`, and the run report counts how
many samples each model won). With a single entry the pool is just that entry's
candidates. An entry is either a single checkpoint or an ensemble of two or
more, combined either per step (`greedy`) or by weighted velocity average
(`avg`):

```yaml
models:
  - name: "flowfloor_flow2_hpwl"
    checkpoint_path: "checkpoints/flow2_hpwl.pt"
  - name: "flowfloor_flow3_const"
    checkpoint_path: "checkpoints/flow3_const.pt"
  - name: "ens_greedy"
    ensemble:
      checkpoint_paths: ["checkpoints/flow2_hpwl.pt", "checkpoints/flow3_const.pt"]
      mode: greedy
      schedule:
        exponent: 1.0     # w_ovl(t) = t^exponent, w_hpwl(t) = 1 - t^exponent
  - name: "ens_avg"
    ensemble:
      checkpoint_paths: ["checkpoints/flow2_hpwl.pt", "checkpoints/flow3_const.pt"]
      mode: avg
      weights: [0.5, 0.5]
```

Greedy ensembles pick a member per step for one layout at a time, so their
candidates are sampled one after another rather than as a batch.

### Base distribution

Each model is sampled from the base distribution `x_0` it was trained with
(`informative`, `uniform` or `gaussian`; see the README). Checkpoints trained
with this code record it; a checkpoint that does not, such as the three
released ones, is sampled from `informative`, the default and the prior they
were trained with. Ensemble members must agree. To deliberately sample a
model from a different prior (a cross-prior probe), override it on the entry:

```yaml
models:
  - name: "flowfloor_flow3_const_uniform_prior"
    checkpoint_path: "checkpoints/flow3_const.pt"
    base_noise:
      mode: uniform
```

The run prints a warning, since the model was not trained for that prior.

---

## 6. Reproducibility

Before sampling each model entry's candidates for a sample, the run re-seeds
from `seed:` (default 42) and the sample index. Consequently:

- **rerunning the same config reproduces the same candidates and metrics**;
  only the output directory name changes (its random suffix is drawn before
  seeding, precisely so that repeated runs do not collide);
- a sample's candidates do not depend on which other samples or models are in
  the run, and candidate *k* starts from the same `x_0` for every model entry,
  so models are compared on identical noise.

Changing `n_steps` or the solver changes the trajectories, and changing
`n_candidates` adds or removes candidates at the end of the pool. Batched
integration matches one-at-a-time integration up to floating-point rounding
(GPU kernels are also not bit-for-bit deterministic across hardware), so
metrics can differ in the last digits between machines.

---

## 7. Legalizing the saved candidates

The numbers above are raw model output: a selected layout can still have small
overlaps. `FlowFloor_legalize.py` is a separate, CPU-only post-processing step
that runs on a finished inference run with `save_results: true`:

```bash
pip install -r requirements-legalizer.txt       # casadi, scipy, networkx
# set input_run_dir in configs/FlowFloor_legalize.yml to the run directory, then
python FlowFloor_legalize.py
```

The saved candidates of each circuit, pooled over the run's models, go
through a convex legalizer (CasADi/IPOPT, written by the authors of [CPUPC](https://github.com/jordicf/CPUPC)).
It enforces non-overlap, die containment, block areas and the fixed and
preplaced shapes as hard constraints. MIB, cluster and boundary constraints
are soft: a legalized layout can still violate them, and `estimate_cost`
counts those violations. One legalized candidate per circuit is selected with
the same rule as inference and scored with FloorSet's `estimate_cost`.

Each `sample_XXXX/metrics.json` keeps the inference run's raw selection under
`raw` for a side-by-side comparison, and `legalization_report.txt` tabulates
raw against legalized medians. One solve of a 120-block circuit takes about a
minute and 2.5 GB of memory; the number of parallel workers is capped by the
available memory.
