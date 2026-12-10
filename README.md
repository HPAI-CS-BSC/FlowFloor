# FlowFloor

Code for **FlowFloor**, a flow-matching model that generates VLSI floorplans on
the [FloorSet-Lite](https://github.com/IntelLabs/FloorSet) benchmark,
including its hard placement constraints (fixed, preplaced, boundary, grouping
and multi-instantiation blocks).

Each block is one **token**, a rectangle in normalized die coordinates:

```
(cx, cy, w, h)   # center x/y, width, height, in [0, 1]
```

A transformer predicts a velocity field that transports a sample from a
constraint-aware base distribution to a finished layout, conditioned on the
netlist connectivity, area budgets and placement constraints. Several
candidates are sampled per problem and the best one is picked by a
reference-free score. Every reported FlowFloor number comes from the raw model
output; legalization is a separate, optional post-processing step
([Legalization](#legalization-optional)).

<p align="center">
  <img src="docs/assets/flowfloor_denoising.gif" width="480"
       alt="FlowFloor turning a noisy initial layout into a floorplan over 50 ODE steps">
</p>

*FlowFloor (`flow3_const`) generating a floorplan for FloorSet-Lite test
circuit 40 (`config_61`): 50 midpoint steps from the constraint-aware prior
(t = 0) to the final layout (t = 1), best of 8 candidates. Colours mark
placement constraints (red cluster, olive boundary, green MIB, violet fixed,
blue preplaced, grey none); dashed outlines are the reference solution.*

The trained models are on the Hugging Face Hub:
[**HPAI-CS-BSC/FlowFloor**](https://huggingface.co/HPAI-CS-BSC/FlowFloor)
([Pretrained models](#pretrained-models)).

---

## Installation

Python 3.9 or newer (tested on 3.11).

```bash
git clone --recursive https://github.com/HPAI-CS-BSC/FlowFloor.git
cd FlowFloor
pip install -r requirements.txt          # inference, training, flow analyses
pip install "swanlab[dashboard]"         # optional, training-metric logging
pip install -r requirements-legalizer.txt   # optional, FlowFloor_legalize.py only
```

`FloorSet/` is a Git submodule ([below](#floorset)), so clone with
`--recursive`; in a clone made without it, run `git submodule update --init`.
GitHub's *Download ZIP* leaves submodules out, so use `git clone`.

No `PYTHONPATH` set-up is needed: the entrypoints work from any directory.

## Data

FloorSet-Lite is published by Intel Labs on the Hugging Face Hub
([`IntelLabs/FloorSet`](https://huggingface.co/datasets/IntelLabs/FloorSet)).
Extract it under `data/`:

```bash
mkdir -p data && cd data
# Test partition: the 100 benchmark circuits, needed for inference
wget https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/main/LiteTensorDataTest.tar.gz
tar -xzf LiteTensorDataTest.tar.gz          # -> data/LiteTensorDataTest/config_21 ... config_120
# Training partition: 1M layouts, needed for training only (large)
wget https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/main/LiteTensorData_v2.tar.gz
tar -xzf LiteTensorData_v2.tar.gz           # -> data/floorset_lite/worker_*/layouts*
```

The test partition also ships inside the `FloorSet/` submodule, as
`FloorSet/LiteTensorDataTest/` (the same files). To use that copy instead of
downloading it, set `dataset.test_path: FloorSet/LiteTensorDataTest` in the config.

## Pretrained models

The trained checkpoints are on the Hugging Face Hub at
[**`HPAI-CS-BSC/FlowFloor`**](https://huggingface.co/HPAI-CS-BSC/FlowFloor),
one per phase of the [training curriculum](#training). All three have the same
architecture (97.6M parameters):

| File | Training phase | Notes |
|------|----------------|-------|
| `flow1.pt` | 1: velocity | pure flow-matching model; navigate the floorplan space with straight trajectories |
| `flow2_hpwl.pt` | 2: + HPWL | wirelength-oriented sampling; ensemble member |
| **`flow3_const.pt`** | 3: + area, bounding-box area, overlap | constraint-aware sampling; ensemble member |

```bash
pip install huggingface_hub
hf download HPAI-CS-BSC/FlowFloor flow3_const.pt --local-dir checkpoints
# all three:  hf download HPAI-CS-BSC/FlowFloor --include "*.pt" --local-dir checkpoints
```

This places the model at `checkpoints/flow3_const.pt`, where the shipped
configs expect it. Each file is a full training checkpoint (about 1.17 GB): the
EMA weights under `model_state_dict`, plus the optimizer and scheduler state and
the loss curves. See the [model card](https://huggingface.co/HPAI-CS-BSC/FlowFloor)
for details.

## Inference

```bash
python FlowFloor_inference.py                          # configs/FlowFloor_inference.yml
python FlowFloor_inference.py configs/my_experiment.yml
```

This runs best-of-K sampling on a chosen subset of the test circuits (or all
100 of them, `generation.sample_indices: all`), scores the selected layout with
FloorSet's own cost function, and writes metrics plus diagnostic figures
(denoising GIF, velocity field, block trajectories, ...). With several entries
in `models:`, the candidates of all of them are pooled per circuit and one
layout is selected over the pool. A GPU is used when available; the shipped
config (4 circuits, 5 candidates) runs fine on a CPU.

To reproduce the paper's numbers, run the paper-scale config: best of 200
candidates on all 100 test circuits, with the paper's selection weights.

```bash
python FlowFloor_inference.py configs/FlowFloor_inference_all.yml
```

It needs a GPU: 200 candidates × 100 circuits is 20,000 sampled layouts, all of
them saved for `FlowFloor_legalize.py`.

Optional **sampling guidance** (`sampling.guidance_scale`, off by default) adds
the negative gradient of analytic wirelength, overlap and area penalties to
the model's velocity at every solver step; the model itself is unchanged.

**See [`tutorial_inference.md`](tutorial_inference.md) for the full
walkthrough**: configuration, outputs, metrics and reproducibility.

## Flow analyses

Two scripts study the learned flow itself rather than the final layouts. Both
take the same `models:` list as inference (several models are compared on the
same circuits and the same base noise), run on all 100 test circuits by
default, and need no extra dependencies.

| Script | Question | Main outputs |
|--------|----------|--------------|
| `FlowFloor_curvature.py` | How straight are the sampled trajectories, and how many ODE steps does a model need? Straightness estimators of Bansal et al. ([arXiv:2410.14949](https://arxiv.org/abs/2410.14949)) on a fine reference trajectory, then the same candidates re-integrated from the same noise at fewer steps. | `per_candidate.csv`, `sweep.csv`, `aggregated.json`; `plots/accel_profile.png`, `sweep_error_vs_n.png`, `sweep_quality_vs_n.png` |
| `FlowFloor_diversity.py` | Does the flow keep the topological variety of its base noise? Entropy of the transitively reduced constraint graphs over N candidates, generated vs base noise. | `per_sample.csv`, `k_curve.csv`, `aggregated.json`; `plots/h_vs_nblocks.pdf`, `k_convergence.pdf` |

```bash
python FlowFloor_curvature.py                       # configs/FlowFloor_curvature.yml
python FlowFloor_diversity.py                       # configs/FlowFloor_diversity.yml
python FlowFloor_diversity.py --replot <run_dir>    # re-render the PDFs, no sampling
```

The defaults (20 candidates over 200 steps plus an 11-point step sweep;
200 candidates per circuit for diversity) are sized for a GPU. Set
`dataset.sample_indices` to a short list for a quick run on a CPU.

## Legalization (optional)

FlowFloor's layouts are evaluated as generated. To turn them into strictly
legal floorplans, `FlowFloor_legalize.py` runs a convex legalizer over the
candidates a finished inference run saved:

```bash
pip install -r requirements-legalizer.txt
python FlowFloor_inference.py            # with save_results: true (the default)
# set input_run_dir in configs/FlowFloor_legalize.yml to that run's directory, then
python FlowFloor_legalize.py
```

The saved candidates of a circuit, pooled over all the run's models, are
legalized on a pool of CPU processes with a die-size search per circuit: dies
are tried from small to large, and the search stops at the first die size at
which any candidate of the circuit legalizes. One of the candidates legalized
there is then selected with the same rule as inference and scored with
FloorSet's `estimate_cost`; each `sample_XXXX/metrics.json` lists it next to the
raw selection for comparison. For the paper's numbers, legalize the run of
`configs/FlowFloor_inference_all.yml`. The
legalizer (CasADi / IPOPT) was written by the authors of CPUPC and is included
in `cpupc_legalizer/` with their credit; its formulation is described in
[`docs/legalizer.md`](docs/legalizer.md). One solve of a 120-block circuit takes
about a minute and 2.5 GB of memory, and the number of parallel workers is
capped by the available memory accordingly.

## Training

The paper's model is trained in three phases. Each phase resumes from the
previous phase's best checkpoint and adds loss terms:

| Phase | Config | Model | Loss terms | Epochs |
|-------|--------|-------|------------|--------|
| 1 | `configs/FlowFloor_training_phase1.yml` | `flowfloor_flow1` | velocity | 120 |
| 2 | `configs/FlowFloor_training_phase2.yml` | `flowfloor_flow2_hpwl` | velocity + HPWL | 120 |
| 3 | `configs/FlowFloor_training_phase3.yml` | `flowfloor_flow3_const` | velocity + HPWL + area + bounding-box area + overlap | 160 |

```bash
python FlowFloor_training.py configs/FlowFloor_training_phase1.yml
# set continual_learning.checkpoint_path in phase 2 to flowfloor_flow1's best_checkpoint.pt, then
python FlowFloor_training.py configs/FlowFloor_training_phase2.yml
# likewise for phase 3, with flowfloor_flow2_hpwl's best_checkpoint.pt
python FlowFloor_training.py configs/FlowFloor_training_phase3.yml

# multi-GPU
torchrun --nproc_per_node=4 FlowFloor_training.py configs/FlowFloor_training_phase1.yml
```

Each run writes `outputs/<model>_<timestamp>_<rand>/` (e.g.
`outputs/flowfloor_flow1_<timestamp>_<rand>/`) with `best_checkpoint.pt` (EMA
weights), the loss curves and a report. A
`best_checkpoint.pt` can be passed directly to inference as `checkpoint_path`.

### Base-distribution ablation

`base_noise.mode` in the training config selects the prior `x_0` the flow
starts from: `informative` (the paper's constraint-aware prior), or the
conditioning-free ablation arms `uniform` and `gaussian`. The mode is stored
in every checkpoint and inference automatically samples from the same one.

---

## Repository layout

| Path | What it is |
|------|------------|
| `lite_floorplanning/` | **The core package**: model, dataset handling, training, sampling, evaluation, figures. |
| `FlowFloor_training.py` | Training entrypoint. |
| `FlowFloor_inference.py` | Inference entrypoint: best-of-K sampling over one or more models (single checkpoints and/or ensembles) on chosen test samples, with metrics and per-sample figures. |
| `FlowFloor_curvature.py`, `FlowFloor_diversity.py` | Flow analyses: trajectory straightness and step count; topological diversity. |
| `FlowFloor_legalize.py` | Optional legalization and scoring of the candidates an inference run saved. |
| `configs/` | YAML configs: inference (the quick tutorial run and the paper-scale `FlowFloor_inference_all.yml`), the flow analyses, legalization, and the three training phases. |
| `cpupc_legalizer/` | The floorset convex legalizer by the authors of CPUPC, and its FloorSet-Lite I/O (see [Legalization](#legalization-optional)). |
| `docs/legalizer.md` | The legalizer's optimization problem. |
| `FloorSet/` | Git submodule: Intel Labs' FloorSet, whose cost function scores every layout (see below). |

### The `lite_floorplanning/` package

Modules, in dependency order:

**`dataset.py`**: turns raw FloorSet tensors into per-block tokens.

- `compute_block_features(...)` builds the `(N, 27)` conditioning vector per
  block. The module docstring documents its layout; other modules index it via
  the `FEAT_*` constants.
- `build_grad_mask(...)` marks coordinates that must not move: `fixed` blocks
  freeze `w, h`; `preplaced` blocks freeze all four.
- `build_null_block_features()` is the hand-crafted "null" token used for
  classifier-free guidance (CFG).
- `FloorplanDatasetLite` / `FloorplanDatasetLiteTest` are the train / test datasets.
- `FloorplanCollate` pads to `max_blocks` and builds the attention masks
  (`gsa` = padding-only self-attention, `rca` = connectivity-restricted self-attention).

**`models/`** (`layers.py`, `flow_model.py`, `ensemble.py`)

- `FloorplanFlowModel` predicts the flow velocity of each block token.
  `FloorplanEmbedding` projects the rectangle into the hidden dimension, with
  no per-index identity embedding, so the model is permutation-equivariant over
  blocks. Each `FloorplanAttentionBlock` has two self-attentions (global +
  connectivity-restricted), a cross-attention into the encoded block features
  and an FFN; time enters through AdaLN-Zero. Padded and immutable coordinates
  get zero velocity (`padd_mask`, `grad_mask`), which is what keeps fixed and
  preplaced blocks exactly in place.
- `step(...)` integrates one ODE step (`euler`, `midpoint`, or `rk4`)
  and optionally applies CFG: `v = (1+w)·v_cond − w·v_uncond`.
- `EnsembleFlowModel` combines several checkpoints behind the same interface,
  either per step (`greedy`: each step is taken by the member whose extrapolated
  layout scores best) or by weighted velocity average (`avg`).

**`geometry_utils.py`**

- `sample_flow_base_noise(...)` draws the base distribution `x_0`. The
  informative prior snaps boundary blocks to their edge, seeds pin-connected
  blocks at their pin centroid, pulls clusters together and gives MIB groups a
  shared shape, so several constraints start satisfied rather than having to
  be learned.
- Differentiable loss terms: `compute_rect_overlap_loss_batched` (overlap),
  `compute_hpwl_batched` / `compute_hpwl_p2b_batched` (wirelength), `rect_area`.

**`training.py`**: `train_floorplan_flow(...)`. The loss is a weighted sum of
terms, each divided by its value at the start of the run so the weights are
comparable:

| Component | Meaning |
|-----------|---------|
| `velocity` | flow-matching MSE (the core objective) |
| `area` / `global_area` | per-block area budget / bounding-box area |
| `overlap` | pairwise rectangle overlap |
| `hpwl` | half-perimeter wirelength (block-to-block + pin-to-block) |
| `constraints` | differentiable proxies for fixed/preplaced/MIB/cluster (unused in the paper) |

Also supports DDP, gradient accumulation, EMA weights (what gets validated and
checkpointed) and the curriculum resumes above.

**`sampling.py`**: `sample_floorplan_batch(...)` integrates K candidates of one
problem as a single batch: draw `x_0`, integrate the velocity field over
`n_steps`, return the trajectory.

**`guidance.py`**: the optional sampling guidance. `make_floorplan_guidance_fn`
builds the correction `g(x, t, v)` from the analytic penalties `overlap`,
`hpwl_b2b`, `hpwl_p2b`, `area` and `global_area`, each with a time schedule
(`const`, `ramp_up`, `ramp_down`, `gate`). It draws no random numbers, so a
guided run starts from the same base noise as an unguided one with the same seed.

**`model_entries.py`**: the `models:` config schema shared by inference and the
flow analyses (plain checkpoints or ensembles, base-noise override), a
checkpoint cache, and `sample_candidates(...)`, the seeded best-of-K pool.

**`curvature.py` / `diversity.py`**: the post-hoc estimators behind the flow
analyses (straightness from a sampled trajectory; constraint-graph entropy of a
candidate pool). No model calls.

**`proxy_score.py`**: reference-free scoring. `select_scores(...)` is the
selection rule used to pick the reported candidate from a best-of-K pool:
min-max normalized HPWL and area plus absolute constraint-violation penalties.
Also hosts the time-scheduled proxy the greedy ensemble uses at each step.

**`evaluation.py`**: scores layouts and aggregates runs.

- Converts tokens to polygons and scores them with FloorSet's unmodified
  `estimate_cost`, **the source of truth** for wirelength, area and constraint
  violations. The module's own `estimate_cost` calls it as is and adds
  wirelength and area deltas normalized by the reference solution.
- Adds continuous metrics that measure how far a layout is from legal, not
  just pass/fail: `boundary_distance`, `mib_distance`, `cluster_distance`,
  `overlap`, `area_budget`.
- `candidate_eval(...)` is the reference-free per-candidate evaluation that
  selection uses; `aggregate_and_save_test_metrics(...)` rolls a run up into JSON.

**`inference_utils.py`**: config loading and path resolution (relative paths
resolve against the repository root), model construction and checkpoint
loading, seeding, run-directory naming, summary statistics, run report.

**`visualization.py`**: training loss curves; the inference diagnostics
`animate_denoising`, `plot_filmstrip`, `plot_velocity_quiver`,
`plot_center_traces`, `plot_pred_vs_gt`; the shared styling of the
flow-analysis plots; and the layout view `visualize_lite`, adapted from
FloorSet's `visualize.py`.

---

## `FloorSet/`

A Git submodule of Intel Labs'
[FloorSet repository](https://github.com/IntelLabs/FloorSet), pinned to commit
`62734a5` and used unmodified under its own Apache-2.0 license
(`FloorSet/LICENSE`). FlowFloor uses it to **compute the cost metrics**: every
reported number comes from its `cost.estimate_cost`, which is the same at this
commit as in the version the paper's numbers were computed with.
`lite_floorplanning.evaluation.estimate_cost` calls it as is and only adds
normalized fields. The floorplan views (`Layout_*.png`) are drawn by
`lite_floorplanning.visualization.visualize_lite`, adapted from FloorSet's
`visualize.py`; the changes are listed in its source.

## Citation

A citation will be added once the paper is public.

## License

Apache-2.0, see [`LICENSE`](LICENSE). FloorSet, the `FloorSet/` submodule,
keeps its own Apache-2.0 license; `lite_floorplanning/visualization.py` adapts
two of its functions. `cpupc_legalizer/floorset_legalizer.py` is the work of
the authors of CPUPC. See [`NOTICE`](NOTICE).
