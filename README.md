<div align="center">

# FlowFloor

**Flow Matching with Informed Initial Distribution and Curriculum Learning for VLSI Floorplanning**

[![arXiv](https://img.shields.io/badge/arXiv-2612.33737-b31b1b.svg)](https://arxiv.org/abs/2612.33737)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-ffc107)](https://huggingface.co/HPAI-CS-BSC/FlowFloor)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)

</div>

Code for **FlowFloor**, a flow-matching model that generates VLSI floorplans on
the [FloorSet-Lite](https://github.com/IntelLabs/FloorSet) benchmark. It
handles all of FloorSet-Lite's constraint types: fixed-shape, preplaced,
boundary, cluster and multi-instantiation (MIB) blocks.

Each block is one **token**, a rectangle in normalized die coordinates:

```
(cx, cy, w, h)   # center x/y, width, height, in [0, 1]
```

A transformer predicts a velocity field that transports a sample from a
constraint-aware base distribution to a finished layout, conditioned on the
netlist connectivity, area budgets and placement constraints. Several
candidates are sampled per problem and the best one is picked by a
reference-free score. The numbers `FlowFloor_inference.py` reports come from
the raw model output; legalization is a separate, post-processing
step ([Legalization](#legalization-optional)).

<p align="center">
  <img src="flowfloor_denoising.gif" width="480"
       alt="FlowFloor turning a noisy initial layout into a floorplan over 50 ODE steps">
</p>

*Floorplan generation for FloorSet-Lite test circuit 40 (`config_61`):
50 midpoint steps from the constraint-aware prior
(t = 0) to the final layout (t = 1), best of 8 candidates. Colors mark
placement constraints (red cluster, olive boundary, green MIB, violet fixed,
blue preplaced, gray none); dashed outlines are the reference solution.*

The trained models are on the Hugging Face Hub:
[**HPAI-CS-BSC/FlowFloor**](https://huggingface.co/HPAI-CS-BSC/FlowFloor)
([Pretrained models](#pretrained-models)).

---

## Installation

Python 3.11 or newer.

```bash
git clone --recursive https://github.com/HPAI-CS-BSC/FlowFloor.git
cd FlowFloor
pip install -r requirements.txt
pip install "swanlab[dashboard]"            # optional, training-metric logging
pip install -r requirements-legalizer.txt   # optional, FlowFloor_legalize.py only
```

`FloorSet/` is a Git submodule ([below](#floorset)), so clone with
`--recursive`; in a clone made without it, run `git submodule update --init`.
GitHub's *Download ZIP* leaves submodules out, so use `git clone`. No
`PYTHONPATH` set-up is needed: the entry points work from any directory.

## Data

FloorSet-Lite is Intel Labs'
[FloorSet](https://github.com/IntelLabs/FloorSet) benchmark. The **test
partition** (the 100 benchmark circuits, needed for inference) comes from the
FloorSet GitHub repository, at the commit the submodule is pinned to:

```bash
mkdir -p data && cd data
wget https://github.com/IntelLabs/FloorSet/archive/62734a5c14fc50c963dfb994a02e6d4a67695aa1.tar.gz -O FloorSet.tar.gz
tar -xzf FloorSet.tar.gz --strip-components=1 FloorSet-62734a5c14fc50c963dfb994a02e6d4a67695aa1/LiteTensorDataTest && cd ..
```

This gives `data/LiteTensorDataTest/config_21` … `config_120`, where the shipped
configs read it.

The **training partition** (1M layouts, needed for training only) is not in the
FloorSet GitHub repository: FloorSet's own loader downloads it from Intel Labs'
Hugging Face dataset. To fetch it directly:

```bash
mkdir -p data && cd data
wget https://huggingface.co/datasets/IntelLabs/FloorSet/resolve/main/LiteTensorData_v2.tar.gz
tar -xzf LiteTensorData_v2.tar.gz && cd ..   # -> data/floorset_lite/worker_*/layouts*
```

## Pretrained models

The trained checkpoints are on the Hugging Face Hub at
[**`HPAI-CS-BSC/FlowFloor`**](https://huggingface.co/HPAI-CS-BSC/FlowFloor),
one per phase of the [training curriculum](#training). All three have the same
architecture (97.6M parameters):

| File | Training phase | Use it for |
|------|----------------|------------|
| `flow1.pt` | 1, from scratch | navigate the floorplan space with straight trajectories |
| `flow2_hpwl.pt` | 2, from phase 1 | wirelength-oriented sampling; ensemble member |
| `flow3_const.pt` | 3, from phase 2 | constraint-aware sampling; ensemble member |

```bash
pip install -U huggingface_hub     # the `hf` command needs a recent version
hf download HPAI-CS-BSC/FlowFloor flow3_const.pt --local-dir checkpoints
# all three: hf download HPAI-CS-BSC/FlowFloor --include "*.pt" --local-dir checkpoints
```

This places the model at `checkpoints/flow3_const.pt`, where the shipped
configs expect it. The [model card](https://huggingface.co/HPAI-CS-BSC/FlowFloor)
describes the checkpoint contents and the model.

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
candidates on all 100 test circuits, with the paper's selection weights. It
needs a GPU.

```bash
python FlowFloor_inference.py configs/FlowFloor_inference_all.yml
```

**See [`tutorial_inference.md`](tutorial_inference.md) for the full
walkthrough**: configuration, outputs, metrics, guidance, ensembles and
reproducibility.

## Flow analyses

Two scripts study the learned flow itself rather than the final layouts. Both
take the same `models:` list as inference and run on all 100 test circuits by
default.

| Script | Question | Main outputs |
|--------|----------|--------------|
| `FlowFloor_curvature.py` | How straight are the sampled trajectories, and how many ODE steps does a model need? Straightness estimators of Bansal et al. ([arXiv:2410.14949](https://arxiv.org/abs/2410.14949)), then a step-count sweep from the same noise. | `per_candidate.csv`, `sweep.csv`, `aggregated.json`, `plots/` |
| `FlowFloor_diversity.py` | Does the flow keep the topological variety of its base noise? Entropy of the transitively reduced constraint graphs over N candidates, generated vs base noise. | `per_sample.csv`, `k_curve.csv`, `aggregated.json`, `plots/` |

```bash
python FlowFloor_curvature.py                       # configs/FlowFloor_curvature.yml
python FlowFloor_diversity.py                       # configs/FlowFloor_diversity.yml
python FlowFloor_diversity.py --replot <run_dir>    # re-render the PDFs, no sampling
```

The defaults are sized for a GPU. Set `dataset.sample_indices` to a short list
for a quick run on a CPU.

## Legalization

FlowFloor's layouts are evaluated as generated. To turn them into
overlap-free floorplans, `FlowFloor_legalize.py` runs a convex legalizer over
the candidates a finished inference run saved. The legalizer enforces
non-overlap, die containment, block areas and the fixed and preplaced shapes
as hard constraints. MIB, cluster and boundary constraints are soft: a
legalized layout can still violate them, and FloorSet's `estimate_cost`
reports those violations.

```bash
pip install -r requirements-legalizer.txt
python FlowFloor_inference.py            # with save_results: true (the default)
# set input_run_dir in configs/FlowFloor_legalize.yml to that run's directory, then
python FlowFloor_legalize.py
```

One legalized candidate per circuit is selected with the same rule as
inference and scored with FloorSet's `estimate_cost`; each
`sample_XXXX/metrics.json` lists it next to the raw selection. The legalizer
(CasADi / IPOPT) was written by the authors of [CPUPC](https://github.com/jordicf/CPUPC) and is included in
`cpupc_legalizer/` with their credit. It runs on CPU.

## Training

The paper's model is trained in three phases. Each phase resumes from the
previous phase's best checkpoint and adds loss terms:

| Phase | Config | Model | Loss terms | Epochs |
|-------|--------|-------|------------|--------|
| 1 | `configs/FlowFloor_training_phase1.yml` | `flowfloor_flow1` | velocity | 120 |
| 2 | `configs/FlowFloor_training_phase2.yml` | `flowfloor_flow2_hpwl` | velocity + HPWL | 120 |
| 3 | `configs/FlowFloor_training_phase3.yml` | `flowfloor_flow3_const` | velocity + HPWL + block area + bounding-box area + overlap | 160 |

```bash
python FlowFloor_training.py configs/FlowFloor_training_phase1.yml
# set continual_learning.checkpoint_path in phase 2 to flowfloor_flow1's best_checkpoint.pt, then
python FlowFloor_training.py configs/FlowFloor_training_phase2.yml
# likewise for phase 3, with flowfloor_flow2_hpwl's best_checkpoint.pt
python FlowFloor_training.py configs/FlowFloor_training_phase3.yml

# multi-GPU
torchrun --nproc_per_node=4 FlowFloor_training.py configs/FlowFloor_training_phase1.yml
```

Each run writes `outputs/<model>_<timestamp>_<rand>/` with `best_checkpoint.pt`
(EMA weights), the loss curves and a report. A `best_checkpoint.pt` can be
passed directly to inference as `checkpoint_path`.

`base_noise.mode` in the training config selects the base distribution:
`informative` (the paper's constraint-aware prior, the default), or the
ablation arms `uniform` and `gaussian`. Inference samples each model from the
prior it was trained with; the three released checkpoints use `informative`.

---

## Repository layout

| Path | What it is |
|------|------------|
| `lite_floorplanning/` | **The core package** (below). |
| `FlowFloor_training.py` | Training entry point. |
| `FlowFloor_inference.py` | Inference entry point: best-of-K sampling over one or more models (single checkpoints and/or ensembles) on chosen test circuits, with metrics and figures. |
| `FlowFloor_curvature.py`, `FlowFloor_diversity.py` | Flow analyses: trajectory straightness and step count; topological diversity. |
| `FlowFloor_legalize.py` | Optional legalization and scoring of the candidates an inference run saved. |
| `configs/` | YAML configs: inference (the quick tutorial run and the paper-scale `FlowFloor_inference_all.yml`), the flow analyses, legalization, and the three training phases. |
| `cpupc_legalizer/` | The convex legalizer by the authors of [CPUPC](https://github.com/jordicf/CPUPC), and its FloorSet-Lite I/O. |
| `FloorSet/` | Git submodule: Intel Labs' FloorSet, whose cost function scores every layout (see below). |

The modules of `lite_floorplanning/`:

| Module | Contents |
|--------|----------|
| `dataset.py` | FloorSet tensors to block tokens, the 27-dim conditioning vector, train/test datasets, padding and attention masks |
| `models/` | the velocity-field transformer (`flow_model.py`, `layers.py`) and checkpoint ensembles (`ensemble.py`) |
| `geometry_utils.py` | the base distributions and the differentiable overlap, wirelength and area terms |
| `training.py` | the training loop (DDP, gradient accumulation, EMA, curriculum resumes) |
| `sampling.py` | batched ODE integration of the candidates of one circuit |
| `guidance.py` | the optional geometry guidance |
| `model_entries.py` | the `models:` config schema, checkpoint cache and seeded best-of-K pool |
| `proxy_score.py` | the reference-free selection score |
| `evaluation.py` | scoring with FloorSet's `estimate_cost`, plus continuous distance-to-legal metrics |
| `curvature.py`, `diversity.py` | the estimators behind the flow analyses |
| `inference_utils.py` | config loading, path resolution, model loading, seeding, run reports |
| `visualization.py` | loss curves, inference figures and the layout view |

## `FloorSet/`

A Git submodule of Intel Labs'
[FloorSet repository](https://github.com/IntelLabs/FloorSet), pinned to commit
`62734a5` and used unmodified under its own Apache-2.0 license
(`FloorSet/LICENSE`). FlowFloor **computes every metric** with its
`cost.estimate_cost`, which is the same at this commit as in the version the
paper's numbers were computed with. The floorplan views (`Layout_*.png`) are
drawn by `lite_floorplanning.visualization.visualize_lite`, adapted from
FloorSet's `visualize.py`; the changes are listed in its source.

## Citation

If you use FlowFloor in your research, please cite our paper:

```bibtex
@misc{albertibinimelis2026flowfloorflowmatchinginformed,
      title={FlowFloor: Flow Matching with Informed Initial Distribution and Curriculum Learning for VLSI Floorplanning}, 
      author={Miquel Alberti-Binimelis and Pablo Agustin Martin-Torres and Yilihamujiang Yimamu and Emanuele Parisi and Jose Fernando Nuñez and Blanca Llauradó and Axel Martin Romero Antolin and Roger Figueras Bagué and Jezabel Curbelo and Miquel Moreto and Dario Garcia-Gasulla and Francesc Moll and Jordi Cortadella and Gokcen Kestor},
      year={2026},
      eprint={2612.33737},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.33737}, 
}
```

## License

Apache-2.0, see [`LICENSE`](LICENSE). FloorSet, the `FloorSet/` submodule,
keeps its own Apache-2.0 license; `lite_floorplanning/visualization.py` adapts
two of its functions. `cpupc_legalizer/floorset_legalizer.py` is the work of
the authors of [CPUPC](https://github.com/jordicf/CPUPC). See [`NOTICE`](NOTICE).
