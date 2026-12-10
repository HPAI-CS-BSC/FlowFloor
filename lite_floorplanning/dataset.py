"""FloorSet-Lite datasets and the per-block conditioning features.

Every block becomes one token of 4 normalized coordinates ``(cx, cy, w, h)``,
conditioned on a ``BLOCK_FEAT_DIM``-vector built by ``compute_block_features``.
Several modules index that vector positionally (``geometry_utils``' noise prior,
the constraint-dropout slice in ``training``), so the layout below is the
contract they all share. Use the ``FEAT_*`` constants rather than raw indices.

    idx  0- 3  b2b  edge stats  (sum, count, max, mean of the block's weights)
    idx  4- 7  p2b  edge stats  (same four, over pin-to-block edges)
    idx  8- 9  weighted centroid of the block's pins, in [0, 1] die coords
    idx 10     target area, normalized by die area
    idx 11-12  fixed / preplaced flags        (see PLACEMENT_FIXED_PRE_DIM)
    idx 13-17  MIB group one-hot              (idx 13 = "no group")
    idx 18-22  cluster group one-hot          (idx 18 = "no group")
    idx 23-26  boundary edges, multi-hot      (left, right, top, bottom)
"""

import os
import glob
import warnings
from typing import Dict, List

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


PLACEMENT_CONSTRAINT_GROUP_SLOTS = 4  # mib / cluster group ids 1..4 (class 0 = not in a group)
# Fixed/preplaced joint 2-vector: [0,0] neither; [1,0] fixed only; [1,1] fixed+preplaced (preplaced implies fixed)
PLACEMENT_FIXED_PRE_DIM = 2
PLACEMENT_OH_MIB = 1 + PLACEMENT_CONSTRAINT_GROUP_SLOTS  # none + 4 groups
PLACEMENT_OH_CLUSTER = 1 + PLACEMENT_CONSTRAINT_GROUP_SLOTS
# Boundary: same bitmask as FloorSet/utils.check_boundary_const (keys 1,2,4,8 are edges; 5,6,9,10 are
# corners with 5=1|4, 6=2|4, 9=1|8, 10=2|8). Four bits are multi-hot edge indicators, not a 1-of-K over
# named shapes — e.g. top-left (5) is exactly L=1 and T=1, so corners are captured.
PLACEMENT_OH_BOUNDARY = 4
PLACEMENT_CONSTRAINT_FEAT_DIM = (
    PLACEMENT_FIXED_PRE_DIM
    + PLACEMENT_OH_MIB
    + PLACEMENT_OH_CLUSTER
    + PLACEMENT_OH_BOUNDARY
)

# Named positions in the block-feature vector (see the module docstring).
FEAT_P2B_COUNT = 5                  # number of pin-to-block edges (> 0: block has pins)
FEAT_PIN_CENTROID = slice(8, 10)    # weighted pin centroid (x, y)
FEAT_AREA = 10                      # normalized target area
FEAT_CONSTRAINTS = 11               # first placement-constraint feature
FEAT_FIXED = FEAT_CONSTRAINTS
FEAT_PREPLACED = FEAT_CONSTRAINTS + 1
FEAT_MIB_ONEHOT = FEAT_CONSTRAINTS + PLACEMENT_FIXED_PRE_DIM   # + g -> MIB group g (0 = none)
FEAT_CLUSTER_ONEHOT = FEAT_MIB_ONEHOT + PLACEMENT_OH_MIB       # + g -> cluster group g (0 = none)
FEAT_BOUNDARY = FEAT_CLUSTER_ONEHOT + PLACEMENT_OH_CLUSTER     # + 0..3 -> left, right, top, bottom

# 11 connectivity/area features + 16 placement-constraint features = 27
BLOCK_FEAT_DIM = FEAT_CONSTRAINTS + PLACEMENT_CONSTRAINT_FEAT_DIM


def die_size_from_pins(pins_pos: torch.Tensor):
    """FloorSet places the terminal pins on the die outline, so the die extent
    is the max pin coordinate on each axis. Returns ``(die_w, die_h,
    pins_pos_norm)`` with the pins rescaled to ``[0, 1]`` die coordinates."""
    die_w = torch.max(pins_pos[:, 0]).item()
    die_h = torch.max(pins_pos[:, 1]).item()
    pins_pos_norm = pins_pos.clone().float()
    pins_pos_norm[:, 0] /= die_w
    pins_pos_norm[:, 1] /= die_h
    return die_w, die_h, pins_pos_norm


def build_block_adj_matrix(b2b_connectivity: torch.Tensor, n_blocks: int) -> torch.Tensor:
    """
    Build a (n_blocks, n_blocks) boolean adjacency matrix from FloorSet b2b edges,
    with the diagonal set (a block always attends to itself).

    `b2b_connectivity` rows: [src, dst, weight], where src/dst are 0-indexed block ids.
    Negative ids are padding and are ignored.
    """
    adj = torch.zeros((n_blocks, n_blocks), dtype=torch.bool)
    src = b2b_connectivity[:, 0].long()
    dst = b2b_connectivity[:, 1].long()
    valid = (src >= 0) & (dst >= 0) & (src < n_blocks) & (dst < n_blocks)
    src, dst = src[valid], dst[valid]
    adj[src, dst] = True
    adj[dst, src] = True
    adj.fill_diagonal_(True)
    return adj


def compute_block_features(
    b2b_connectivity: torch.Tensor,
    p2b_connectivity: torch.Tensor,
    pins_pos_norm: torch.Tensor,
    n_blocks: int,
    area_target_norm: torch.Tensor,
    placement_constraints: torch.Tensor,
) -> torch.Tensor:
    """Per-block conditioning vector, ``(n_blocks, BLOCK_FEAT_DIM)``. See the
    module docstring for the index layout."""
    feats = torch.zeros(n_blocks, BLOCK_FEAT_DIM, dtype=torch.float32)

    # Median over BOTH b2b and p2b edge weights: removes the per-layout absolute
    # weight scale while leaving the b2b-vs-p2b ratio intact.
    w_div = torch.cat([b2b_connectivity[:, 2], p2b_connectivity[:, 2]]).float().median().clamp(min=1e-12)

    src = b2b_connectivity[:, 0].long()
    dst = b2b_connectivity[:, 1].long()
    w = b2b_connectivity[:, 2].float()
    valid = (src >= 0) & (dst >= 0) & (src < n_blocks) & (dst < n_blocks)
    # Each b2b edge contributes to both endpoints
    idx = torch.cat([src[valid], dst[valid]], dim=0)
    ww = torch.cat([w[valid], w[valid]], dim=0) / w_div
    sum_w = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, idx, ww)
    cnt = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, idx, torch.ones_like(ww))
    max_w = torch.zeros(n_blocks, dtype=torch.float32).scatter_reduce_(0, idx, ww, reduce="amax")
    mean_w = torch.where(cnt > 0, sum_w / cnt.clamp(min=1), torch.zeros_like(sum_w))
    feats[:, 0] = sum_w
    feats[:, 1] = cnt
    feats[:, 2] = max_w
    feats[:, 3] = mean_w

    pin_idx = p2b_connectivity[:, 0].long()
    blk = p2b_connectivity[:, 1].long()
    w = p2b_connectivity[:, 2].float()
    valid = (pin_idx >= 0) & (blk >= 0) & (blk < n_blocks)
    pin_idx = pin_idx[valid].clamp(0, pins_pos_norm.size(0) - 1)
    blk = blk[valid]
    w = w[valid] / w_div  # same shared divisor as b2b
    sum_w = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, blk, w)
    cnt = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, blk, torch.ones_like(w))
    max_w = torch.zeros(n_blocks, dtype=torch.float32).scatter_reduce_(0, blk, w, reduce="amax")
    mean_w = torch.where(cnt > 0, sum_w / cnt.clamp(min=1), torch.zeros_like(sum_w))

    pin_pos = pins_pos_norm[pin_idx].float()  # (E, 2)
    sum_wx = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, blk, w * pin_pos[:, 0])
    sum_wy = torch.zeros(n_blocks, dtype=torch.float32).scatter_add_(0, blk, w * pin_pos[:, 1])
    denom = sum_w.clamp(min=1e-8)

    feats[:, 4] = sum_w
    feats[:, 5] = cnt
    feats[:, 6] = max_w
    feats[:, 7] = mean_w
    feats[:, 8] = torch.where(cnt > 0, sum_wx / denom, torch.zeros_like(sum_wx))
    feats[:, 9] = torch.where(cnt > 0, sum_wy / denom, torch.zeros_like(sum_wy))

    feats[:, FEAT_AREA] = area_target_norm[:n_blocks].float()

    pc = placement_constraints[:n_blocks].float()
    fixed = pc[:, 0]
    preplaced = pc[:, 1]
    mib_raw = pc[:, 2]
    cluster_raw = pc[:, 3]
    for name, raw in (("multi-instantiation", mib_raw), ("cluster", cluster_raw)):
        if (raw > PLACEMENT_CONSTRAINT_GROUP_SLOTS).any():
            warnings.warn(
                f"{name} group id exceeds PLACEMENT_CONSTRAINT_GROUP_SLOTS "
                f"({PLACEMENT_CONSTRAINT_GROUP_SLOTS}); max id seen is {int(raw.max().item())}. "
                "Values will be clamped.",
                UserWarning,
                stacklevel=2,
            )
    mib = mib_raw.long().clamp(0, PLACEMENT_CONSTRAINT_GROUP_SLOTS)
    cluster = cluster_raw.long().clamp(0, PLACEMENT_CONSTRAINT_GROUP_SLOTS)
    bound = pc[:, 4].long().clamp(min=0)

    on_pre = (preplaced != 0).float()
    on_fix = (fixed != 0).float()
    # [fixed, preplaced]: [0,0] none; [1,0] fixed only; [1,1] both (preplaced-only is treated as [1,1])
    feats[:, FEAT_FIXED] = torch.maximum(on_fix, on_pre)
    feats[:, FEAT_PREPLACED] = on_pre

    feats[:, FEAT_MIB_ONEHOT:FEAT_MIB_ONEHOT + PLACEMENT_OH_MIB] = \
        F.one_hot(mib, num_classes=PLACEMENT_OH_MIB).float()
    feats[:, FEAT_CLUSTER_ONEHOT:FEAT_CLUSTER_ONEHOT + PLACEMENT_OH_CLUSTER] = \
        F.one_hot(cluster, num_classes=PLACEMENT_OH_CLUSTER).float()

    # Multi-hot, not 1-of-K: a corner constraint sets two bits (see the
    # PLACEMENT_OH_BOUNDARY note above and FloorSet/utils.py).
    for k, bit in enumerate((1, 2, 4, 8)):  # left, right, top, bottom
        feats[:, FEAT_BOUNDARY + k] = ((bound & bit) != 0).float()

    return feats


def build_null_block_features() -> torch.Tensor:
    """Hand-crafted CFG null token, shape (BLOCK_FEAT_DIM,).

    Every slot is strictly outside its field's valid range, so the token never
    coincides with any real block:
      - idx 0-7  (b2b+pin stats, valid [0, inf)): -1.0
      - idx 8-26 (centroid & area in [0,1]; fixed/preplaced, mib, cluster,
                 boundary in {0,1}): 2.0
    """
    null = torch.empty(BLOCK_FEAT_DIM, dtype=torch.float32)
    null[0:8] = -1.0
    null[8:BLOCK_FEAT_DIM] = 2.0
    return null


def rects_from_floorset_solution(fp_sol: torch.Tensor, die_w: float, die_h: float) -> torch.Tensor:
    """FloorSet-Lite training labels ``(n_blocks, 4)`` as ``[w, h, x, y]`` (x, y =
    lower-left corner, absolute units) -> normalized ``(cx, cy, w, h)`` tokens."""
    w, h, x, y = fp_sol.double().unbind(-1)
    rects = torch.stack([(x + 0.5 * w) / die_w, (y + 0.5 * h) / die_h, w / die_w, h / die_h], dim=-1)
    return rects.float()


class FloorplanDatasetLite(Dataset):
    """
    FloorSet-Lite training partition, one token per block.

    ``ds_root`` is the extracted ``floorset_lite/`` directory: ``worker_<i>/``
    subdirectories of ``layouts*`` shards, each holding ``LAYOUTS_PER_SHARD``
    layouts of identical size (so no shard carries padding).

    Each sample returns:
      - rects: (n_blocks, 4) normalized (cx, cy, w, h)
      - block_features: (n_blocks, BLOCK_FEAT_DIM), incl. one-hot placement constraints
      - adj_matrix: (n_blocks, n_blocks) bool adjacency (block-level)
      - area_targets: (n_blocks,) normalized by die area
      - placement_constraints, b2b_connectivity, p2b_connectivity, pins_pos_norm
    """

    LAYOUTS_PER_SHARD = 112
    N_WORKERS = 100

    def __init__(self, ds_root: str):
        super().__init__()

        # Shards in glob order within each worker directory, as in the runs
        # behind the paper. glob does not sort, so this order is the
        # filesystem's, and the seeded train/val split follows it.
        self.all_files: List[str] = []
        for worker_idx in range(self.N_WORKERS):
            self.all_files.extend(glob.glob(os.path.join(ds_root, f"worker_{worker_idx}/layouts*")))
        if not self.all_files:
            raise FileNotFoundError(f"No FloorSet-Lite shards found under {ds_root}/worker_*/layouts*")

        # Single-slot cache: consecutive indices fall in the same shard, so
        # sequential access pays one torch.load per shard instead of per item.
        self._cached_file_idx = -1
        self._cached_contents = None

    def __len__(self) -> int:
        return len(self.all_files) * self.LAYOUTS_PER_SHARD

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        file_idx, layout_idx = divmod(idx, self.LAYOUTS_PER_SHARD)
        if file_idx != self._cached_file_idx:
            self._cached_contents = torch.load(self.all_files[file_idx], weights_only=False)
            self._cached_file_idx = file_idx

        contents = self._cached_contents

        area_target = contents[0][layout_idx][:, 0]  # (n_blocks,)
        placement_constraints = contents[0][layout_idx][:, 1:]  # (n_blocks, 5)
        b2b_connectivity = contents[1][layout_idx]  # (n_b2b, 3)
        p2b_connectivity = contents[2][layout_idx]  # (n_p2b, 3)
        pins_pos = contents[3][layout_idx]  # (n_pins, 2)
        fp_sol = contents[5][layout_idx]  # (n_blocks, 4) [w, h, x, y]

        die_w, die_h, pins_pos_norm = die_size_from_pins(pins_pos)
        die_area = die_w * die_h
        n_blocks = fp_sol.size(0)

        area_target_norm = (area_target / die_area).float()
        block_features = compute_block_features(
            b2b_connectivity, p2b_connectivity, pins_pos_norm, n_blocks, area_target_norm, placement_constraints
        )

        return {
            "rects": rects_from_floorset_solution(fp_sol, die_w, die_h),
            "num_blocks": n_blocks,
            "adj_matrix": build_block_adj_matrix(b2b_connectivity, n_blocks),
            "block_features": block_features,
            "area_targets": area_target_norm,
            "placement_constraints": placement_constraints,
            "b2b_connectivity": b2b_connectivity,
            "p2b_connectivity": p2b_connectivity,
            "pins_pos_norm": pins_pos_norm,
        }


class FloorplanDatasetLiteTest(Dataset):
    """FloorSet-Lite test partition: the 100 published benchmark circuits, one
    per ``config_<i>/`` directory (``litedata_<j>.pth`` + ``litelabel_<j>.pth``).
    Each item is ``{"input", "label"}`` of raw FloorSet tensors;
    ``evaluation.prepare_test_sample`` turns that into tokens. With the standard
    partition, index ``i`` is ``config_{21 + i}``.
    """

    CONFIG_RANGE = range(21, 121)
    IDENTIFIER_RANGE = range(1, 11)

    def __init__(self, ds_root: str):
        # Only complete (input, label) pairs are indexed, so the two lists stay aligned.
        self.all_input_files = []
        self.all_label_files = []
        for config_idx in self.CONFIG_RANGE:
            config_dir = os.path.join(ds_root, f"config_{config_idx}")
            for identifier in self.IDENTIFIER_RANGE:
                input_file = os.path.join(config_dir, f"litedata_{identifier}.pth")
                label_file = os.path.join(config_dir, f"litelabel_{identifier}.pth")
                if os.path.isfile(input_file) and os.path.isfile(label_file):
                    self.all_input_files.append(input_file)
                    self.all_label_files.append(label_file)

    def __len__(self):
        return len(self.all_input_files)

    def __getitem__(self, idx):
        # Each file holds a single layout, so there is nothing worth caching.
        inputs = torch.load(self.all_input_files[idx], weights_only=False)[0]
        labels = torch.load(self.all_label_files[idx], weights_only=False)[0]

        area_target = inputs[0][:, 0]
        placement_constraints = inputs[0][:, 1:]
        b2b_connectivity, p2b_connectivity, pins_pos = inputs[1], inputs[2], inputs[3]
        metrics_sol, fp_sol = labels[0], labels[1]

        input_data = (area_target, b2b_connectivity, p2b_connectivity, pins_pos, placement_constraints)
        label_data = (fp_sol, metrics_sol)
        return {"input": input_data, "label": label_data}


def build_grad_mask(placement_constraints: torch.Tensor) -> torch.Tensor:
    """
    Build a float mask of shape (*batch, N, 4) that is 0 where a coordinate is
    immutable and 1 where it is free to move.

    placement_constraints: (..., N, C) where col 0 = fixed flag, col 1 = preplaced flag.
      - fixed:     w and h are frozen  (cols 2-3 zeroed)
      - preplaced: cx, cy, w, h frozen (all 4 cols zeroed)
    """
    fixed_flag = placement_constraints[..., 0] > 0.5
    preplaced_flag = placement_constraints[..., 1] > 0.5
    mask = torch.ones(*placement_constraints.shape[:-1], 4,
                      dtype=torch.float32, device=placement_constraints.device)
    mask[..., 2:].masked_fill_((fixed_flag | preplaced_flag).unsqueeze(-1), 0.0)
    mask[..., :2].masked_fill_(preplaced_flag.unsqueeze(-1), 0.0)
    return mask


class FloorplanCollate:
    """
    Pads per-sample block tokens to ``max_blocks`` and builds the masks:
    ``padd_mask`` (1 = real block), ``att_gsa_mask`` / ``att_rca_mask``
    (``True`` = attention blocked; gsa blocks only padding, rca additionally
    blocks non-neighbours) and ``grad_mask`` (see ``build_grad_mask``).
    Connectivity stays a per-sample list, since edge counts differ.
    """

    def __init__(self, max_blocks: int = 120, max_pins: int = 500):
        self.max_blocks = max_blocks
        self.max_pins = max_pins

    def __call__(self, batch: List[Dict]) -> Dict[str, torch.Tensor]:
        batch_size = len(batch)

        b_rects = torch.zeros((batch_size, self.max_blocks, 4), dtype=torch.float32)
        b_block_feats = torch.zeros((batch_size, self.max_blocks, BLOCK_FEAT_DIM), dtype=torch.float32)
        b_padd_mask = torch.zeros((batch_size, self.max_blocks), dtype=torch.float32)
        b_placement_constraints = torch.zeros((batch_size, self.max_blocks, 5), dtype=torch.float32)

        b_gsa_mask = torch.ones((batch_size, self.max_blocks, self.max_blocks), dtype=torch.bool)
        b_rca_mask = torch.ones((batch_size, self.max_blocks, self.max_blocks), dtype=torch.bool)

        area_targets_list = []
        b2b_connectivity_list = []
        p2b_connectivity_list = []
        b_pins_pos_norm = torch.zeros((batch_size, self.max_pins, 2), dtype=torch.float32)

        for i, sample in enumerate(batch):
            n = min(int(sample["num_blocks"]), self.max_blocks)

            b_rects[i, :n] = sample["rects"][:n]
            b_block_feats[i, :n] = sample["block_features"][:n]
            b_padd_mask[i, :n] = 1.0
            b_placement_constraints[i, :n] = sample["placement_constraints"][:n].float()

            b_gsa_mask[i, :n, :n] = False

            # adj_matrix has its diagonal set: a block always attends to itself.
            b_rca_mask[i, :n, :n] = ~sample["adj_matrix"][:n, :n]

            area_targets_list.append(sample["area_targets"][:n])
            b2b_connectivity_list.append(sample["b2b_connectivity"])
            p2b_connectivity_list.append(sample["p2b_connectivity"])
            pins = sample["pins_pos_norm"]
            k = min(int(pins.size(0)), self.max_pins)
            b_pins_pos_norm[i, :k] = pins[:k]

        b_grad_mask = build_grad_mask(b_placement_constraints)

        return {
            "rects": b_rects,
            "block_features": b_block_feats,
            "area_targets": area_targets_list,
            "padd_mask": b_padd_mask,
            "att_gsa_mask": b_gsa_mask,
            "att_rca_mask": b_rca_mask,
            "b2b_connectivity": b2b_connectivity_list,
            "p2b_connectivity": p2b_connectivity_list,
            "pins_pos_norm_batched": b_pins_pos_norm,
            "placement_constraints": b_placement_constraints,
            "grad_mask": b_grad_mask,
        }
