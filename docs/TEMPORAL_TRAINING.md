# Pi3 temporal fine-tuning

This candidate adds training losses to the existing Pi3 Mask and MANO branches.
The backbone, matching checkpoint and SLAM are unchanged. The two heads retain
their separate checkpoints. Calibration does not update model parameters.

## Objective and units

The existing frame objective is preserved. New terms are averaged per valid
element, then per sample. All residuals use Smooth L1 with beta=1 **after**
normalization:

| JSON weight key | Residual | Normalization |
|---|---|---|
| `beta` | per-hand beta minus detached valid clip mean | 1 beta unit |
| `wrist_velocity` | predicted minus GT wrist velocity | 0.1 m/s |
| `wrist_acceleration` | predicted minus GT wrist acceleration | 1 m/s² |
| `joint_velocity` | predicted minus GT velocity of wrist-relative joints | 0.1 m/s |
| `rotation` | geodesic error of consecutive local finger rotations / dt | 1 rad/s |
| `excess_acceleration` | max(predicted wrist acceleration norm - GT norm - 0.5, 0) | 1 m/s² |
| `mask_warp` | destination soft mask minus detached warped source mask | 0.1 probability |

Temporal derivatives use recorded seconds and require positive intervals <=0.5 s.
There is no implicit FPS fallback. Missing GT hands break pairs/triples; they are
never compacted together. Predicted mask presence does not gate MANO supervision.
The N temporal slots are separate from the two simultaneous stereo eyes.

Where the complete clip has valid GT camera poses, both predictions and labels
are transformed with the same detached GT C2W. Otherwise supervised motion
residuals use image-camera coordinates and excess-acceleration regularization is
disabled. Predicted SLAM poses are not used for training these losses.

The mask branch reads GT MANO geometry as well as masks. A quarter-resolution CPU
reference rasterizer computes same-surface bidirectional correspondences with
perspective-correct barycentrics. Two-hand z-buffers reject self/inter-hand
occlusion; image bounds, both-frame mask labels, one-pixel mask erosion and source
depth agreement gate each correspondence. MANO basis is checked against labeled
joints. Correspondences are detached. Frame BCE/Dice prevent an all-empty temporal
solution. The dataset's masks are projected MANO masks: external-object occlusion
is only excluded when represented in the labels; this is not an RGB-observed
visibility guarantee. The reference rasterizer prioritizes correctness over speed.

## Trainer integration

Enable `temporal_loss` in the stereo/backbones JSON. Set
`mano_random_valid_hand: false` and both legacy `velocity_smooth_weight` and
`betas_consistency_weight` to zero. All valid hand slots are decoded, so memory use
can increase compared with the previous random-single-hand training.

Weights are provided under `temporal_loss.weights.mano` and `.mask`, or loaded
from `temporal_loss.weights_file`. Optional `temporal_initial_model` plus
`temporal_initial_checkpoint` initialize the frozen baseline plus trained delta.
This is a new fine-tune optimizer, not an exact continuation of old optimizer state.

`temporal_loss.warmup_steps=1000` linearly warms up new terms from the start of
fine-tuning. `temporal_*`, `temporal_*_weighted`, and `temporal_count_*` are criterion
diagnostics. The complete temporal objective is included in the existing
per-sample filtering and backward path. The original training source is untouched.

## Calibration protocol

Run `scripts/calibrate_temporal.py` with the stage YAML and stereo JSON.
`--coverage-all --batches 2` draws two real clips from each of the five dataset
manifests. It measures each raw loss and its gradient norm against all trainable
`stereo_fusion` parameters, using the same parameters for the frame objective.
Per-term budgets are 1.5%, 2%, 2%, 2.5%, 1.5%, 0.5% for MANO and 10% for mask.
The median suggested weight across clips is conservatively rescaled so the sum
of individual temporal gradient norms is at most 10% of the frame gradient norm
on the measured clips. This is an initialization, not a learned optimal weight
or a guarantee for unseen data. Do not transfer the numeric weights to differently
normalized loss definitions.

Validation requires finite real forward/backward, nonzero valid supervision,
and the production trainer's optimizer path. Quality still requires fine-tuning
and evaluation without SG5 on disjoint sequences: MPJPE, wrist z error,
acceleration error, mask IoU, missed/false-positive hands and edge-hand subsets.

## Calibrated initial coefficients (2026-11-05)

Pi3 MANO step 180000 and Mask step 300000, 10 clips per stage, two clips from
each of EgoPro, EgoPro-body, EgoStandard, EgoStandard-body and GenHumanEgo:

| Stage | Term | Coefficient |
|---|---|---:|
| MANO | beta | 0.0343729568 |
| MANO | wrist velocity | 0.00211776363 |
| MANO | wrist acceleration | 0.000781353432 |
| MANO | relative joint velocity | 0.0126914426 |
| MANO | SO(3) relative rotation | 0.000767515283 |
| MANO | excess acceleration | 0.000194974417 |
| Mask | bidirectional surface warp | 0.0240186820 |

Exact coefficients and normalization are in `configs/temporal/weights.json`.
The templates resolve local asset, manifest and storage paths before launching.
Temporal losses warm up over 1000 steps; the optimizer learning-rate warmup is
100 steps. The templates default to global batch 32 as described in the paper;
use an explicit batch size of 16 to reproduce the earlier v0.2 launch setup.

```bash
python scripts/prepare_temporal_configs.py \
  --assets /path/to/assets \
  --data /path/to/manifests \
  --storage-config /path/to/rclone.conf \
  --output outputs/temporal_train \
  --global-batch-size 32 --batch-size-per-gpu 2

export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
torchrun --standalone --nproc_per_node=16 -m stereohand.train \
  --config outputs/temporal_train/mano.yaml \
  --stereo-config outputs/temporal_train/mano.json
```

Replace `mano` with `mask` for the separate mask fine-tune. The manifest directory
contains `egopro.json`, `egopro_body.json`, `egostandard.json`,
`egostandard_body.json` and `genhumanego.json`. The resolver writes a fresh
configuration directory and references the storage configuration by path.
Use a matching number of ranks: global batch equals batch per GPU times the total
number of GPUs. The example above assumes all 16 ranks are on the same node.
Batch 2 per GPU can require more memory than the historical batch 1 per GPU.

The v0.2 inference comparison uses MANO 85k and Mask 30k fine-tune snapshots.
Their 150-frame measurements are listed in [RELEASE_V02.md](RELEASE_V02.md).
