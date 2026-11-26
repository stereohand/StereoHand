# Training

Mask and MANO train separately, each with its own stereo fusion and branch
checkpoint. The training loop and target construction live in
`vendor/infinihand/training/`. StereoHand attaches the synchronized right eye
in `stereohand/data.py`; `stereohand/temporal_training.py`, `temporal.py`
and `temporal_warp.py` implement temporal supervision.

| Stage | Inputs and supervision | Entry point |
|---|---|---|
| Mask | Calibrated stereo, left-eye hand masks; BCE/Dice and optional detached temporal mask warping | `stereohand.train`, Mask config pair |
| MANO | Calibrated stereo, left-camera hand annotations; MANO and 2D/3D geometry losses, with optional temporal losses | `stereohand.train`, MANO config pair |
| Pi3 dense matching | Independent matching stage, 200k steps with global batch 64; inference loads the compatible `pi32` checkpoint | Matching trainer is not included in this checkout |

## Temporal fine-tuning

Install the package with `pip install -e '.[training,cloud]'` in the runtime
described in the [README](../README.md). Use the asset layout in
[Model assets](ASSETS.md) and the five prepared manifests
`egopro.json`, `egopro_body.json`, `egostandard.json`, `egostandard_body.json`
and `genhumanego.json`. These are training manifests with paired source
identities, calibration and hand labels. The smaller local inference JSON
is not a training manifest.

```bash
python scripts/prepare_temporal_configs.py \
  --assets /path/to/assets \
  --data /path/to/manifests \
  --storage-config /path/to/rclone.conf \
  --global-batch-size 32 --batch-size-per-gpu 2 \
  --output outputs/train_temporal

stage=mask  # or mano
stereohand-train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json" \
  --check-config

torchrun --standalone --nproc_per_node=16 -m stereohand.train \
  --config "outputs/train_temporal/${stage}.yaml" \
  --stereo-config "outputs/train_temporal/${stage}.json"
```

The last command assumes 16 GPUs on one node. For multiple nodes, use your
scheduler's torchrun rendezvous arguments. Set global batch to batch per GPU
times total rank count. Config preparation records paths only; it never copies
storage credentials. Keep local configs and checkpoints out of Git.

The templates match the paper's documented budget and input settings: 300k
steps per hand branch, global batch 32, 8–16 stereo pairs per sample, and
378 × 518 per eye. AdamW uses peak LR 1e-5, weight decay 0.01, 100-step warmup,
cosine decay to 5e-7, and gradient clipping 1.0. Hand boxes are expanded 1.5×,
sampled at 256 × 256, and the appearance encoder uses the central
256 × 192 region. These templates initialize from the recorded per-frame hand
checkpoints and run temporal fine-tuning; they are not a from-scratch recipe
or training receipts for the released weights. See [Temporal training](TEMPORAL_TRAINING.md)
for exact loss weights and the initial model/delta pairs. Fine-tuning starts
with a new optimizer; exact optimizer resume is not supported by this entry.

Inference accepts each branch's matching initialization and trained delta, or
its exported complete state. To export a complete hand branch, run
`python scripts/export_checkpoint.py --initial INIT --trained DELTA --output FULL`.
Do not point inference at a trainable-only delta without its initialization.
