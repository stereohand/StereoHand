"""Attach synchronized right frames for stereo training and inference."""

import json
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
import numpy as np
import cv2
import torch
from .storage import read

TRAIN_DATASETS = frozenset({"egopro", "egostandard"})
INFERENCE_DATASETS = TRAIN_DATASETS | {"genhumanego"}


class StereoLoader:
    def __init__(self, base, manifests, io_threads=4):
        self.io_threads = io_threads
        self._executor = None
        self.base = base
        self.scene_specs = {}
        self.cache = OrderedDict()
        for p in manifests:
            m = json.loads(open(p).read())
            ds = m["dataset_name"]
            if ds not in INFERENCE_DATASETS:
                raise ValueError(f"Unsupported stereo dataset: {ds}")
            for s in m["scenes"]:
                self.scene_specs[(ds, s["name"])] = s

    def __getattr__(self, name):
        base = self.__dict__.get("base")
        if base is None:
            raise AttributeError(name)
        return getattr(base, name)

    def __len__(self):
        return len(self.base)

    def _scene(self, ds, seq):
        key = (ds, seq)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        prefix = self.scene_specs[key]["prefix"]
        if ds == "genhumanego":
            from .genhumanego import load_pair

            value = load_pair(self.scene_specs[key])
            self.cache[key] = value
            if len(self.cache) > 8:
                self.cache.popitem(last=False)
            return value
        right_prefix = self.scene_specs[key].get("right_prefix", prefix)
        meta = read(prefix + "/metadata.json")
        m = json.loads(meta)
        s = json.loads(read(right_prefix + "/stereo_metadata.json"))
        if not s.get("complete") or s["left_metadata_sha256"] != hashlib.sha256(meta).hexdigest():
            raise ValueError("Incomplete or stale stereo receipt: " + prefix)
        fs = {f["left_image"]: f for f in s["frames"]}
        if len(fs) != len(m["frames"]):
            raise ValueError("Stereo receipt frame count mismatch")
        self.cache[key] = (prefix, m, fs)
        if len(self.cache) > 8:
            self.cache.popitem(last=False)
        return self.cache[key]

    def _read_many(self, paths):
        # Construct S3 clients on the worker thread before sharing their connection pools.
        from .storage import client

        for path in paths:
            if ":" in path:
                client(path.split(":", 1)[0])
        if self.io_threads <= 1:
            return [read(p) for p in paths]
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=self.io_threads)
        return list(self._executor.map(read, paths))

    def attach(self, batch):
        right = []
        K = []
        T = []
        supports = []
        right_ids = []
        right_times = []
        for bi, (ds, seq) in enumerate(zip(batch["dataset_name"], batch["seq_name"])):
            ims = []
            ks = []
            ts = []
            sup = []
            rids = []
            rts = []
            if ds == "genhumanego":
                from .genhumanego import right_from_left, timestamp

                lm, rm, indices = self._scene(ds, seq)
                selected = batch["ids"][bi].tolist()
                if any(indices[int(i)] < 0 for i in selected):
                    raise ValueError("Unmatched stereo frame")
                payloads = self._read_many(
                    [
                        self.scene_specs[(ds, seq)]["right_prefix"]
                        + "/"
                        + rm["frames"][int(indices[int(i)])]["paths"]["image"]
                        for i in selected
                    ]
                )
                for ti, index in enumerate(batch["ids"][bi].tolist()):
                    if indices[int(index)] < 0:
                        raise ValueError("Sampled frame has no synchronized right image")
                    lf = lm["frames"][int(index)]
                    rf = rm["frames"][int(indices[int(index)])]
                    if lf["frame_id"] != int(batch["source_frame_ids"][bi, ti]):
                        raise ValueError("Left source frame identity mismatch")
                    if not np.allclose(
                        batch["intrinsics"][bi, ti].cpu().numpy(), lf["intrinsics"], atol=1e-4
                    ):
                        raise ValueError("Unexpected left image transform")
                    im = cv2.imdecode(np.frombuffer(payloads[ti], np.uint8), 1)
                    if (
                        im is None
                        or list(im.shape[:2]) != rf["image_size_hw"]
                        or tuple(im.shape[:2]) != tuple(batch["images"].shape[-2:])
                    ):
                        raise ValueError("Right image dimensions mismatch")
                    if rf.get("virtual_camera_source_coverage") != 1.0:
                        raise ValueError("Right source support must be explicitly complete")
                    ims.append(im[:, :, ::-1].copy())
                    ks.append(rf["intrinsics"])
                    ts.append(right_from_left(lf, rf))
                    sup.append(np.ones(im.shape[:2], dtype=bool))
                    rids.append(rf["frame_id"])
                    rts.append(timestamp(rf))
                right.append(np.stack(ims))
                K.append(ks)
                T.append(ts)
                supports.append(np.stack(sup))
                right_ids.append(rids)
                right_times.append(rts)
                continue
            prefix, m, frames = self._scene(ds, seq)
            right_prefix = self.scene_specs[(ds, seq)].get("right_prefix", prefix)
            payloads = self._read_many(
                [
                    right_prefix
                    + "/"
                    + frames[m["frames"][int(i)]["paths"]["image"]]["right_image"]
                    for i in batch["ids"][bi].tolist()
                ]
            )
            for ti, index in enumerate(batch["ids"][bi].tolist()):
                left = m["frames"][int(index)]
                f = frames[left["paths"]["image"]]
                assert f["left_source_frame_id"] == int(batch["source_frame_ids"][bi, ti])
                assert (
                    f["left_timestamp_ns"]
                    == left["source_paths"]["timestamp_ns"]
                    == f["right_timestamp_ns"]
                )
                data = payloads[ti]
                assert hashlib.sha256(data).hexdigest() == f["sha256"]
                im = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
                assert list(im.shape[:2]) == f["image_size_hw"] == list(batch["images"].shape[-2:])
                assert np.allclose(
                    batch["intrinsics"][bi, ti].numpy(), left["intrinsics"], atol=1e-4
                )
                ims.append(im[:, :, ::-1].copy())
                ks.append(f["right_intrinsics"])
                ts.append(f["T_right_from_left"])
                rids.append(f.get("right_source_frame_id", f["left_source_frame_id"]))
                rts.append(f["right_timestamp_ns"])
                c = f["right_source_calibration"]
                h, w = f["image_size_hw"]
                mx, my = cv2.initUndistortRectifyMap(
                    np.array(c["K"]).reshape(3, 3),
                    np.array(c.get("D", [])),
                    np.array(f["right_Q_from_source"]),
                    np.array(f["right_intrinsics"]),
                    (w, h),
                    cv2.CV_32FC1,
                )
                sup.append(
                    (mx >= 0) & (my >= 0) & (mx < int(c["width"]) - 1) & (my < int(c["height"]) - 1)
                )
            right.append(np.stack(ims))
            K.append(ks)
            T.append(ts)
            supports.append(np.stack(sup))
            right_ids.append(rids)
            right_times.append(rts)
        batch["right_images"] = (
            torch.from_numpy(np.stack(right)).permute(0, 1, 4, 2, 3).contiguous()
        )
        batch["right_intrinsics"] = torch.tensor(np.array(K), dtype=torch.float32)
        batch["T_right_from_left"] = torch.tensor(np.array(T), dtype=torch.float32)
        batch["right_support"] = torch.from_numpy(np.stack(supports))[:, :, None]
        batch["right_source_frame_ids"] = torch.tensor(right_ids, dtype=torch.int64)
        batch["right_timestamps_ns"] = torch.tensor(right_times, dtype=torch.int64)
        return batch

    def __iter__(self):
        for batch in self.base:
            yield self.attach(batch)


class StereoCollate:
    """Attach the right view in the same worker that loads the left sample.

    Collation stays on CPU; DataLoader pins the completed stereo batch afterwards.
    """

    def __init__(self, collate, manifests, io_threads=4):
        self.collate = collate
        self.stereo = StereoLoader(None, manifests, io_threads)

    def __call__(self, samples):
        return self.stereo.attach(self.collate(samples))


def build_stereo_loader(cfg, options, build_base_loader):
    """Apply StereoHand sampling and collation to the shared dataset loader."""
    from functools import partial
    import torch.distributed as dist
    from torch.utils.data import DataLoader
    from .sampling import VariableLengthBatchSampler, seed_stereo_worker

    base = build_base_loader(cfg)
    sampler = base.batch_sampler
    if options.get("random_num_views"):
        low, high = map(int, options["random_num_views"])
        if cfg.num_views != high:
            raise ValueError("num_views must equal maximum random N")
        base.dataset.fixed_num_images = -1
        sampler = VariableLengthBatchSampler(sampler, low, high, cfg.seed)
    for dataset in base.dataset.base_dataset.datasets:
        dataset.view_sampler_cfg["window_span_multiplier"] = options.get(
            "window_span_multiplier", [1, 4]
        )
    worker_options = (
        {"multiprocessing_context": "spawn", "prefetch_factor": 2} if base.num_workers else {}
    )
    return DataLoader(
        base.dataset,
        batch_sampler=sampler,
        num_workers=base.num_workers,
        pin_memory=True,
        persistent_workers=base.num_workers > 0,
        collate_fn=StereoCollate(base.collate_fn, cfg.dataset_jsons, options.get("io_threads", 4)),
        worker_init_fn=partial(
            seed_stereo_worker, seed=cfg.seed, rank=dist.get_rank() if dist.is_initialized() else 0
        ),
        **worker_options,
    )
