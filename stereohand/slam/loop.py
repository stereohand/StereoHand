"""Left-image retrieval, one joint Pi3 verification batch, transactional loop BA.

The 3+13 tracking path is untouched. Retrieval uses SALAD, as in M3. All
candidate stereo pairs share ONE additional Pi3 decode per queried keyframe.
Frozen canonical pointmaps remain the graph geometry; fresh pointmaps are used
only to initialize correspondence search across a potentially drifting loop.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class LoopConfig:
    topk: int = 3
    exclude_recent: int = 12
    coverage: float = 0.1
    pnp_inlier_ratio: float = 0.5
    reprojection_px: float = 3.0
    rotation_deg: float = 5.0
    translation_m: float = 0.05

    def __post_init__(self):
        if not 1 <= self.topk <= 15 or self.exclude_recent < 1:
            raise ValueError("Require 1..15 candidates and a positive temporal exclusion")
        if not 0 < self.coverage <= 1 or not 0 < self.pnp_inlier_ratio <= 1:
            raise ValueError("Invalid coverage or inlier threshold")


class LeftDatabase:
    """Exact L2 retrieval with append-only storage and bounded query scratch.

    The distance arithmetic and temporal exclusion match the reference. We
    avoid stacking the history on every query and sort only the requested
    candidates; equal-distance ties retain insertion order.
    """

    def __init__(self, config):
        self.config = config
        self.ids = []
        self._vectors = None
        self._scratch = None

    @property
    def descriptors(self):
        return [] if self._vectors is None else self._vectors[: len(self.ids)]

    def _reserve(self, dimension):
        count = len(self.ids)
        if self._vectors is None:
            self._vectors = np.empty((64, dimension), dtype=np.float32)
            # SALAD has 8448 dimensions; this caps subtraction scratch at 4 MiB.
            rows = max(1, min(256, (4 * 1024**2) // (dimension * 4)))
            self._scratch = np.empty((rows, dimension), dtype=np.float32)
        elif count == len(self._vectors):
            larger = np.empty((2 * count, dimension), dtype=np.float32)
            larger[:count] = self._vectors
            self._vectors = larger

    def update(self, fid, descriptor, blocked=()):
        if self.ids and fid <= self.ids[-1]:
            raise ValueError("Keyframes must be inserted once, in temporal order")
        vector = np.asarray(descriptor, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(vector).all() or not np.isfinite(norm) or norm < 1e-8:
            raise ValueError("Invalid retrieval descriptor")
        vector = vector / norm
        if self._vectors is not None and vector.shape != self._vectors.shape[1:]:
            raise ValueError("Descriptor dimensions changed")
        self._reserve(len(vector))
        end = max(0, len(self.ids) - self.config.exclude_recent)
        allowed = np.ones(end, dtype=bool)
        blocked = set(blocked)
        if blocked:
            allowed = np.fromiter((fid not in blocked for fid in self.ids[:end]), bool, count=end)
        result = []
        if allowed.any():
            distance = np.full(end, np.inf, dtype=np.float32)
            for start in range(0, end, len(self._scratch)):
                stop = min(end, start + len(self._scratch))
                if not allowed[start:stop].any():
                    continue
                work = self._scratch[: stop - start]
                np.subtract(self._vectors[start:stop], vector, out=work)
                distance[start:stop] = np.linalg.norm(work, axis=1)
            distance[~allowed] = np.inf
            k = min(self.config.topk, int(allowed.sum()))
            cutoff = np.partition(distance, k - 1)[k - 1]
            # Include the earliest boundary ties, then order by distance/index.
            chosen = np.flatnonzero(distance < cutoff)
            ties = np.flatnonzero(distance == cutoff)[: k - len(chosen)]
            chosen = np.concatenate((chosen, ties))
            chosen = chosen[np.lexsort((chosen, distance[chosen]))]
            result = [{"frame": self.ids[i], "distance": float(distance[i])} for i in chosen]
        self._vectors[len(self.ids)] = vector
        self.ids.append(fid)
        return result


def _unique_pixel_count(pixels):
    """Count rounded (u,v) pairs exactly using collision-free packed keys.

    Sorting scalar keys avoids NumPy's structured two-column sort. The fallback
    preserves the old int64 semantics even for extreme projected coordinates.
    Negative coordinates are retained: clipping would change the coverage gate.
    """
    xy = np.rint(pixels).astype(np.int64)
    if not len(xy):
        return 0
    if xy.min() < -(2**31) or xy.max() > 2**31 - 1:
        return len(np.unique(xy, axis=0))
    packed = np.ascontiguousarray(xy, dtype=np.int32).view(np.int64).reshape(-1)
    return len(np.unique(packed))


def verify_pair(factors, K, E, log_scales, image_hw, config):
    """Verify both eyes and directions using CURRENT metric graph scales.

    Input eye indices are [query L, query R, candidate L, candidate R]. Return
    only PnP inliers; a failed check returns no factors and cannot affect the graph.
    """
    from .dense_rig import Factor

    directions = ((0, 2), (1, 3), (2, 0), (3, 1))
    by = {(f.source, f.target): f for f in factors}
    area = int(image_hw[0] * image_hw[1])
    minimum = max(32, int(np.ceil(config.coverage * area)))
    transforms, filtered, checks = [], [], []
    K, E, log_scales = [
        x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)
        for x in (K, E, log_scales)
    ]
    if not all(np.isfinite(x).all() for x in (K, E, log_scales)):
        return [], {"accepted": False, "reason": "nonfinite_calibration_or_scale"}
    K64 = K.astype(np.float64, copy=False)
    for s, t in directions:
        if (s, t) not in by or len(by[s, t].data) < minimum:
            return [], {"accepted": False, "reason": "insufficient_bidirectional_coverage"}
        data = by[s, t].data.detach().cpu().numpy()
        xyz = data[:, :3].astype(np.float64) * np.exp(float(log_scales[s]))
        uv = data[:, 3:5].astype(np.float64)
        if not np.isfinite(xyz).all() or not np.isfinite(uv).all():
            return [], {"accepted": False, "reason": "nonfinite_correspondence"}
        ix = np.linspace(0, len(xyz) - 1, min(4096, len(xyz)), dtype=int)
        cv2.setRNGSeed(123)
        ok, r, trans, inliers = cv2.solvePnPRansac(
            xyz[ix],
            uv[ix],
            K64[t],
            None,
            iterationsCount=1000,
            reprojectionError=config.reprojection_px,
            confidence=0.999,
            flags=cv2.SOLVEPNP_EPNP,
        )
        ratio = 0.0 if inliers is None else len(inliers) / len(ix)
        if not ok or ratio < config.pnp_inlier_ratio:
            return [], {"accepted": False, "reason": "pnp_inlier_ratio", "ratio": ratio}
        fit = ix[inliers[:, 0]]
        ok, r, trans = cv2.solvePnP(
            xyz[fit], uv[fit], K64[t], None, r, trans, True, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok or not np.isfinite(r).all() or not np.isfinite(trans).all():
            return [], {"accepted": False, "reason": "pnp_refinement_failed"}
        R = cv2.Rodrigues(r)[0]
        target_xyz = xyz @ R.T + trans.reshape(1, 3)
        projected = target_xyz @ K[t].T
        pixel_error = np.linalg.norm(
            projected[:, :2] / np.maximum(projected[:, 2:], 1e-9) - uv, axis=1
        )
        keep = (target_xyz[:, 2] > 0.01) & (pixel_error <= config.reprojection_px)
        # Unique coverage cannot exceed the number of retained observations.
        if keep.sum() < minimum or keep.mean() < config.pnp_inlier_ratio:
            return [], {"accepted": False, "reason": "insufficient_inlier_coverage"}
        # Prevent many-to-one matches from passing as broad image coverage.
        source_uv = xyz @ K[s].T
        source_uv = source_uv[:, :2] / np.maximum(source_uv[:, 2:], 1e-9)
        source_count = _unique_pixel_count(source_uv[keep])
        target_count = _unique_pixel_count(uv[keep])
        if min(source_count, target_count) < minimum or keep.mean() < config.pnp_inlier_ratio:
            return [], {"accepted": False, "reason": "insufficient_inlier_coverage"}
        camera_transform = np.eye(4)
        camera_transform[:3, :3], camera_transform[:3, 3] = R, trans[:, 0]
        transforms.append(np.linalg.inv(E[t]) @ camera_transform @ E[s])
        filtered.append(
            Factor(s, t, by[s, t].data[torch.as_tensor(keep, device=by[s, t].data.device)])
        )
        checks.append(
            {
                "source": s,
                "target": t,
                "observations": len(data),
                "inliers": int(keep.sum()),
                "source_coverage": source_count / area,
                "target_coverage": target_count / area,
                "pnp_sample_inlier_ratio": ratio,
            }
        )
    deltas = (
        transforms[0] @ np.linalg.inv(transforms[1]),
        transforms[2] @ np.linalg.inv(transforms[3]),
        transforms[0] @ transforms[2],
        transforms[1] @ transforms[3],
    )
    rotations = [float(np.linalg.norm(cv2.Rodrigues(d[:3, :3])[0]) * 180 / np.pi) for d in deltas]
    translations = [float(np.linalg.norm(d[:3, 3])) for d in deltas]
    accepted = max(rotations) <= config.rotation_deg and max(translations) <= config.translation_m
    receipt = {
        "accepted": accepted,
        "reason": "rig_and_inverse_consistency",
        "rotation_deg": rotations,
        "translation_m": translations,
        "directions": checks,
    }
    return (filtered if accepted else []), receipt


def optimize_with_loops(graph, store, added_edges):
    """Rejected loop updates cannot leave persistent graph factors behind."""
    if not added_edges:
        return graph.optimize(store)
    try:
        result = graph.optimize(store)
    except Exception:
        if hasattr(graph, "remove_edges"):
            graph.remove_edges(added_edges)
        else:
            for edge in added_edges:
                del graph.edges[edge]
        raise
    if result.get("applied", False):
        return dict(result, loop_edges_applied=len(added_edges), loop_rollback=False)
    if hasattr(graph, "remove_edges"):
        graph.remove_edges(added_edges)
    else:
        for edge in added_edges:
            del graph.edges[edge]
    fallback = graph.optimize(store)
    return dict(fallback, loop_edges_applied=0, loop_rollback=True, rejected_loop_solve=result)


class LoopClosure:
    edge_kind = "loop"
    receipt_filename = "loops.jsonl"

    def __init__(
        self,
        checkpoint,
        model_config,
        sequence,
        graph,
        canonical,
        motion_scores,
        spec,
        output,
        config=None,
        matching_backend="mast3r_fp16",
    ):
        from .factor_search import validate_backend

        self.matching_backend = validate_backend(matching_backend)
        self.config = config or LoopConfig()
        self.database = LeftDatabase(self.config)
        self.graph, self.canonical, self.motion_scores = graph, canonical, motion_scores
        self.sequence, self.spec = sequence, spec
        self.output = Path(output)
        self.rows = []
        self.inference_calls = 0
        self.seconds = 0.0
        self.applied_edges = 0
        self._pending = None
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f"SALAD checkpoint missing: {checkpoint}")
        from .salad_inference import load_salad

        self.salad = load_salad(str(checkpoint), model_config["dinov2_repo"])

    @torch.no_grad()
    def describe(self, left_rgb):
        x = torch.as_tensor(left_rgb, device="cuda").permute(2, 0, 1).float()[None] / 255
        x = torch.nn.functional.interpolate(x, (224, 224), mode="bilinear", align_corners=False)
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        return self.salad(x).float().cpu().numpy()

    @torch.no_grad()
    def register(self, fid, left_rgb, blocked=()):
        return self.database.update(fid, self.describe(left_rgb), blocked)

    @torch.no_grad()
    def propose(self, fid, left_rgb, model, move):
        from .factors import build_factors
        from .settings import base_keep, gate_key
        from .dense_rig import Factor

        if self._pending is not None:
            raise RuntimeError("Previous loop proposal was not resolved")
        torch.cuda.synchronize()
        start = time.monotonic()
        blocked = {b if a == fid else a for a, _, b, _ in self.graph.edges if a == fid or b == fid}
        candidates = self.register(fid, left_rgb, blocked)
        receipt = {
            "query": fid,
            "retrieval_eye": "left",
            "candidates": candidates,
            "pi3_calls": 0,
            "checks": [],
            "new_edges": 0,
        }
        additions = []
        if candidates:
            # One batch, not one model call per candidate. Each entry is stereo.
            ids = [fid] + [row["frame"] for row in candidates]
            b = self.sequence.batch(ids)
            acceleration = getattr(model, "tracking_acceleration", {})
            skip_mask = acceleration.get("loop_geometry_only", False) and not self.spec["hand"]
            gpu_conversion = acceleration.get("loop_gpu_conversion", False)
            prediction = (
                model.infer(move(b), include_mano=False, include_mask=False)
                if skip_mask
                else model.infer(move(b), include_mano=False)
            )
            if prediction["provenance"]["observed_decode_calls"] != 1:
                raise RuntimeError("Loop batch must execute exactly one Pi3 decode")
            self.inference_calls += 1
            receipt.update(pi3_calls=1, inference_frame_ids=ids, input_images=2 * len(ids))
            pairs = [(2 * i, 2 * i + 1) for i in range(len(ids))] + [
                (2 * i + 1, 2 * i) for i in range(len(ids))
            ]
            for j in range(1, len(ids)):
                pairs.extend(((0, 2 * j), (1, 2 * j + 1), (2 * j, 0), (2 * j + 1, 1)))
            stub = {
                "frame_indices": ids,
                "source_frame_ids": b["source_frame_ids"][0].tolist(),
                "new_keyframes": [],
                "decisions": [],
                "factors": [{"source": s, "target": t} for s, t in pairs],
            }
            h, w = prediction["image_hw"]
            # Fresh geometry initializes search; it must NEVER replace graph pointmaps.
            fresh = {}
            batch = build_factors(
                stub,
                prediction,
                torch.ones((len(ids), 2, h, w), device="cuda"),
                b["right_support"][0, :, 0],
                fresh,
                keep_on_device=gpu_conversion,
                matching_backend=self.matching_backend,
                **({"use_hand_masks": False} if skip_mask else {}),
            )
            if gpu_conversion:
                from .loop_conversion import convert_loop_factors

                converted = convert_loop_factors(
                    batch, ids, self.canonical, self.motion_scores, self.spec, w
                )
            else:
                converted = {}
                for item in batch["factors"]:
                    s, t = item["source"], item["target"]
                    if s // 2 == t // 2:
                        continue
                    raw = item["data"].clone()
                    src_index = item["source_index"]
                    uv = raw[:, 3:5].long()
                    target_index = uv[:, 1] * w + uv[:, 0]
                    sp, sv = self.canonical[ids[s // 2]]
                    tp, tv = self.canonical[ids[t // 2]]
                    source = sp[s % 2].reshape(-1, 3)[src_index.to(sp.device)].cpu()
                    target = tp[t % 2].reshape(-1, 3)[target_index.to(tp.device)].cpu()
                    keep = (
                        base_keep(item["flags"], self.spec)
                        & item["stereo_gates"][gate_key(self.spec)]
                    )
                    keep &= sv[s % 2].reshape(-1)[src_index.to(sv.device)].cpu()
                    keep &= tv[t % 2].reshape(-1)[target_index.to(tv.device)].cpu()
                    keep &= torch.isfinite(source).all(-1) & torch.isfinite(target).all(-1)
                    keep &= (
                        (source[:, 2] > 0.03)
                        & (source[:, 2] < 30)
                        & (target[:, 2] > 0.03)
                        & (target[:, 2] < 30)
                    )
                    keep &= self.motion_scores[ids[s // 2], s % 2, src_index] >= 0.6
                    keep &= self.motion_scores[ids[t // 2], t % 2, target_index] >= 0.6
                    raw[:, :3] = source
                    raw[:, 5] = target[:, 2].clamp_min(1e-9).log()
                    converted[s, t] = Factor(s, t, raw[keep])
            for j, candidate in enumerate(ids[1:], 1):
                index = {0: 0, 1: 1, 2 * j: 2, 2 * j + 1: 3}
                factor_list = [
                    Factor(index[s], index[t], converted[s, t].data)
                    for s, t in ((0, 2 * j), (1, 2 * j + 1), (2 * j, 0), (2 * j + 1, 1))
                ]
                # Use the graph calibration and depth scales, not the fresh prediction's gauge.
                K = torch.cat([self.graph.nodes[x][0] for x in (fid, candidate)])
                E = torch.cat([self.graph.nodes[x][1] for x in (fid, candidate)])
                scales = torch.cat([self.graph.nodes[x][2] for x in (fid, candidate)])
                verified, check = verify_pair(factor_list, K, E, scales, (h, w), self.config)
                check["candidate"] = candidate
                receipt["checks"].append(check)
                if verified:
                    additions += self.graph.add_edges(
                        [fid, candidate], verified, {fid, candidate}, kind=self.edge_kind
                    )
            del prediction, batch, fresh, converted, b
        torch.cuda.synchronize()
        receipt.update(new_edges=len(additions), seconds=time.monotonic() - start)
        self.seconds += receipt["seconds"]
        self._pending = receipt
        return additions

    def finish(self, solve_receipt):
        if self._pending is None:
            raise RuntimeError("No loop proposal to finalize")
        row = self._pending
        row["edges_applied"] = solve_receipt.get("loop_edges_applied", 0)
        row["rollback"] = solve_receipt.get("loop_rollback", False)
        self.applied_edges += row["edges_applied"]
        self.rows.append(row)
        with (self.output / self.receipt_filename).open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        self._pending = None

    def summary(self):
        return {
            "loop_queries": len(self.rows),
            "loop_pi3_calls": self.inference_calls,
            "loop_edges_applied": self.applied_edges,
            "loop_proposal_seconds": self.seconds,
            "loop_verified_pairs": sum(c["accepted"] for row in self.rows for c in row["checks"]),
        }
