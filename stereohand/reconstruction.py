"""Joint StereoHand and SLAM-v1 reconstruction; one tracking decode per window."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from .hand_results import HandResults, MotionScores
from .slam.shared_heads import SharedHeads
from .slam.factors import build_factors
from .slam.factor_cache import build_tracking_factors, promoted_keyframes
from .slam.factor_search import DEFAULT_BACKEND, validate_backend, warmup as warmup_matching
from .slam.factor_search import schedule as matching_schedule
from .slam.settings import BASE, base_keep, gate_key
from .slam.dense_rig import Factor, solve
from .slam.pose_store import PoseStore, commit_or_fallback
from .slam.history_graph import KeyframeGraph, select_history
from .slam.loop import LoopClosure, optimize_with_loops
from .slam.core_keyframes import CoreRetrieval, core_temporal_pairs
from .refinement.postprocess import DEFAULT_WINDOW_FRAMES, validate_window_frames


def reconstruct(sequence, config, output, model=None):
    with matching_schedule(config.get("matching_radius", 3), config.get("matching_dilation", 1)):
        return _reconstruct(sequence, config, output, model=model)


def _reconstruct(sequence, config, output, model=None):
    slam_only = config.get("slam_only", False)
    refinement_enabled = not slam_only and config.get("hand_refinement", True)
    window_frames = config.get("hand_refinement_window_frames", DEFAULT_WINDOW_FRAMES)
    if refinement_enabled:
        validate_window_frames(window_frames)
    a = SimpleNamespace(
        n_his=config.get("n_his", 4),
        n_new=config.get("n_new", 12),
        keyframe_threshold=config.get("keyframe_threshold", 0.333),
        loop=config.get("loop", True),
    )
    persistence = config.get("keyframe_persistence", "all")
    promoted_keyframes(set(), persistence)
    a.N = a.n_new
    select_history([0], a.n_his, a.n_new)
    topology = config.get("keyframe_topology", "dense")
    if topology not in ("dense", "core_aux"):
        raise ValueError("Unknown keyframe_topology")
    core_mode = topology == "core_aux"
    global_enabled = core_mode or a.n_his > 1
    ba_backend = config.get("ba_backend", "cuda")
    local_backend = config.get("local_ba_backend", ba_backend)
    global_policy = config.get("global_ba_policy", "keyframe")
    matching_build = config.get("matching_build", "lazy")
    matching_backend = validate_backend(config.get("matching_backend", DEFAULT_BACKEND))
    if matching_build not in ("eager", "lazy"):
        raise ValueError("Unknown matching_build")
    if global_policy not in ("keyframe", "window_or_loop", "window"):
        raise ValueError("Unknown global_ba_policy")
    if core_mode and (persistence != "all" or global_policy != "window" or a.loop):
        raise ValueError(
            "core_aux requires persistence=all, global_ba_policy=window, loop=false; core SALAD retrieval remains enabled"
        )
    warmup_matching(matching_backend)
    if ba_backend == "cuda":
        from .slam.cuda_ba import extension

        extension()  # Compile/warm outside reconstruction timing; failure is explicit.
    if a.loop and a.n_his < 2:
        raise ValueError("Loop closure requires a global keyframe graph")
    c = config["model"]
    out = Path(output).resolve()
    out.mkdir(parents=True, exist_ok=False)
    protocol = {
        "version": "stereohand-v0.2",
        "sequence": sequence.provenance,
        "N_his": a.n_his,
        "N_new": a.n_new,
        "loop": a.loop,
        "global_BA": global_enabled,
        "keyframe_topology": topology,
        "core_retrieval": core_mode,
        "motion": "frozen-v1-cache"
        if config.get("motion_cache")
        else "online-projected-feature-mask",
        "hand_mask_in_BA": False,
        "hand_valid": "geometry_crop_valid AND mask presence > .9",
        "world_frame": "first left camera; metric stereo calibration; no GT alignment",
        "slam_only": slam_only,
        "mano_export": None
        if slam_only
        else "first inference per timestamp, recomposed with final globally optimized trajectory",
        "hand_refinement": f"whole-sequence beta + SG{window_frames}"
        if refinement_enabled
        else "off",
        "matching_backend": matching_backend,
        "matching_radius": config.get("matching_radius", 3),
        "matching_dilation": config.get("matching_dilation", 1),
        "config": config,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2))
    keys = {0}
    all_local_keys = {0}
    assert 0 < a.keyframe_threshold < 1
    from .slam.history_keyframes import OnlineKeyframes

    coverage_backend = config.get("keyframe_coverage_backend", "torch")
    if coverage_backend == "cuda":
        from .slam.cuda_coverage import extension as coverage_extension

        coverage_extension()
    selector = OnlineKeyframes(
        dict(
            c,
            keyframe_coverage_backend=coverage_backend,
            keyframe_denominator=config.get("keyframe_denominator", "valid_static"),
        ),
        a.keyframe_threshold,
    )
    frozen = (
        torch.load(config["motion_cache"], map_location="cpu", weights_only=True)
        if config.get("motion_cache")
        else None
    )
    maps = MotionScores(selector.masks, frozen)
    spec = dict(BASE, hand=False)
    torch.set_num_threads(4)
    torch.manual_seed(123)
    np.random.seed(123)
    torch.backends.cuda.matmul.allow_tf32 = False
    canonical = {}
    store = PoseStore()
    store.add_root(0)
    scales_saved = {}
    wi = 0
    next_frame = 1
    receipts = []
    graph = KeyframeGraph(gpu_cache_gib=config.get("gpu_factor_cache_gib", 8), backend=ba_backend)
    global_rows = []
    loop = None
    hands = HandResults()
    core_retriever = None
    core_keys = {0} if core_mode else set()
    if core_mode:
        store.frames[0]["role"] = "core"
    start = time.monotonic()
    total_infer = total_build = total_ba = 0.0
    torch.cuda.reset_peak_memory_stats()

    def move(x):
        if torch.is_tensor(x):
            return x.cuda()
        if isinstance(x, dict):
            return {k: move(v) for k, v in x.items()}
        return x

    while next_frame < len(sequence):
        history = (
            ([0] if core_retriever is None else core_retriever.history())
            if core_mode
            else select_history(sorted(keys), a.n_his, a.n_new)
        )
        nh = len(history)
        ids = history + list(range(next_frame, min(next_frame + a.N, len(sequence))))
        n = len(ids)
        selected = set()
        if model is None:
            model = SharedHeads(c)
            model.pi3.model.conf_head.float()
        if a.loop and loop is None:
            loop = LoopClosure(
                config["salad_checkpoint"],
                c,
                sequence,
                graph,
                canonical,
                maps,
                spec,
                out,
                matching_backend=matching_backend,
            )
        data = sequence.batch(ids)
        ims = data["images"][0].permute(0, 2, 3, 1).numpy()
        if core_mode and core_retriever is None:
            core_retriever = CoreRetrieval(
                config["salad_checkpoint"],
                c,
                sequence,
                graph,
                canonical,
                maps,
                spec,
                out,
                n_his=a.n_his,
                matching_backend=matching_backend,
            )
            core_retriever.register(0, ims[0])
        torch.cuda.synchronize()
        tic = time.monotonic()
        with torch.no_grad():
            pred = model.infer(move(data), include_mano=not slam_only)
        torch.cuda.synchronize()
        total_infer += time.monotonic() - tic
        if not slam_only:
            hands.add(ids, pred)
        h, w = pred["image_hw"]
        if frozen is not None and tuple(frozen.shape) != (len(sequence), 2, h * w):
            raise ValueError("Frozen motion cache must be [frames,2,H*W]")
        pairs = {}

        def pair(i, j):
            for s, t in (
                (2 * i, 2 * j),
                (2 * i + 1, 2 * j + 1),
                (2 * j, 2 * i),
                (2 * j + 1, 2 * i + 1),
            ):
                pairs[s, t] = {"source": s, "target": t}

        for i in range(n):
            for s, t in ((2 * i, 2 * i + 1), (2 * i + 1, 2 * i)):
                pairs[s, t] = {"source": s, "target": t}
        for i in range(n - 1):
            pair(i, i + 1)
        # Candidate factors are evaluated for selection, not all passed to BA.
        for i in range(n):
            for j in range(i + 1, n):
                pair(i, j)
        stub = {
            "frame_indices": ids,
            "source_frame_ids": data["source_frame_ids"][0].tolist(),
            "new_keyframes": sorted(selected),
            "decisions": [],
            "factors": list(pairs.values()),
        }
        tic = time.monotonic()
        # V1 does not add a confidence weight to BA observations.
        C = torch.ones((n, 2, h, w), device="cuda")
        if matching_build == "lazy":
            batch, decisions, matching_stats = build_tracking_factors(
                stub,
                pred,
                C,
                data["right_support"][0, :, 0],
                canonical,
                selector,
                data,
                spec,
                nh,
                global_enabled,
                matching_backend=matching_backend,
                persistence=persistence,
                topology=topology,
            )
        else:
            with torch.no_grad():
                batch = build_factors(
                    stub,
                    pred,
                    C,
                    data["right_support"][0, :, 0],
                    canonical,
                    matching_backend=matching_backend,
                )
            decisions = selector.decide(ids, pred, data, batch, spec, nh=nh, canonical=canonical)
            matching_stats = dict(
                candidate_directed_factors=len(stub["factors"]),
                built_directed_factors=len(stub["factors"]),
                search_calls=2 * len(stub["factors"]),
            )
        selected = {d["frame"] for d in decisions if d["is_keyframe"]}
        promoted = promoted_keyframes(selected, persistence)
        new_core = max(selected) if core_mode and selected else None
        if new_core is not None:
            core_keys.add(new_core)
        keys.update(promoted)
        all_local_keys.update(selected)
        # Global matching uses full inference IDs; local BA keeps only ref+new.
        full_ids = ids[:]
        local_indices = [0] + list(range(nh, n))
        local_index = {v: i for i, v in enumerate(local_indices)}
        by = {(f["source"], f["target"]): f for f in batch["factors"]}
        global_factors = []
        if global_enabled:
            eligible = set(history) | promoted
            permitted = core_temporal_pairs(full_ids, nh, selected) if core_mode else None
            for item in batch["factors"]:
                ss, tt = item["source"], item["target"]
                if full_ids[ss // 2] not in eligible or full_ids[tt // 2] not in eligible:
                    continue
                if permitted is not None and (ss, tt) not in permitted:
                    continue
                raw = item["data"]
                uv = raw[:, 3:5].long()
                ti = uv[:, 1] * w + uv[:, 0]
                keep = base_keep(item["flags"], spec) & item["stereo_gates"][gate_key(spec)]
                keep &= ~(maps[full_ids[ss // 2], ss % 2, item["source_index"]] < 0.6) & ~(
                    maps[full_ids[tt // 2], tt % 2, ti] < 0.6
                )
                global_factors.append(Factor(ss, tt, raw[keep].cuda()))
        pairs = {}
        for i in local_indices:
            for st in ((2 * i, 2 * i + 1), (2 * i + 1, 2 * i)):
                pairs[st] = None
        for i, j in zip(local_indices[:-1], local_indices[1:]):
            pair(i, j)
        r = 0
        for j in local_indices[1:]:
            pair(r, j)
            if ids[j] in selected:
                r = j
        items = []
        for st in pairs:
            item = dict(by[st])
            item["source"] = 2 * local_index[st[0] // 2] + st[0] % 2
            item["target"] = 2 * local_index[st[1] // 2] + st[1] % 2
            items.append(item)
        eye_indices = [2 * i + e for i in local_indices for e in (0, 1)]
        batch = dict(
            batch,
            factors=items,
            K=batch["K"][eye_indices],
            E=batch["E"][eye_indices],
            pred_poses=batch["pred_poses"][local_indices],
        )
        ids = [full_ids[i] for i in local_indices]
        n = len(ids)
        for d in decisions:
            d["local_index"] = local_index[d["local_index"]]
            d["reference_index"] = local_index[d["reference_index"]]
        total_build += time.monotonic() - tic
        del pred, data, C, by
        K, E, initial = batch["K"].cuda(), batch["E"].cuda(), batch["pred_poses"].cuda()
        factors = []
        count = 0
        fingerprint = hashlib.sha256()
        for item in batch["factors"]:
            s, t = item["source"], item["target"]
            raw = item["data"]
            keep = base_keep(item["flags"], spec) & item["stereo_gates"][gate_key(spec)]
            uv = raw[:, 3:5].long()
            ti = uv[:, 1] * w + uv[:, 0]
            keep &= ~(maps[ids[s // 2], s % 2, item["source_index"]] < 0.6) & ~(
                maps[ids[t // 2], t % 2, ti] < 0.6
            )
            data = raw[keep]
            if config.get("audit_factor_hashes", False):
                fingerprint.update(data.cpu().numpy().tobytes())
            count += len(data)
            factors.append(Factor(s, t, data.cuda()))
        scales = torch.zeros(2 * n, device="cuda")
        if ids[0] in scales_saved:
            scales[:2] = scales_saved[ids[0]].cuda()
        torch.cuda.synchronize()
        tic = time.monotonic()
        try:
            T, sc, rec = solve(
                initial,
                scales,
                K,
                E,
                factors,
                active_frames=list(range(n)),
                max_iters=30,
                stop_relative=False,
                huber=True,
                backend=local_backend,
            )
        except (RuntimeError, ValueError) as ex:
            T, sc, rec = initial, scales, {"accepted": False, "converged": False, "reason": str(ex)}
        participating = {v // 2 for f in factors if len(f.data) > 0 for v in (f.source, f.target)}
        if participating != set(range(n)) or rec.get("anchors") != [0]:
            rec["converged"] = False
            rec["rejection_reason"] = "disconnected_or_missing_frame_constraints"
        T, sc, fallback = commit_or_fallback(initial, scales, T, sc, rec)
        for j, fr in enumerate(ids):
            if fr in promoted or j == 0:
                scales_saved[fr] = sc[2 * j : 2 * j + 2].detach().clone()
        if global_enabled:
            if ids[0] not in graph.nodes:
                graph.add_node(ids[0], K[:2], E[:2], sc[:2])
                if loop:
                    loop.register(ids[0], ims[full_ids.index(ids[0])])
            k, e, _ = graph.nodes[ids[0]]
            graph.nodes[ids[0]] = (k, e, sc[:2].detach().clone())
        committed = set(history)
        r = 0
        poses = T.cpu().numpy()
        for j in range(1, n):
            store.add(ids[j], ids[r], np.linalg.inv(poses[r]) @ poses[j], ids[j] in promoted)
            if ids[j] in promoted:
                r = j
                if core_mode:
                    store.frames[ids[j]]["role"] = "core" if ids[j] == new_core else "auxiliary"
                if global_enabled:
                    fid = ids[j]
                    graph.add_node(
                        fid, K[2 * j : 2 * j + 2], E[2 * j : 2 * j + 2], sc[2 * j : 2 * j + 2]
                    )
                    committed.add(fid)
                    relevant = [
                        f
                        for f in global_factors
                        if full_ids[f.source // 2] == fid
                        or full_ids[f.target // 2] == fid
                        or f.source // 2 == f.target // 2
                    ]
                    additions = graph.add_edges(
                        full_ids, relevant, committed, kind="temporal" if core_mode else "history"
                    )
                    if core_mode:
                        continue
                    loop_edges = (
                        loop.propose(fid, ims[full_ids.index(fid)], model, move) if loop else []
                    )
                    due = global_policy == "keyframe" or bool(loop_edges) or fid == max(promoted)
                    if not due:
                        if loop:
                            loop.finish({"deferred": True, "loop_edges_applied": 0})
                        continue
                    gr = (
                        optimize_with_loops(graph, store, loop_edges)
                        if loop
                        else graph.optimize(store)
                    )
                    if loop:
                        loop.finish(gr)
                    gr.update(keyframe=fid, window=wi, new_edges=len(additions))
                    global_rows.append(gr)
                    with (out / "global.jsonl").open("a") as f:
                        f.write(json.dumps(gr) + "\n")
                    for fr, (_, _, depth_scale) in graph.nodes.items():
                        scales_saved[fr] = depth_scale.clone()
        if core_mode and new_core is not None:
            # All auxiliary/core poses and temporal edges are committed first.
            # Retrieval is over earlier cores only and also determines the next
            # window's history, regardless of individual geometric rejections.
            retrieval_edges = core_retriever.propose(
                new_core, ims[full_ids.index(new_core)], model, move
            )
            gr = optimize_with_loops(graph, store, retrieval_edges)
            core_retriever.finish(gr)
            gr.update(
                keyframe=new_core,
                window=wi,
                trigger="window_core",
                next_history=core_retriever.history(),
                new_retrieval_edges=len(retrieval_edges),
            )
            global_rows.append(gr)
            with (out / "global.jsonl").open("a") as f:
                f.write(json.dumps(gr) + "\n")
            for fr, (_, _, depth_scale) in graph.nodes.items():
                scales_saved[fr] = depth_scale.clone()
        torch.cuda.synchronize()
        total_ba += time.monotonic() - tic
        rec["history"] = history
        rec["inference_frame_indices"] = full_ids
        rec["global_calls"] = len(global_rows)
        rec["global_applied"] = sum(g.get("applied", False) for g in global_rows)
        rec["selected_keyframes"] = sorted(selected)
        rec["promoted_keyframes"] = sorted(promoted)
        rec["window_only_keyframes"] = sorted(selected - promoted)
        if core_mode:
            rec.update(
                core_keyframe=new_core,
                auxiliary_keyframes=sorted(selected - core_keys),
                next_history=core_retriever.history(),
                retrieval_candidates=core_retriever.database.candidates,
            )
        rec["keyframe_decisions"] = decisions
        rec["matching_build"] = matching_build
        rec["matching_statistics"] = matching_stats
        rec["factor_pairs"] = [[f.source, f.target, len(f.data)] for f in factors]
        rec.update(
            window=wi,
            frame_indices=ids,
            used_pred_pose=fallback,
            observations=count,
            factors_sha256=fingerprint.hexdigest()
            if config.get("audit_factor_hashes", False)
            else None,
        )
        receipts.append(rec)
        with (out / "windows.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        next_frame = ids[-1] + 1
        wi += 1
        progress = {
            "global_calls": len(global_rows),
            "global_applied": sum(g.get("applied", False) for g in global_rows),
            "keyframes": len(keys),
            "threshold": a.keyframe_threshold,
            "N": a.N,
            "window": wi,
            "frames": next_frame,
            "total_frames": len(sequence),
            "elapsed_s": time.monotonic() - start,
        }
        (out / "progress.json").write_text(json.dumps(progress))
        print(json.dumps(progress), flush=True)
        del batch, factors, global_factors, items
    poses = np.stack([store.world(i) for i in range(len(sequence))])
    stamps = sequence.timestamps - sequence.timestamps[0]
    np.savetxt(
        out / "estimated.tum",
        np.column_stack(
            (stamps, poses[:, :3, 3], Rotation.from_matrix(poses[:, :3, :3]).as_quat())
        ),
        fmt="%.12f",
    )
    np.savez_compressed(
        out / "trajectory.npz",
        camera_to_world=poses,
        timestamps=stamps,
        source_frame_ids=sequence.source_ids,
    )
    (out / "poses.json").write_text(json.dumps(store.frames))
    (out / "local_keyframes.json").write_text(json.dumps(sorted(all_local_keys)))
    (out / "keyframes.json").write_text(json.dumps(sorted(keys)))
    if core_mode:
        (out / "core_keyframes.json").write_text(json.dumps(sorted(core_keys)))
        (out / "auxiliary_keyframes.json").write_text(json.dumps(sorted(keys - core_keys)))
        (out / "graph_edges.json").write_text(
            json.dumps(
                [
                    dict(
                        source=a,
                        source_eye=ea,
                        target=b,
                        target_eye=eb,
                        kind=kind,
                        observations=len(data),
                    )
                    for (a, ea, b, eb), (data, kind) in graph.edges.items()
                ]
            )
        )
    (out / "eye_log_scales.json").write_text(
        json.dumps({str(k): v.tolist() for k, v in scales_saved.items()})
    )
    if not slam_only:
        faces = np.stack((model.mano.mano_right.faces, model.mano.mano_left.faces))
        hands.export(out, poses, sequence.source_ids, stamps, faces)
    refinement = None
    if refinement_enabled:
        from .refinement.export import refine_in_place

        refinement = refine_in_place(
            out,
            poses,
            model.mano.cfg.mano_model_path,
            model.mano.cfg.wilor_root,
            sequence.basis,
            backend=config.get("hand_refinement_backend", "auto"),
            frame_batch=config.get("hand_refinement_frame_batch", 128),
            window_frames=window_frames,
        )
    result = dict(
        frames=len(sequence),
        keyframes=len(keys),
        local_keyframes=len(all_local_keys),
        keyframe_persistence=persistence,
        N_his=a.n_his,
        N_new=a.n_new,
        loop=a.loop,
        keyframe_topology=topology,
        core_retrieval=core_mode,
        matching_build=matching_build,
        matching_backend=matching_backend,
        matching_radius=config.get("matching_radius", 3),
        matching_dilation=config.get("matching_dilation", 1),
        keyframe_coverage_backend=coverage_backend,
        matching_candidate_factors=sum(
            r["matching_statistics"]["candidate_directed_factors"] for r in receipts
        ),
        matching_built_factors=sum(
            r["matching_statistics"]["built_directed_factors"] for r in receipts
        ),
        matching_search_calls=sum(r["matching_statistics"]["search_calls"] for r in receipts),
        ba_backend=ba_backend,
        local_ba_backend=local_backend,
        global_ba_policy=global_policy,
        global_calls=len(global_rows),
        global_applied=sum(g.get("applied", False) for g in global_rows),
        graph_edges=len(graph.edges),
        accepted_windows=sum(not r["used_pred_pose"] for r in receipts),
        tracking_decode_calls=wi,
        inference_seconds=total_infer,
        build_seconds=total_build,
        BA_seconds=total_ba,
        seconds=time.monotonic() - start,
        peak_gpu_bytes=torch.cuda.max_memory_allocated(),
        slam_only=slam_only,
        valid_hands=int(sum(v["valid"].sum() for v in hands.frames.values())),
        mask_step=c.get("mask_step"),
        mano_step=c.get("mano_step"),
    )
    result["hand_refinement"] = refinement
    result["model_startup"] = getattr(model, "startup_timings", None)
    result["tracking_acceleration"] = model.tracking_acceleration_stats()
    if loop:
        result.update(loop.summary())
    if core_retriever:
        result.update(core_retriever.summary())
        result.update(core_count=len(core_keys), auxiliary_count=len(keys - core_keys))
    (out / "results.json").write_text(json.dumps(result, indent=2))
    (out / "SUCCESS.json").write_text(json.dumps(dict(complete=True, **result), indent=2))
    print("COMPLETE", json.dumps(result), flush=True)
    return result
