"""Rank-synchronized variable clip lengths with coordinated batch retry."""

import random
import time
import torch
import torch.distributed as dist


class VariableLengthBatchSampler:
    def __init__(self, base, minimum=8, maximum=16, seed=42):
        self.base = base
        self.minimum = minimum
        self.maximum = maximum
        self.seed = seed
        self.epoch = 0
        if not 1 <= minimum <= maximum:
            raise ValueError("Invalid clip range")

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        # Independent of scene sampler / rank / worker random draws and prefetch timing.
        rng = random.Random(self.seed + self.epoch * 1000003)
        self.epoch += 1
        for items in self.base:
            n = rng.randint(self.minimum, self.maximum)
            yield [(i[0], n, i[2]) for i in items]


def synchronized_fetch(
    *, data_iter, loader, step, rank, local_rank, max_attempts, require_valid_hands=True
):
    from infinihand.training.data.hand_dataloader import _next_batch, _count_valid_hands

    start = time.perf_counter()
    records = []
    distributed = dist.is_available() and dist.is_initialized()
    device = (
        torch.device("cuda", local_rank)
        if distributed and dist.get_backend() == "nccl"
        else torch.device("cpu")
    )
    for attempt in range(1, max_attempts + 1):
        batch = None
        error = None
        try:
            batch, data_iter = _next_batch(data_iter, loader)
            if require_valid_hands and _count_valid_hands(batch) == 0:
                raise ValueError("No usable hand in batch")
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        n = int(batch["images"].shape[1]) if error is None else -1
        state = torch.tensor([int(error is not None), n, -n], device=device)
        if distributed:
            dist.all_reduce(state, op=dist.ReduceOp.MAX)
        failed, nmax, negmin = state.tolist()
        if not failed and nmax != -negmin:
            raise RuntimeError(
                "Ranks disagree on N; abort instead of silently training mixed clip lengths"
            )
        if not failed:
            if step <= 10:
                print(
                    f"[dynamic-batch] rank={rank} step={step} N={n} batch={batch['images'].shape[0]} attempt={attempt}",
                    flush=True,
                )
            batch["sampler_N"] = torch.tensor(n)
            return batch, data_iter, attempt, (time.perf_counter() - start) * 1000, records
        records.append(
            dict(
                step=step,
                rank=rank,
                attempt=attempt,
                reason="synchronized_batch_retry",
                error=error or "Peer rank rejected this batch",
            )
        )
        # All ranks consume exactly one batch per attempt, including on a peer error.
        # Do not reset only one iterator: that would desynchronize future prefetched N.
    raise RuntimeError(f"No globally valid batch after {max_attempts} attempts: {records[-1]}")


def seed_stereo_worker(worker_id, *, seed, rank):
    """Spawn workers have no process group; capture rank in the parent process."""
    import numpy as np

    value = (int(seed) + 1 + int(rank) * 1000003 + int(worker_id)) % (2**32)
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
