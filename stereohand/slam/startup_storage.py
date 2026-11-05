"""Pack immutable CPU inference tensors into a few aligned dtype storages."""
from collections import defaultdict
import torch
from .startup_cache import COMPONENTS


@torch.no_grad()
def pack_storage(model):
    groups = defaultdict(list)
    seen = set()
    skipped = 0
    values = []
    for name in COMPONENTS:
        module = getattr(model, name)
        values.extend(module.parameters())
        values.extend(module.buffers())
    values.append(model.matching_token)
    for value in values:
        if id(value) in seen:
            continue
        seen.add(id(value))
        if value.device.type != 'cpu' or value.requires_grad:
            raise ValueError('Pack only frozen CPU inference tensors')
        # Leave unusual layouts unchanged rather than changing kernel selection.
        if not value.is_contiguous() or value.numel() == 0:
            skipped += 1
            continue
        groups[value.dtype].append(value)
    counts = {}
    for dtype, tensors in groups.items():
        offsets = []
        end = 0
        for value in tensors:
            start = (end+127)//128*128
            offsets.append(start)
            end = start+value.numel()
        storage = torch.zeros(end, dtype=dtype)
        for value, offset in zip(tensors, offsets):
            view = storage.as_strided(value.shape, value.stride(), offset)
            view.copy_(value)
            value.data = view
        counts[str(dtype)] = {'tensors': len(tensors), 'bytes': storage.numel()*storage.element_size()}
    return {'dtype_storages': counts, 'packed_tensors': sum(x['tensors'] for x in counts.values()),
            'skipped_noncontiguous_or_empty': skipped, 'values_and_strides_preserved': True}
