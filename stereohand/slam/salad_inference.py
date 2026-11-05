"""Load the exact M3 SALAD backbone/aggregator without training dependencies."""
from pathlib import Path

import torch


def load_salad(checkpoint, dinov2_source, device='cuda'):
    from .third_party.salad_backbone import DINOv2 as backbone_type
    from .third_party.salad_aggregator import SALAD as aggregator_type
    repository = Path(dinov2_source)
    if not (repository/'hubconf.py').is_file():
        raise FileNotFoundError(f'Cached DINOv2 source missing: {repository}; set model.dinov2_repo')

    class InferenceModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            # Keep the upstream forward and state-dict names. Its constructor
            # contains /path/to/dinov2; build the identical architecture here.
            self.backbone = backbone_type.__new__(backbone_type)
            torch.nn.Module.__init__(self.backbone)
            self.backbone.model = torch.hub.load(str(repository), 'dinov2_vitb14',
                                                  source='local', pretrained=False)
            self.backbone.num_channels = 768
            self.backbone.num_trainable_blocks = 4
            self.backbone.norm_layer = True
            self.backbone.return_token = True
            self.aggregator = aggregator_type(num_channels=768, num_clusters=64,
                                              cluster_dim=128, token_dim=256)

        def forward(self, images):
            return self.aggregator(self.backbone(images))

    with torch.random.fork_rng(devices=[]):
        model = InferenceModel()
    state = torch.load(checkpoint, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False)
