"""Load the same WiLoR MANO decoder and left-hand basis used at inference."""

from pathlib import Path
import importlib.util


def load_mano(model_path, side, wilor_root, mano_left_basis):
    from ..compat import legacy_mano_assets

    legacy_mano_assets()
    if mano_left_basis not in ("A", "B"):
        raise ValueError("Explicit MANO left basis A/B required")
    path = Path(wilor_root) / "wilor/models/mano_wrapper.py"
    spec = importlib.util.spec_from_file_location("stereohand_refinement_mano", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = (
        module.MANO(
            model_path=str(model_path), is_rhand=side == 0, use_pca=False, flat_hand_mean=True
        )
        .double()
        .eval()
    )
    if side == 1 and mano_left_basis == "B":
        model.shapedirs[:, 0, :].neg_()
    return model
