"""Attribution-vs-annotation localisation (PlantSeg lesion masks, PlantDoc boxes).

All maps are the normalised, upsampled Grad-CAM in [0, 1] at image resolution;
masks are boolean HxW aligned by local_data.mask_transform. Empty masks and
invalid (constant) maps give None, never a fabricated score.
"""
import numpy as np


def localization_scores(cam, mask, valid_pixels=None):
    cam = np.asarray(cam, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if cam.shape != mask.shape:
        raise ValueError(f"CAM {cam.shape} and mask {mask.shape} differ")
    valid = np.ones_like(mask) if valid_pixels is None else np.asarray(valid_pixels, dtype=bool)
    if valid.shape != mask.shape:
        raise ValueError("ROI and valid-pixel mask shapes differ")
    mask = mask & valid
    visible = cam[valid]
    area = float(mask.sum() / visible.size) if visible.size else 0.0
    if area == 0 or not np.isfinite(visible).all() or np.ptp(visible) <= 1e-12:
        return {"rma": None, "pointing_game": None, "mass_minus_area": None, "roi_area": area}
    total = visible.sum()
    rma = float(cam[mask].sum() / total) if total > 0 else None
    # Pointing game: hit if the (first, stable) maximum lies inside the ROI.
    peak = np.unravel_index(int(np.argmax(np.where(valid, cam, -np.inf))), cam.shape)
    return {"rma": rma, "pointing_game": float(mask[peak]),
            "mass_minus_area": None if rma is None else rma - area, "roi_area": area}
