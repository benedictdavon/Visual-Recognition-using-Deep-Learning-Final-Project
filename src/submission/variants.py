"""Variant naming helpers for inference sweeps."""


def make_variant_name(use_wbf,
                      wbf_iou,
                      score_thr,
                      max_per_img,
                      dilate_iters,
                      simple):
    if simple:
        return f"dilate{dilate_iters}"
    prefix = variant_prefix(use_wbf, wbf_iou, score_thr, max_per_img)
    return f"{prefix}_dilate{dilate_iters}"


def variant_prefix(use_wbf, wbf_iou, score_thr, max_per_img):
    parts = []
    if use_wbf:
        parts.append(f"wbf{int(round(wbf_iou * 100)):03d}")
    parts.append(f"score{int(round(score_thr * 1000)):03d}")
    if max_per_img is None:
        parts.append("maxall")
    else:
        parts.append(f"max{max_per_img}")
    return "_".join(parts)
