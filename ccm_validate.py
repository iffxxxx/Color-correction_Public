# ccmvalidate.py — Matlab ccmvalidate.m 대응 파이썬 구현
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

from utils.response_expand import FEATURES                    # {'linear3x3': fn, 'poly9x3': fn, 'root6x3': fn, ...}
from utils.colorspace import linsrgb_to_xyz, xyz_to_lab
from utils.loss import _get_loss_fun

ArrayLike = Union[np.ndarray, List[float], Tuple[float, ...]]

@dataclass
class ValidateParams:
    model: str = 'linear3x3'                  # same as train
    bias: bool = False                        # same as train
    targetcolorspace: str = 'sRGB'            # 'sRGB' (linear sRGB) or 'XYZ'
    refilluminant: str = 'D65'                # for Lab conversion
    observer: str = '1931'                    # '1931' or '1964'
    omitlightness: bool = False               # omit L* in ΔE calc
    metrics: List[str] = None                 # e.g. ['ciede00','ciedelab','mse']
    weights: Optional[np.ndarray] = None      # optional sample weights (for reporting)
    wb_gains: Optional[np.ndarray] = None     # optional camera WB gains (3,). If provided, apply to camera_responses.

def _expand_features(cam_lin: np.ndarray, model: str, bias: bool) -> np.ndarray:
    if model not in FEATURES:
        raise ValueError(f"Unsupported model '{model}'. Available: {list(FEATURES.keys())}")
    A = FEATURES[model](cam_lin)  # (N,F)
    if bias:
        A = np.concatenate([A, np.ones((A.shape[0], 1), dtype=A.dtype)], axis=1)
    return A

def _normalize_weights(N: int, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        return np.ones((N,), dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.size != N:
        raise ValueError("weights length must match number of samples")
    # same normalization convention as train: sum(w) = N
    w = (N * w) / np.sum(w)
    return w

def _mse_per_sample(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.mean((P - T) ** 2, axis=1)

def ccmvalidate(camera_responses: np.ndarray,
                target_responses: np.ndarray,
                matrix: np.ndarray,
                **kwargs) -> Dict[str, np.ndarray]:
    """
    Validate a learned CCM on a set of samples (Matlab ccmvalidate.m 대응).

    Parameters
    ----------
    camera_responses : (N,3) ndarray
        Camera linear RGB (or XYZ in special cases) in [0..1]. **Already scaled/WB-applied** if needed.
        (Matlab 원본도 validation 때는 scale=1로 고정합니다.)
    target_responses : (N,3) ndarray
        Target linear sRGB or XYZ in [0..1], as used in training ('targetcolorspace').
    matrix : (F,3) ndarray
        Trained CCM from ccmtrain (F = number of expanded features (+1 if bias)).

    Keyword-only params (same semantics as Matlab):
        model, bias, targetcolorspace, refilluminant, observer, omitlightness, metrics, weights, wb_gains

    Returns
    -------
    dict with:
        'pred'      : (N,3) predicted responses in training target space (lin sRGB or XYZ)
        'pred_lab'  : (N,3) predicted Lab (Y scaled to 0..100 for conversion)
        'tgt_lab'   : (N,3) target   Lab (Y scaled to 0..100 for conversion)
        metric keys : per-sample arrays for each metric (e.g., 'ciede00','ciedelab','mse', ...)
        'summary'   : {metric: {'mean':..., 'median':..., 'max':..., 'argmax':...}, ...}
    """
    p = ValidateParams(**kwargs)

    cam = np.asarray(camera_responses, dtype=np.float64)
    tgt = np.asarray(target_responses, dtype=np.float64)
    if cam.ndim != 2 or cam.shape[1] != 3 or tgt.shape != cam.shape:
        raise ValueError("camera_responses and target_responses must be (N,3) and same shape")
    if np.any((cam < 0) | (cam > 1)) or np.any((tgt < 0) | (tgt > 1)):
        raise ValueError("Inputs must be in [0,1]. Normalize before validating.")

    N = cam.shape[0]
    w = _normalize_weights(N, p.weights)

    # Apply WB if provided (typical when train returned wb gains to reuse here)
    if p.wb_gains is not None:
        g = np.asarray(p.wb_gains, dtype=np.float64).reshape(1, 3)
        cam = np.clip(cam * g, 0.0, 1.0)

    # Feature expansion (NO scaling in validate; Matlab sets scale=1 here)
    A = _expand_features(cam, p.model, p.bias)       # (N,F)
    M = np.asarray(matrix, dtype=np.float64)         # (F,3)
    if M.shape[0] != A.shape[1] or M.shape[1] != 3:
        raise ValueError(f"matrix shape {M.shape} incompatible with expanded features {A.shape}")

    # Predicted responses in training target space (lin sRGB or XYZ)
    pred = A @ M                                     # (N,3)
    pred = np.clip(pred, 0.0, 1.0)                   # keep in range for Lab conversion

    # Both predicted and target -> Lab for ΔE metrics
    if p.targetcolorspace.lower() == 'srgb':
        pred_xyz = linsrgb_to_xyz(pred)
        tgt_xyz  = linsrgb_to_xyz(tgt)
    elif p.targetcolorspace.lower() == 'xyz':
        pred_xyz = pred
        tgt_xyz  = tgt
    else:
        raise ValueError("targetcolorspace must be 'sRGB' or 'XYZ'")

    pred_lab = xyz_to_lab(pred_xyz, p.refilluminant, p.observer)
    tgt_lab  = xyz_to_lab(tgt_xyz,  p.refilluminant, p.observer)

    # Metrics
    metrics = p.metrics if p.metrics is not None else ['ciede00', 'ciedelab']
    results: Dict[str, np.ndarray] = {
        'pred': pred,
        'pred_lab': pred_lab,
        'tgt_lab': tgt_lab,
    }

    for m in metrics:
        ml = m.lower()
        if ml == 'mse':
            vals = _mse_per_sample(pred, tgt)
        else:
            mfun = _get_loss_fun(ml)  # returns callable(pred_lab, tgt_lab, omitlightness)
            vals = mfun(pred_lab, tgt_lab, p.omitlightness)
        # store raw per-sample and weighted summary
        results[ml] = vals

    # Summary (weighted mean; median/max are unweighted like Matlab prints)
    summary: Dict[str, Dict[str, float]] = {}
    for m in metrics:
        ml = m.lower()
        vals = results[ml]
        mean_w = float(np.sum(vals * w) / np.sum(w))
        med = float(np.median(vals))
        mx = float(np.max(vals))
        argmx = int(np.argmax(vals))
        summary[ml] = {'mean': mean_w, 'median': med, 'max': mx, 'argmax': argmx}
    results['summary'] = summary
    
    return results


# -------------------------- CLI-style helper (optional) -------------------------
if __name__ == "__main__":
    import argparse, json, os

    ap = argparse.ArgumentParser()
    ap.add_argument("--cam_csv", type=str, required=True, help="CSV with columns: idx,R,G,B (in [0..1])")
    ap.add_argument("--tgt_csv", type=str, required=True, help="CSV with columns: idx,R,G,B or idx,X,Y,Z (in [0..1])")
    ap.add_argument("--matrix_json", type=str, required=True, help="JSON file saved from training (contains 'M', and optional 'wb')")
    ap.add_argument("--model", type=str, default="linear3x3")
    ap.add_argument("--bias", action="store_true")
    ap.add_argument("--targetcolorspace", type=str, default="sRGB", choices=["sRGB","XYZ"])
    ap.add_argument("--observer", type=str, default="1931", choices=["1931","1964"])
    ap.add_argument("--refilluminant", type=str, default="D65", choices=["A","C","D50","D55","D65","D75","F2","F11"])
    ap.add_argument("--omitlightness", action="store_true")
    ap.add_argument("--metrics", type=str, nargs="*", default=["ciede00","ciedelab","mse"])
    ap.add_argument("--out_json", type=str, default="ccm_validate_results.json")
    args = ap.parse_args()

    import csv
    def load_rgb_csv(path):
        rows=[]
        with open(path,"r",newline="",encoding="utf-8") as f:
            r=csv.DictReader(f)
            # accept R/G/B or X/Y/Z naming
            for row in r:
                if all(k in row for k in ("R","G","B")):
                    rows.append([float(row["R"]), float(row["G"]), float(row["B"])])
                else:
                    rows.append([float(row["X"]), float(row["Y"]), float(row["Z"])])
        arr = np.asarray(rows, dtype=np.float64)
        if arr.max() > 1.0:
            arr = arr / 100.0 if args.targetcolorspace=="XYZ" else arr / 255.0
        return arr

    cam = load_rgb_csv(args.cam_csv)
    tgt = load_rgb_csv(args.tgt_csv)

    with open(args.matrix_json,"r",encoding="utf-8") as f:
        payload = json.load(f)
    M = np.asarray(payload["M"], dtype=np.float64)
    wb = np.asarray(payload["wb"], dtype=np.float64) if ("wb" in payload and payload["wb"] is not None) else None

    out = ccmvalidate(
        cam, tgt, M,
        model=args.model,
        bias=args.bias,
        targetcolorspace=args.targetcolorspace,
        observer=args.observer,
        refilluminant=args.refilluminant,
        omitlightness=args.omitlightness,
        metrics=args.metrics,
        wb_gains=wb
    )

    # save brief summary
    to_save = {"summary": out["summary"]}
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(to_save, f, indent=2)
    print(json.dumps(to_save, indent=2))
