# colorspace.py
# Color space utilities consolidated in one module:
# - sRGB gamma <-> linear
# - linear sRGB <-> XYZ (D65)
# - XYZ <-> CIELab (observer 1931/1964, multiple reference whites)
# - White point tables / helpers

from __future__ import annotations
import numpy as np
from typing import Literal, Tuple

# ------------------------------- sRGB gamma utils -------------------------------

def srgb_to_linear(s: np.ndarray) -> np.ndarray:
    """sRGB (gamma-encoded, [0..1]) -> linear sRGB ([0..1])"""
    s = np.asarray(s, dtype=np.float64)
    s = np.clip(s, 0.0, 1.0)
    out = np.empty_like(s)
    mask = s <= 0.04045
    out[mask] = s[mask] / 12.92
    out[~mask] = ((s[~mask] + 0.055) / 1.055) ** 2.4
    return out

def linear_to_srgb(l: np.ndarray) -> np.ndarray:
    """linear sRGB ([0..1]) -> sRGB (gamma-encoded, [0..1])"""
    l = np.asarray(l, dtype=np.float64)
    l = np.clip(l, 0.0, 1.0)
    out = np.empty_like(l)
    mask = l <= 0.0031308
    out[mask] = 12.92 * l[mask]
    out[~mask] = 1.055 * (l[~mask] ** (1/2.4)) - 0.055
    return out

# ------------------------- linear sRGB <-> XYZ (D65) ----------------------------

# CIE XYZ <-> linear sRGB conversion matrices (D65, 2°)
# (Same as MATLAB's default xyz2rgb/rgb2xyz for sRGB primaries, D65 white)
M_RGB_to_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041]
], dtype=np.float64)
M_XYZ_to_RGB = np.linalg.inv(M_RGB_to_XYZ)

def linsrgb_to_xyz(rgb_lin: np.ndarray) -> np.ndarray:
    """
    (감마 전) linear sRGB -> XYZ
    rgb_lin: (...,3), values in [0..1] typically
    """
    rgb_lin = np.asarray(rgb_lin, dtype=np.float64)
    return np.tensordot(rgb_lin, M_RGB_to_XYZ.T, axes=1)

def xyz_to_linsrgb(xyz: np.ndarray) -> np.ndarray:
    """
    XYZ -> (감마 전) linear sRGB
    xyz: (...,3)
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    return np.tensordot(xyz, M_XYZ_to_RGB.T, axes=1)

# --------------------------- White points (Xn,Yn,Zn) ----------------------------

# CIE standard illuminants' reference whites (Yn = 1). Values below are common
# 2° (1931) and 10° (1964) observer sets. Units are relative (Y = 1).
# Sources widely used in color libraries; small rounding diffs vs other tables are fine.
WHITE_2deg = {
    "A":   (1.09850, 1.00000, 0.35585),
    "C":   (0.98074, 1.00000, 1.18232),
    "D50": (0.96422, 1.00000, 0.82521),
    "D55": (0.95682, 1.00000, 0.92149),
    "D65": (0.95047, 1.00000, 1.08883),
    "D75": (0.94972, 1.00000, 1.22638),
    "F2":  (0.99186, 1.00000, 0.67393),
    "F11": (1.00962, 1.00000, 0.64350),
}

WHITE_10deg = {
    "A":   (1.11144, 1.00000, 0.35200),
    "C":   (0.97285, 1.00000, 1.16145),
    "D50": (0.96721, 1.00000, 0.81427),
    "D55": (0.95800, 1.00000, 0.90926),
    "D65": (0.94810, 1.00000, 1.07304),
    "D75": (0.94416, 1.00000, 1.20641),
    "F2":  (1.03280, 1.00000, 0.69026),
    "F11": (1.03866, 1.00000, 0.65627),
}

Observer = Literal["1931", "1964"]

def whitepoint(illuminant: str = "D65",
               observer: Observer = "1931") -> Tuple[float, float, float]:
    """
    Return (Xn, Yn, Zn) with Yn=1 for given illuminant and observer.
    """
    key = illuminant.upper()
    if observer == "1931":
        table = WHITE_2deg
    elif observer == "1964":
        table = WHITE_10deg
    else:
        raise ValueError("observer must be '1931' or '1964'")
    if key not in table:
        raise ValueError(f"Unsupported illuminant '{illuminant}'. "
                         f"Use one of: {sorted(table.keys())}")
    return table[key]

# ------------------------------- XYZ <-> Lab ------------------------------------

# CIE Lab constants
_EPS = 216/24389  # ~0.008856
_KAP = 24389/27   # ~903.3

def _f_t(t: np.ndarray) -> np.ndarray:
    # helper f(t) for Lab
    c = np.cbrt(np.clip(t, 0.0, None))
    mask = t > _EPS
    out = np.empty_like(c)
    out[mask] = c[mask]
    out[~mask] = ( _KAP * t[~mask] + 16.0 ) / 116.0
    return out

def _finv(u: np.ndarray) -> np.ndarray:
    # inverse of f(t) (for Lab -> XYZ)
    u3 = u**3
    mask = u3 > _EPS
    out = np.empty_like(u)
    out[mask] = u3[mask]
    out[~mask] = (116.0*u[~mask] - 16.0) / _KAP
    return out

def xyz_to_lab(xyz: np.ndarray,
               illuminant: str = "D65",
               observer: Observer = "1931") -> np.ndarray:
    """
    XYZ -> CIELab (L*, a*, b*). xyz is (...,3) with Y typically in [0..1] or [0..100]/scaled.
    The conversion uses reference white (Xn,Yn,Zn) with Yn=1 internally.
    If your XYZ is on 0..100 scale, divide by 100 before and multiply back if needed.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    Xn, Yn, Zn = whitepoint(illuminant, observer)
    # Normalize by white
    X = xyz[..., 0] / Xn
    Y = xyz[..., 1] / Yn
    Z = xyz[..., 2] / Zn
    fx = _f_t(X)
    fy = _f_t(Y)
    fz = _f_t(Z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1)

def lab_to_xyz(lab: np.ndarray,
               illuminant: str = "D65",
               observer: Observer = "1931") -> np.ndarray:
    """
    CIELab -> XYZ. Returns XYZ with the same nominal scaling used internally (Yn=1).
    If you need XYZ on 0..100 scale, multiply by 100 afterwards.
    """
    lab = np.asarray(lab, dtype=np.float64)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + (a / 500.0)
    fz = fy - (b / 200.0)
    Xn, Yn, Zn = whitepoint(illuminant, observer)
    X = Xn * _finv(fx)
    Y = Yn * _finv(fy)
    Z = Zn * _finv(fz)
    return np.stack([X, Y, Z], axis=-1)

# --------------------------- Convenience wrappers -------------------------------

# MATLAB counterparts naming:
# - linsrgb2xyz.m  -> linsrgb_to_xyz
# - xyz2linsrgb.m  -> xyz_to_linsrgb
# - xyz2lab_.m     -> xyz_to_lab  (note: MATLAB version scales XYZ*100; we use Yn=1)
# - lab2xyz_.m     -> lab_to_xyz

# For common 0..1 vs 0..100 XYZ scaling:
def xyz01_to_lab(xyz01: np.ndarray, illuminant="D65", observer: Observer="1931") -> np.ndarray:
    """XYZ on 0..1 scale -> Lab"""
    return xyz_to_lab(xyz01, illuminant, observer)

def lab_to_xyz01(lab: np.ndarray, illuminant="D65", observer: Observer="1931") -> np.ndarray:
    """Lab -> XYZ on 0..1 scale"""
    return lab_to_xyz(lab, illuminant, observer)

def xyz100_to_lab(xyz100: np.ndarray, illuminant="D65", observer: Observer="1931") -> np.ndarray:
    """XYZ on 0..100 scale -> Lab"""
    return xyz_to_lab(np.asarray(xyz100, dtype=np.float64) / 100.0, illuminant, observer)

def lab_to_xyz100(lab: np.ndarray, illuminant="D65", observer: Observer="1931") -> np.ndarray:
    """Lab -> XYZ on 0..100 scale"""
    return lab_to_xyz(lab, illuminant, observer) * 100.0

# ------------------------------ Quick self-test ---------------------------------
if __name__ == "__main__":
    # White should map to L≈100, a≈0, b≈0
    Xn, Yn, Zn = whitepoint("D65", "1931")
    xyz_white = np.array([Xn, Yn, Zn])
    lab_white = xyz_to_lab(xyz_white)
    print("Lab(D65 white):", lab_white)

    # Round trip test
    lab = np.array([50.0, 20.0, -30.0])
    xyz = lab_to_xyz(lab)
    lab_rt = xyz_to_lab(xyz)
    print("Round-trip Lab -> XYZ -> Lab:", lab_rt)

    # sRGB linear round trip (gray)
    rgb_lin = np.array([0.18, 0.18, 0.18])
    xyz = linsrgb_to_xyz(rgb_lin)
    rgb_lin_rt = xyz_to_linsrgb(xyz)
    print("lin sRGB round-trip:", rgb_lin_rt)
