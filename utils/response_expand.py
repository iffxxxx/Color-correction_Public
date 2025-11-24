import numpy as np

# -------------------- Feature expansion --------------------

def _split_rgb(RGB: np.ndarray):
    R = RGB[:, 0:1]
    G = RGB[:, 1:2]
    B = RGB[:, 2:3]
    return R, G, B

def feat_linear3x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = responses;
    return RGB  # Nx3

def feat_poly4x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = [responses, R.*G.*B];  % N*4
    R, G, B = _split_rgb(RGB)
    RGBprod = R * G * B
    return np.concatenate([RGB, RGBprod], axis=1)  # Nx4

def feat_poly6x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = [responses, R.*G, R.*B, G.*B];  % N*6
    R, G, B = _split_rgb(RGB)
    RG, RB, GB = R * G, R * B, G * B
    return np.concatenate([RGB, RG, RB, GB], axis=1)  # Nx6

def feat_poly7x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = [responses, R.*G, R.*B, G.*B, R.*G.*B];  % N*7
    R, G, B = _split_rgb(RGB)
    RG, RB, GB = R * G, R * B, G * B
    RGBprod = R * G * B
    return np.concatenate([RGB, RG, RB, GB, RGBprod], axis=1)  # Nx7

def feat_poly9x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = [responses, R.*G, R.*B, G.*B, R.^2, G.^2, B.^2];  % N*9
    R, G, B = _split_rgb(RGB)
    RG, RB, GB = R * G, R * B, G * B
    R2, G2, B2 = R * R, G * G, B * B
    return np.concatenate([RGB, RG, RB, GB, R2, G2, B2], axis=1)  # Nx9

def feat_root6x3(RGB: np.ndarray) -> np.ndarray:
    # expanded = [responses, sqrt(R.*G), sqrt(R.*B), sqrt(G.*B)];  % N*6
    R, G, B = _split_rgb(RGB)
    RG = np.sqrt(np.clip(R * G, 0, None))
    RB = np.sqrt(np.clip(R * B, 0, None))
    GB = np.sqrt(np.clip(G * B, 0, None))
    return np.concatenate([RGB, RG, RB, GB], axis=1)  # Nx6

def feat_root13x3(RGB: np.ndarray) -> np.ndarray:
    R, G, B = _split_rgb(RGB)

    # sqrt terms
    RG_s = np.sqrt(np.clip(R * G, 0, None))
    RB_s = np.sqrt(np.clip(R * B, 0, None))
    GB_s = np.sqrt(np.clip(G * B, 0, None))

    # cube-root terms  (·)^(1/3)  => np.cbrt(...)
    RG2_c = np.cbrt(np.clip(R * (G**2), 0, None))
    RB2_c = np.cbrt(np.clip(R * (B**2), 0, None))
    GB2_c = np.cbrt(np.clip(G * (B**2), 0, None))

    GR2_c = np.cbrt(np.clip(G * (R**2), 0, None))
    BR2_c = np.cbrt(np.clip(B * (R**2), 0, None))
    BG2_c = np.cbrt(np.clip(B * (G**2), 0, None))

    RGB_c = np.cbrt(np.clip(R * G * B, 0, None))

    return np.concatenate(
        [RGB, RG_s, RB_s, GB_s, RG2_c, RB2_c, GB2_c, GR2_c, BR2_c, BG2_c, RGB_c],
        axis=1
    )
    
    
FEATURES = {
    "linear3x3": feat_linear3x3,
    "poly4x3":   feat_poly4x3,
    "poly6x3":   feat_poly6x3,
    "poly7x3":   feat_poly7x3,
    "poly9x3":   feat_poly9x3,
    "root6x3":   feat_root6x3,
    "root13x3":  feat_root13x3,
}

# === basis.py 마지막에 추가 ===
def make_design(X, feat_name: str, add_bias: bool = False):
    """
    X: (N,3) 선형 RGB 또는 XYZ
    feat_name: 'linear3x3' | 'root6x3' | 'root13x3' | 'poly4x3' | 'poly6x3' | 'poly7x3' | 'poly9x3' ...
    add_bias: True면 마지막 열에 1 추가
    return: (N, F[+1])
    """
    name = feat_name.lower()
    if name in ("linear3x3", "linear", "lin"):
        Phi = feat_linear3x3(X)
    elif name in ("root6x3", "rootpoly6x3", "root6"):
        Phi = feat_root6x3(X)
    elif name in ("root13x3", "rootpoly13x3", "root13"):
        Phi = feat_root13x3(X)
    elif name in ("poly4x3", "poly4"):
        Phi = feat_poly4x3(X)
    elif name in ("poly6x3", "poly6"):
        Phi = feat_poly6x3(X)
    elif name in ("poly7x3", "poly7"):
        Phi = feat_poly7x3(X)
    elif name in ("poly9x3", "poly9"):
        Phi = feat_poly9x3(X)
    else:
        raise ValueError(f"Unknown feature name: {feat_name}")
    if add_bias:
        Phi = np.hstack([Phi, np.ones((Phi.shape[0], 1), dtype=Phi.dtype)])
    return Phi
