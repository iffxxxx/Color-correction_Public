# ccmapply.py — Matlab ccmapply.m 대응 파이썬 구현 (fixed: scale 적용)
from __future__ import annotations
import numpy as np
from typing import Optional, Tuple

from utils.response_expand import FEATURES  # {'linear3x3': fn, 'poly4x3': fn, 'poly6x3': fn, 'poly7x3': fn, 'poly9x3': fn, 'root6x3': fn, 'root13x3': fn}

def _expand_features(cam: np.ndarray, model: str, bias: bool) -> np.ndarray:
    """
    cam : (N,3) camera responses in [0..1], linear domain
    """
    if model not in FEATURES:
        raise ValueError(f"Unsupported model '{model}'. Available: {list(FEATURES.keys())}")
    A = FEATURES[model](cam)  # (N,F)
    if bias:
        A = np.concatenate([A, np.ones((A.shape[0], 1), dtype=A.dtype)], axis=1)
    return A

def ccmapply(camera_responses: np.ndarray,
             model: str,
             matrix: np.ndarray,
             *,
             scale: float = 1.0,
             bias: bool = False,
             wb_gains: Optional[np.ndarray] = None,
             clip_range: Optional[Tuple[float, float]] = (0.0, 1.0)) -> np.ndarray:
    """
    Apply a trained Color Correction Matrix (CCM) to camera responses.
    (Matlab ccmapply.m에 대응)

    Parameters
    ----------
    camera_responses : (N,3) ndarray
        Camera linear RGB responses in [0..1] (or XYZ in 특수 케이스).
        *주의*: 디모자이킹/블랙레벨/디감마 등은 호출 전 처리되어야 합니다.
    model : str
        'linear3x3' | 'poly4x3' | 'poly6x3' | 'poly7x3' | 'poly9x3' | 'root6x3' | 'root13x3'
    matrix : (F,3) ndarray
        Trained CCM. F는 model(+bias)에 따른 특징 수.
    scale : float, optional
        MATLAB 정의와 동일: **camera_responses에 곱해지는 스칼라**.
        (MATLAB: predicted = (scale * expanded_cam) * M == (expanded(scale*cam)) * M)
        유효하지 않은 값(<=0, NaN)이면 1.0로 간주.
    bias : bool, optional
        True일 경우 확장특징 마지막 열에 상수항(ones) 추가. (학습 때와 동일해야 함)
    wb_gains : (3,) ndarray or None
        선택: 카메라 응답에 적용할 화이트밸런스 게인. 제공되면 per-channel 곱.
        (학습과 동일한 WB를 적용하고 싶을 때 사용)
    clip_range : (min,max) or None
        예측값을 범위에 맞춰 잘라냄. None이면 클리핑 생략.

    Returns
    -------
    predicted_responses : (N,3) ndarray
        Target space(선형 sRGB 또는 XYZ)에서의 예측 응답.
    """
    cam = np.asarray(camera_responses, dtype=np.float64)
    if cam.ndim != 2 or cam.shape[1] != 3:
        raise ValueError("camera_responses must be a (N,3) array")

    # (선택) WB 적용
    if wb_gains is not None:
        g = np.asarray(wb_gains, dtype=np.float64).reshape(1, 3)
        cam = cam * g

    # MATLAB과 동일: scale을 camera_responses에 먼저 곱하고 0..1로 클리핑
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    cam = np.clip(cam, 0.0, 1.0)
    # [TEST] cam = np.clip(scale * cam, 0.0, 1.0)

    # 특징 확장
    A = _expand_features(cam, model, bias)  # (N,F)

    # 행렬 곱
    M = np.asarray(matrix, dtype=np.float64)
    if M.ndim != 2 or M.shape[1] != 3:
        raise ValueError(f"matrix must be (F,3), got {M.shape}")
    if M.shape[0] != A.shape[1]:
        raise ValueError(f"matrix rows {M.shape[0]} != expanded features {A.shape[1]} for model='{model}', bias={bias}")

    predicted = A @ M  # (N,3)

    if clip_range is not None:
        lo, hi = clip_range
        predicted = np.clip(predicted, lo, hi)

    return predicted


# ------------------------ 이미지 적용용 헬퍼 ------------------------

def ccmapply_image(img_lin: np.ndarray,
                   model: str,
                   matrix: np.ndarray,
                   scale: float = 1.0,
                   *,
                   bias: bool = False,
                   wb_gains: Optional[np.ndarray] = None,
                   clip_range: Optional[Tuple[float, float]] = (0.0, 1.0)) -> np.ndarray:
    """
    이미지(선형 RGB 또는 XYZ, H×W×3)에 CCM 적용. 각 픽셀을 행벡터로 간주해 ccmapply 수행.
    """
    if img_lin.ndim != 3 or img_lin.shape[2] != 3:
        raise ValueError("img_lin must be H×W×3")
    H, W, _ = img_lin.shape
    flat = img_lin.reshape(-1, 3)
    out = ccmapply(flat, model, matrix, scale=scale, bias=bias, wb_gains=wb_gains, clip_range=clip_range)
    return out.reshape(H, W, 3)
