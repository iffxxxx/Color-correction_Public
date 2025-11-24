import numpy as np
# ========================= Loss functions (per-sample) =========================

def _omit_L_if_needed(pred_lab: np.ndarray, tgt_lab: np.ndarray, omitlightness: bool):
    if not omitlightness:
        return pred_lab, tgt_lab
    # L* 성분을 동일하게 맞춰서(=밝기 영향 제거) 색차를 계산
    p = pred_lab.copy()
    p[:, 0] = tgt_lab[:, 0]
    return p, tgt_lab

def ciedelab(pred_lab: np.ndarray, tgt_lab: np.ndarray, omitlightness: bool=False) -> np.ndarray:
    # CIE76: Euclidean in Lab
    p, t = _omit_L_if_needed(pred_lab, tgt_lab, omitlightness)
    return np.linalg.norm(p - t, axis=1)

def _ciede94_core(lab1, lab2, app='graphic'):
    # app='graphic' (kL=1, K1=0.045, K2=0.015)  / 'textile' (kL=2...)
    if app == 'textile':
        kL = 2; K1 = 0.048; K2 = 0.014
    else:
        kL = 1; K1 = 0.045; K2 = 0.015
    L1, a1, b1 = lab1.T
    L2, a2, b2 = lab2.T
    C1 = np.sqrt(a1*a1 + b1*b1)
    C2 = np.sqrt(a2*a2 + b2*b2)
    dL = L1 - L2
    dC = C1 - C2
    da = a1 - a2
    db = b1 - b2
    dH = np.sqrt(np.clip(da*da + db*db - dC*dC, 0.0, None))
    SL = 1.0
    SC = 1.0 + K1*C1
    SH = 1.0 + K2*C1
    kC = kH = 1.0
    return np.sqrt((dL/(kL*SL))**2 + (dC/(kC*SC))**2 + (dH/(kH*SH))**2)

def ciede94(pred_lab: np.ndarray, tgt_lab: np.ndarray, omitlightness: bool=False, app='graphic') -> np.ndarray:
    p, t = _omit_L_if_needed(pred_lab, tgt_lab, omitlightness)
    return _ciede94_core(p, t, app=app)

def _deltaE2000(lab1, lab2):
    # CIEDE2000 구현 (표준식)
    L1, a1, b1 = lab1.T
    L2, a2, b2 = lab2.T
    # 중간 변수들
    C1 = np.sqrt(a1*a1 + b1*b1)
    C2 = np.sqrt(a2*a2 + b2*b2)
    Cm = 0.5*(C1 + C2)
    G = 0.5*(1 - np.sqrt((Cm**7)/((Cm**7)+ (25**7))))
    a1p = (1+G)*a1
    a2p = (1+G)*a2
    C1p = np.sqrt(a1p*a1p + b1*b1)
    C2p = np.sqrt(a2p*a2p + b2*b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(dh > 180, dh - 360, dh)
    dh = np.where(dh < -180, dh + 360, dh)
    dHp = 2*np.sqrt(C1p*C2p)*np.sin(np.radians(dh/2.0))
    Lp = 0.5*(L1 + L2)
    Cp = 0.5*(C1p + C2p)
    # mean hue
    hp = np.where(np.abs(h1p - h2p) <= 180, 0.5*(h1p + h2p),
                  0.5*(h1p + h2p + 360)) % 360
    T = 1 - 0.17*np.cos(np.radians(hp - 30)) + 0.24*np.cos(np.radians(2*hp)) + \
        0.32*np.cos(np.radians(3*hp + 6)) - 0.20*np.cos(np.radians(4*hp - 63))
    d_ro = 30 * np.exp(- ((hp - 275)/25)**2 )
    RC = 2*np.sqrt((Cp**7)/((Cp**7) + (25**7)))
    SL = 1 + (0.015*(Lp - 50)**2)/np.sqrt(20 + (Lp - 50)**2)
    SC = 1 + 0.045*Cp
    SH = 1 + 0.015*Cp*T
    RT = -np.sin(np.radians(2*d_ro)) * RC
    kL = kC = kH = 1.0
    return np.sqrt(
        (dLp/(kL*SL))**2 +
        (dCp/(kC*SC))**2 +
        (dHp/(kH*SH))**2 +
        RT*(dCp/(kC*SC))*(dHp/(kH*SH))
    )

def ciede00(pred_lab: np.ndarray, tgt_lab: np.ndarray, omitlightness: bool=False) -> np.ndarray:
    p, t = _omit_L_if_needed(pred_lab, tgt_lab, omitlightness)
    return _deltaE2000(p, t)

def cmcde(pred_lab: np.ndarray, tgt_lab: np.ndarray, omitlightness: bool=False, l=2, c=1) -> np.ndarray:
    # CMC(l:c) with default 2:1
    p, t = _omit_L_if_needed(pred_lab, tgt_lab, omitlightness)
    L1, a1, b1 = p.T
    L2, a2, b2 = t.T
    C1 = np.sqrt(a1*a1 + b1*b1)
    C2 = np.sqrt(a2*a2 + b2*b2)
    dL = L1 - L2
    dC = C1 - C2
    da = a1 - a2
    db = b1 - b2
    dH2 = np.clip(da*da + db*db - dC*dC, 0.0, None)

    H1 = (np.degrees(np.arctan2(b1, a1)) + 360) % 360
    F = np.sqrt((C1**4) / (C1**4 + 1900))
    T = np.where((H1 >= 164) & (H1 <= 345), 0.56 + np.abs(0.2*np.cos(np.radians(H1 + 168))), 0.36 + np.abs(0.4*np.cos(np.radians(H1 + 35))))
    SL = np.where(L1 < 16, 0.511, (0.040975*L1)/(1 + 0.01765*L1))
    SC = 0.0638*C1/(1 + 0.0131*C1) + 0.638
    SH = SC*(F*T + 1 - F)
    return np.sqrt((dL/(l*SL))**2 + (dC/(c*SC))**2 + (dH2/(SH**2)))

def _get_loss_fun(name: str):
    nm = name.lower()
    if nm == 'mse':
        return 'mse'
    if nm == 'ciede00':
        return ciede00
    if nm == 'ciede94':
        # 고정: graphic 애플리케이션 파라미터
        return lambda p, t, omit: ciede94(p, t, omit, app='graphic')
    if nm == 'ciedelab':
        return ciedelab
    if nm == 'cmcde':
        return cmcde
    raise ValueError(f"Unknown loss/metric: {name}")