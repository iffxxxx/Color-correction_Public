# ccmtrain.py — MATLAB ccmtrain.m 파이썬 구현 (SQP + Active-Set QP + MATLAB형 로그)
from __future__ import annotations
import numpy as np
import numpy.linalg as npl
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import json, os

# 프로젝트 유틸
from utils.response_expand import FEATURES              # {'linear3x3': fn, 'root6x3': fn, ...}
from utils.colorspace import linsrgb_to_xyz, xyz_to_lab, whitepoint
from utils.loss import _get_loss_fun
from utils import colorspace


# ==============================
# 수치 유틸
# ==============================
def _num_grad(fun, x, eps=1e-6):
    g = np.zeros_like(x, dtype=float)
    for i in range(x.size):
        xi = x[i]
        x[i] = xi + eps
        fp = fun(x)
        x[i] = xi - eps
        fm = fun(x)
        x[i] = xi
        g[i] = (fp - fm) / (2.0 * eps)
    return g

def _clip_bounds(x, bounds):
    if bounds is None:
        return x
    lo = np.array([b[0] for b in bounds], dtype=float)
    hi = np.array([b[1] for b in bounds], dtype=float)
    return np.minimum(np.maximum(x, lo), hi)

def _feas_inf_norm(Aeq, beq, x):
    if Aeq is None or Aeq.size == 0:
        return 0.0
    return float(np.max(np.abs(Aeq @ x - beq)))

def _project_eq_linear(Aeq, beq, x):
    if Aeq is None or Aeq.size == 0:
        return x
    At = Aeq.T
    rhs = Aeq @ x - beq
    lam = npl.lstsq(Aeq @ At, rhs, rcond=None)[0]
    return x - At @ lam

def _kkt_first_order_opt_inf(g, x, Aeq, bounds, tol_act=1e-12):
    """경계/등식 제약에 대한 projected gradient ∞-norm 근사."""
    pg = g.copy()
    n = g.size
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)
        for i in range(n):
            at_lo = (not np.isinf(lo[i])) and (x[i] - lo[i] <= tol_act)
            at_hi = (not np.isinf(hi[i])) and (hi[i] - x[i] <= tol_act)
            if at_lo and g[i] > 0:
                pg[i] = 0.0
            if at_hi and g[i] < 0:
                pg[i] = 0.0
    if Aeq is not None and Aeq.size:
        At = Aeq.T
        inv = npl.lstsq(Aeq @ At, np.eye(Aeq.shape[0]), rcond=None)[0]
        P = np.eye(n) - At @ inv @ Aeq
        pg = P @ pg
    return float(np.linalg.norm(pg, ord=np.inf))


# ==============================
# 내부 QP 해법: Active-Set (Equality + Bounds)
# ==============================
def _qp_active_set_equality_bounds(H, g, Aeq, beq, x, bounds,
                                   max_qp_iter=50, tol=1e-10, tol_act=1e-12):
    """
    QP:  minimize 0.5 p^T H p + g^T p
         s.t.     Aeq p = - (Aeq x - beq)
                  lo <= x + p <= hi
    반환: p (direction), active_set dict
    """
    n = g.size
    ceq = (Aeq @ x - beq) if (Aeq is not None and Aeq.size) else None

    if bounds is None:
        lo = -np.inf * np.ones(n)
        hi =  np.inf * np.ones(n)
    else:
        lo = np.array([b[0] for b in bounds], dtype=float)
        hi = np.array([b[1] for b in bounds], dtype=float)

    W_eq = []
    if Aeq is not None and Aeq.size:
        Aeq_rows = Aeq.shape[0]
        W_eq = list(range(Aeq_rows))

    W_b = []
    for i in range(n):
        if not np.isinf(lo[i]) and (x[i] - lo[i] <= tol_act):
            W_b.append((i, 'L'))
        elif not np.isinf(hi[i]) and (hi[i] - x[i] <= tol_act):
            W_b.append((i, 'U'))

    def build_Aw_cw():
        rows = 0
        mats = []
        rhs = []
        if Aeq is not None and Aeq.size:
            mats.append(Aeq)
            rhs.append(-ceq)
            rows += Aeq.shape[0]
        if len(W_b) > 0:
            Am = np.zeros((len(W_b), n), dtype=float)
            bm = np.zeros((len(W_b),), dtype=float)
            for r, (idx, kind) in enumerate(W_b):
                Am[r, idx] = 1.0
                bm[r] = (lo[idx] - x[idx]) if kind == 'L' else (hi[idx] - x[idx])
            mats.append(Am); rhs.append(bm); rows += len(W_b)
        if rows == 0:
            return None, None
        Awrk = np.vstack(mats)
        cwrk = np.concatenate(rhs)
        return Awrk, cwrk

    p = np.zeros(n)
    for _ in range(max_qp_iter):
        Awrk, cwrk = build_Aw_cw()
        if Awrk is None:
            try: p = -npl.solve(H + 1e-12*np.eye(n), g)
            except npl.LinAlgError: p = -g
        else:
            m = Awrk.shape[0]
            K = np.block([[H + 1e-12*np.eye(n), Awrk.T],
                          [Awrk, np.zeros((m, m))]])
            rhs = np.hstack([-g, cwrk])
            sol = npl.lstsq(K, rhs, rcond=None)[0]
            p = sol[:n]; lam = sol[n:]

        if float(np.linalg.norm(p)) <= tol:
            if Awrk is None:
                return p, {'W_eq': W_eq, 'W_b': W_b}
            n_eq = len(W_eq) if (Aeq is not None and Aeq.size) else 0
            lam_b  = lam[n_eq:] if len(W_b) > 0 else np.array([])
            if len(W_b) > 0 and lam_b.size > 0:
                idx_min = None; min_val = 0.0
                for j, mu in enumerate(lam_b):
                    if mu < min_val:
                        min_val = mu; idx_min = j
                if idx_min is not None:
                    W_b.pop(idx_min); continue
            return p, {'W_eq': W_eq, 'W_b': W_b}

        t = 1.0; hit = None
        for i in range(n):
            if p[i] > 0 and not np.isinf(hi[i]):
                t_i = (hi[i] - x[i]) / p[i]
                if t_i < t: t, hit = t_i, (i, 'U')
            elif p[i] < 0 and not np.isinf(lo[i]):
                t_i = (lo[i] - x[i]) / p[i]
                if t_i < t: t, hit = t_i, (i, 'L')

        if t < 1.0 - 1e-12 and hit is not None:
            i_hit, kind = hit
            x = np.minimum(np.maximum(x + t * p, lo), hi)
            if (i_hit, kind) not in W_b:
                W_b.append((i_hit, kind))
            if Aeq is not None and Aeq.size:
                ceq = (Aeq @ x - beq)
            continue
        else:
            return p, {'W_eq': W_eq, 'W_b': W_b}

    return p, {'W_eq': W_eq, 'W_b': W_b}


# ==============================
# 외부 SQP: 내부 QP(Active-Set) + Line Search
# ==============================
def sqp_minimize(fun, x0, Aeq=None, beq=None, bounds=None,
                 maxiter=400, tol=1e-10, c1=1e-4, ls_beta=0.5, eps_grad=1e-6,
                 callback=None, max_qp_iter=50, get_nfev=None):
    """
    - 외부: BFGS로 라그랑지안 헤시안 근사 갱신
    - 내부: Active-Set QP로 search direction 계산
    - 라인서치: Armijo
    - callback(x, info) with info={'f','g','feas','step','kkt','alpha','normp','nfev'}
    """
    x = x0.astype(float).copy()
    n = x.size

    if Aeq is not None and Aeq.size:
        x = _project_eq_linear(Aeq, beq, x)
    x = _clip_bounds(x, bounds)

    H = np.eye(n)
    f = fun(x)
    g = _num_grad(fun, x, eps=eps_grad)
    feas = _feas_inf_norm(Aeq, beq, x)
    kkt = _kkt_first_order_opt_inf(g, x, Aeq, bounds)
    if callback is not None:
        callback(x, {'f': f, 'g': g, 'feas': feas, 'step': 0.0, 'kkt': kkt,
                     'alpha': 0.0, 'normp': 0.0, 'nfev': (get_nfev() if get_nfev else None)})

    for it in range(1, maxiter + 1):
        p, _ws = _qp_active_set_equality_bounds(
            H=H, g=g, Aeq=Aeq, beq=beq, x=x, bounds=bounds,
            max_qp_iter=max_qp_iter, tol=tol
        )

        def tmax_with_bounds(x, p, bounds):
            if bounds is None:
                return 1.0
            lo = np.array([b[0] for b in bounds], dtype=float)
            hi = np.array([b[1] for b in bounds], dtype=float)
            tmax = 1.0
            for i in range(n):
                if p[i] > 0 and not np.isinf(hi[i]):
                    tmax = min(tmax, (hi[i] - x[i]) / p[i])
                elif p[i] < 0 and not np.isinf(lo[i]):
                    tmax = min(tmax, (lo[i] - x[i]) / p[i])
            return max(0.0, float(tmax))

        tmax = tmax_with_bounds(x, p, bounds)
        t = tmax if tmax > 0 else 1.0

        f0 = f
        deriv0 = g @ p
        if deriv0 > 0:
            p = -g
            tmax = tmax_with_bounds(x, p, bounds)
            t = tmax if tmax > 0 else 1.0
            deriv0 = g @ p

        accepted = False
        alpha_used = 0.0
        while t > 1e-16:
            x_new = x + t * p
            if Aeq is not None and Aeq.size:
                x_new = _project_eq_linear(Aeq, beq, x_new)
            x_new = _clip_bounds(x_new, bounds)
            f_new = fun(x_new)
            if f_new <= f0 + c1 * t * deriv0:
                accepted = True
                alpha_used = float(t)
                break
            t *= ls_beta

        if not accepted:
            return x, {'status': 1, 'nit': it, 'fun': f, 'grad': g}

        s = x_new - x
        x = x_new
        step_len = float(np.linalg.norm(s))
        norm_p   = float(np.linalg.norm(p))
        f = fun(x)
        g_next = _num_grad(fun, x, eps=eps_grad)
        y = g_next - g
        g = g_next

        ys = y @ s
        if ys > 1e-12:
            Hy = H @ y
            denom = (y @ Hy) + 1e-12
            H = H + np.outer(y, y) / ys - np.outer(Hy, Hy) / denom

        feas = _feas_inf_norm(Aeq, beq, x)
        kkt = _kkt_first_order_opt_inf(g, x, Aeq, bounds)

        if callback is not None:
            callback(x, {'f': f, 'g': g, 'feas': feas, 'step': step_len, 'kkt': kkt,
                         'alpha': alpha_used, 'normp': norm_p,
                         'nfev': (get_nfev() if get_nfev else None)})

        if kkt < tol and feas < 1e-10:
            break

    return x, {'status': 0, 'nit': it, 'fun': f, 'grad': g}


# ==============================
# 학습 파라미터
# ==============================
@dataclass
class TrainParams:
    allowscale: bool = True
    bias: bool = False
    loss: str = 'ciede00'                 # 'mse' | 'ciede00' | 'ciede94' | 'ciedelab' | 'cmcde'
    metric: List[str] = None              # None -> default {'ciede00','ciedelab'}
    model: str = 'linear3x3'
    observer: str = '1931'
    omitlightness: bool = False
    preservewhite: bool = False
    refilluminant: str = 'D65'
    targetcolorspace: str = 'XYZ'         # 'sRGB'(linear) | 'XYZ'
    weights: Optional[np.ndarray] = None
    whitepoint_vec: Optional[np.ndarray] = None
    # SQP 옵션
    coeff_bound: float = 1e3              # 계수 경계 [-B,B]
    maxiter: int = 400
    ftol: float = 1e-10
    eps: float = 1e-6
    # 로그/조기 종료
    target_fval: Optional[float] = None
    fval_tol: float = 1e-3
    rel_improve_tol: float = 1e-4
    plateau_patience: int = 8
    feas_tol: float = 1e-10
    header_repeat_every: int = 20
    # 내부 QP 반복 횟수
    max_qp_iter: int = 50


# ==============================
# 내부 유틸
# ==============================
def _normalize_weights(N: int, w: Optional[np.ndarray]) -> np.ndarray:
    if w is None:
        return np.ones((N,), dtype=np.float64)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    assert w.size == N, "weights length must match number of samples"
    return (N * w) / np.sum(w)

def _term_num_from_model(model: str, bias: bool) -> int:
    import re
    m = re.search(r'(\d{1,2})x', model)
    if not m:
        raise ValueError(f"Invalid model name: {model}")
    n = int(m.group(1))
    return n + (1 if bias else 0)

def _expand_features(cam: np.ndarray, model: str, bias: bool) -> np.ndarray:
    if model not in FEATURES:
        raise ValueError(f"Unsupported model '{model}'. Available: {list(FEATURES.keys())}")
    A = FEATURES[model](cam)  # NxF
    if bias:
        A = np.concatenate([A, np.ones((A.shape[0], 1), dtype=A.dtype)], axis=1)
    return A

def _mse_per_sample(P: np.ndarray, T: np.ndarray) -> np.ndarray:
    return np.mean((P - T) ** 2, axis=1)


# ==============================
# 메인 학습 함수
# ==============================
def ccmtrain(camera_responses: np.ndarray,
             target_responses: np.ndarray,
             **kwargs) -> Tuple[np.ndarray, float, np.ndarray, Dict[str, np.ndarray]]:

    p = TrainParams(**kwargs)
    cam = np.asarray(camera_responses, dtype=np.float64)
    tgt = np.asarray(target_responses, dtype=np.float64)
    assert cam.shape == tgt.shape and cam.shape[1] == 3, "inputs must be Nx3 and shapes match"
    assert np.all((cam >= 0) & (cam <= 1)), "camera_responses must be in [0,1]. Normalize beforehand."

    N = cam.shape[0]
    w = _normalize_weights(N, p.weights)
    term_num = _term_num_from_model(p.model, p.bias)
    if N <= term_num:
        raise ValueError(f"Sample size must be greater than {term_num} for model '{p.model}' (bias={p.bias}).")

    # 타깃 L*a*b*
    obs = p.observer
    if p.targetcolorspace.lower() == 'srgb':
        tgt_lab = xyz_to_lab(linsrgb_to_xyz(tgt), p.refilluminant, obs)
    elif p.targetcolorspace.lower() == 'xyz':
        tgt_lab = xyz_to_lab(tgt, p.refilluminant, obs)
    else:
        raise ValueError("targetcolorspace must be 'sRGB' or 'XYZ'")

    for i in tgt_lab:
        print(i)

    # allowscale: G↔Y 스케일
    if p.allowscale:
        camG = cam[:, 1]
        tgtGy = tgt[:, 1]  # sRGB-linear: G, XYZ: Y (둘 다 열 1)
        num = np.sum(w * camG * tgtGy)
        den = np.sum(w * camG * camG)
        x_opt = 0.0 if den <= 0 else num / den
        x_opt = np.clip(x_opt, 0.0, 1e3)
        x_cap = 1.0 / max(np.max(cam), 1e-12)
        scale = min(x_opt, x_cap)
        cam = np.clip(scale * cam, 0.0, 1.0)
        omitlightness = False
    else:
        scale = 1.0
        omitlightness = p.omitlightness

    # 특성 확장
    A = _expand_features(cam, p.model, p.bias)  # (N,F)
    F = A.shape[1]

    # preserve white: Aeq, beq 구성
    if p.preservewhite:
        if (p.model.lower() not in {'linear3x3', 'root6x3', 'root13x3'}) or (p.loss.lower() == 'mse') or p.bias:
            preservewhite = False
            wp_vec = None
        else:
            preservewhite = True
            wp_vec = np.array(p.whitepoint_vec if p.whitepoint_vec is not None
                              else whitepoint(p.refilluminant, obs), dtype=np.float64).reshape(3,)
    else:
        preservewhite = False
        wp_vec = None

    if preservewhite:
        ewp = _expand_features(np.array([[1.0, 1.0, 1.0]], dtype=float), p.model, p.bias).reshape(-1)
        Aeq_rows = []
        beq_list = []
        for k in range(3):
            row = np.zeros(3 * F, dtype=float)
            row[k::3] = ewp
            Aeq_rows.append(row)
            beq_list.append(wp_vec[k])
        Aeq = np.vstack(Aeq_rows)  # (3, 3F)
        beq = np.array(beq_list, dtype=float)
    else:
        Aeq = None
        beq = None

    # 초기해: WLS
    Aw = A * np.sqrt(w[:, None])
    Tw = tgt * np.sqrt(w[:, None])
    M0, _, _, _ = np.linalg.lstsq(Aw, Tw, rcond=None)  # (F,3)

    loss_name = p.loss.lower()
    def M_from_x(x): return x.reshape(F, 3)

    def pred_lab_from_x(x):
        M = M_from_x(x)
        pred = A @ M
        if p.targetcolorspace.lower() == 'srgb':
            pred_xyz = linsrgb_to_xyz(pred)
            return xyz_to_lab(pred_xyz, p.refilluminant, obs)
        else:
            return xyz_to_lab(pred, p.refilluminant, obs)

    lossfun = _get_loss_fun(loss_name)
    def cost(x):
        pred_lab = pred_lab_from_x(x)
        e = lossfun(pred_lab, tgt_lab, omitlightness)
        return float(np.mean(w * e))

    # ========= MATLAB 형 로그 =========
    def print_matlab_header():
        print(" Iter  Func-count            Fval   Feasibility   Step Length       Norm of   First-order  ")
        print("                                                                       step    optimality")

    # 함수 평가 카운터 래핑
    fun_calls = {'n': 0}
    def cost_counted(x):
        fun_calls['n'] += 1
        return cost(x)
    def get_nfev():
        return fun_calls['n']

    print_matlab_header()
    trace_rows = []
    prev_x = None
    best_fval = np.inf
    best_x = None
    no_improve_count = 0
    itercnt = 0

    bounds = [(-p.coeff_bound, p.coeff_bound)] * (3 * F)

    if loss_name == 'mse':
        M = M0
        x0 = M0.reshape(-1)
        f0 = cost_counted(x0)
        feas0 = _feas_inf_norm(Aeq, beq, x0)
        kkt0 = _kkt_first_order_opt_inf(_num_grad(cost, x0, eps=p.eps), x0, Aeq, bounds)
        print(f"{0:5d}{get_nfev():12d}{f0:16.6e}{feas0:14.3e}{0.0:14.3e}{0.0:14.3e}{kkt0:14.3e}")
    else:
        x0 = M0.reshape(-1)
        f_init = cost_counted(x0)
        feas_init = _feas_inf_norm(Aeq, beq, x0)
        kkt_init = _kkt_first_order_opt_inf(_num_grad(cost, x0, eps=p.eps), x0, Aeq, bounds)
        print(f"{0:5d}{get_nfev():12d}{f_init:16.6e}{feas_init:14.3e}{0.0:14.3e}{0.0:14.3e}{kkt_init:14.3e}")
        trace_rows.append({'iter': 0, 'fval': f_init, 'feas': feas_init, 'step_len': 0.0, 'kkt': kkt_init})

        def callback_log(xk: np.ndarray, info: Dict[str, float]):
            nonlocal itercnt, best_fval, best_x, no_improve_count, prev_x
            fval = info['f']
            feas = info['feas']
            alpha = info.get('alpha', 0.0)             # Step Length
            step_len = info.get('step', 0.0)           # Norm of step
            kkt = info['kkt']
            nfev = info.get('nfev', 0)

            if (itercnt % p.header_repeat_every) == 0 and itercnt != 0:
                print_matlab_header()

            print(f"{(itercnt+1):5d}{nfev:12d}{fval:16.6e}{feas:14.3e}{alpha:14.3e}{step_len:14.3e}{kkt:14.3e}")
            trace_rows.append({'iter': itercnt+1, 'fval': fval, 'feas': feas, 'step_len': step_len, 'kkt': kkt})
            prev_x = xk.copy()

            # 목표 fval 근접 + 제약 만족 → 종료
            if p.target_fval is not None and abs(fval - p.target_fval) <= p.fval_tol and feas <= p.feas_tol:
                raise StopIteration

            # 개선 정체 감지(상대 개선률)
            if fval + 1e-12 < best_fval:
                rel_improve = (best_fval - fval) / max(abs(best_fval), 1e-12)
                best_fval = fval
                best_x = xk.copy()
                if rel_improve < p.rel_improve_tol:
                    no_improve_count += 1
                else:
                    no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= p.plateau_patience and feas <= p.feas_tol:
                raise StopIteration

            itercnt += 1

        try:
            x_opt, info = sqp_minimize(
                fun=cost_counted,
                x0=x0,
                Aeq=Aeq, beq=beq,
                bounds=bounds,
                maxiter=p.maxiter,
                tol=p.ftol,
                eps_grad=p.eps,
                callback=callback_log,
                max_qp_iter=p.max_qp_iter,
                get_nfev=get_nfev
            )
            M = x_opt.reshape(F, 3)
        except StopIteration:
            M = (best_x if best_x is not None else prev_x).reshape(F, 3)

    # 예측 및 평가
    predicted = A @ M
    if p.targetcolorspace.lower() == 'srgb':
        pred_lab = xyz_to_lab(linsrgb_to_xyz(predicted), p.refilluminant, obs)
    else:
        pred_lab = xyz_to_lab(predicted, p.refilluminant, obs)

    if p.metric is None:
        metrics = ['ciede00', 'ciedelab']
    else:
        metrics = p.metric if isinstance(p.metric, (list, tuple)) else [p.metric]

    errs: Dict[str, np.ndarray] = {}
    for mname in metrics:
        if mname.lower() == 'mse':
            errs[mname] = _mse_per_sample(predicted, tgt)
        else:
            mfun = _get_loss_fun(mname)
            errs[mname] = mfun(pred_lab, tgt_lab, omitlightness)

    return M, float(scale), predicted, errs


# ==============================
# 모델 저장
# ==============================
def save_ccm_model(model: dict, save_path: str):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    pack = model.copy()
    pack['M'] = np.asarray(pack['M']).tolist()
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(pack, f, ensure_ascii=False, indent=2)
