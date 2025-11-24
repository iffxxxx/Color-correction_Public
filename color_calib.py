# color_calib.py — ColorCorrectionGUI 파이프라인 (ROI → Extract(+WB) → Train → Validate → Apply)
import os, sys, json, csv, argparse, glob
import numpy as np
import cv2

from utils.response_expand import FEATURES
from utils import colorspace
from utils.spectra2colors import spectra2colors, SPECTRAL_REFLECTANCE_DATA

from get_patches import roi_mode, centers_csv_path as _centers_csv_path, rects_csv_path as _rects_csv_path
from ccm_train import ccmtrain
from ccm_validate import ccmvalidate
from ccm_apply import ccmapply_image

# ---------------- paths ----------------
def input_dir(base): return os.path.join(base, "Input")
def out_dir(base):   return os.path.join(base, "Output")
def calib_dir(base): return os.path.join(base, "Calib")
def ensure_dirs(*ds): [os.makedirs(d, exist_ok=True) for d in ds]
def centers_csv(base): return _centers_csv_path(input_dir(base))
def rects_csv(base):   return _rects_csv_path(input_dir(base))

# ---------------- io helpers ----------------
def _load_image_bgr(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None: return None
    if img.ndim == 2:  img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4: img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def _bgr_to_linrgb01(img_bgr_uint8):
    rgb = cv2.cvtColor(img_bgr_uint8, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    return colorspace.srgb_to_linear(rgb)

def _linrgb01_to_srgb_uint8(lin):
    sr = colorspace.linear_to_srgb(np.clip(lin, 0.0, 1.0))
    out = (np.clip(sr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

# ---------------- rects & patch means ----------------
def _load_rects_for_image(csv_path, image_name):
    if not os.path.exists(csv_path): return None
    key = os.path.basename(image_name).lower()
    picked=[]
    with open(csv_path,"r",newline="",encoding="utf-8") as f:
        r=csv.DictReader(f)
        for row in r:
            if os.path.basename(row.get("image","")).lower()==key:
                picked.append(row)
    if len(picked)!=24: return None
    picked.sort(key=lambda d:int(d["idx"]))
    out=[]
    for d in picked:
        x=int(float(d["x"])); y=int(float(d["y"]))
        w=int(float(d["w"])); h=int(float(d["h"]))
        out.append((x,y,w,h))
    return out

def _extract_patch_means_encoded(img_bgr, rects, inset_ratio=0.20):
    # 선형화 없이 BGR→RGB만 하고 0~1 스케일로 평균
    H,W=img_bgr.shape[:2]
    rgb_enc = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64)/255.0
    means=[]
    for (x,y,w,h) in rects:
        dx=int(round(w*inset_ratio/2.0)); dy=int(round(h*inset_ratio/2.0))
        xs=max(0,x+dx); ys=max(0,y+dy)
        xe=min(W,x+w-dx); ye=min(H,y+h-dy)
        roi = rgb_enc[ys:ye, xs:xe, :] if (xe>xs and ye>ys) else rgb_enc[max(0,y):min(H,y+h), max(0,x):min(W,x+w), :]
        means.append(roi.reshape(-1,3).mean(axis=0))
    return np.asarray(means, dtype=np.float64)  # (24,3)

# ---------------- reference (spectral only; checker_refs 제거) ----------------
def _get_target_ref_24(color: str,
                       white_point: str,
                       source: str = "spectra",
                       checker_key: str = "XRite_Classic",
                       observer: str = "1931"):
    """
    target reference(24x3) 생성 — 스펙트럼 적분만 사용 (checker_refs.py 제거).
    color: 'xyz' | 'sRGB'  (sRGB는 'lin-sRGB' 의미, D65 고정)
    white_point: 'A','C','D50','D55','D65' 등 (XYZ에서만 의미)
    checker_key: 'XRite_Classic' | 'XRite_DC' | 'XRite_DSG'
    observer: '1931' | '1964'
    """
    out = "XYZ" if color.lower()=="xyz" else "sRGB"

    # 1) 스펙트럼 반사율 불러오기 (24, W)
    if checker_key not in SPECTRAL_REFLECTANCE_DATA:
        raise KeyError(f"[spectra] unknown checker key: {checker_key}")
    spectra = SPECTRAL_REFLECTANCE_DATA[checker_key]
    wavelengths = SPECTRAL_REFLECTANCE_DATA["wavelength"]

    # 2) 적분으로 XYZ or lin-sRGB 생성
    if out == "sRGB" and white_point.upper() != "D65":
        raise ValueError("sRGB 타깃은 D65에서만 일관됩니다. --color sRGB 사용 시 --white_point D65로 설정하세요.")

    tgt = spectra2colors(
        spectra=spectra,
        wavelengths=wavelengths,
        includeilluminant=False,          # SPDs는 내부에서 선택
        spd=(white_point.upper() if out=="XYZ" else "D65"),
        observer=observer,
        output=out
    )  # (24,3)
    # XYZ는 0~1 스케일을 기대 (spectra2colors가 0~100이면 여기서 /100. 조정 필요)
    if out == "XYZ" and tgt.max() > 2.0:
        tgt = tgt / 100.0
    return tgt

# ------------------ WB ------------------
def _default_neutral_indices(checker: str):
    ck = checker
    # neutral_patches = {[61:65]; [0 0 0 0 0]; [19:24]};
    if ck=="XRite_DSG":        return list(range(60,65))
    elif ck=="XRite_DC":       return list(range(18,24))   # (보수치; 필요 시 교정)
    else: # XRite_Classic
        return list(range(18,24))

def _compute_wb_gains_from_neutrals(my_RGB_24x3: np.ndarray, neutral_idx):
    M = np.asarray(my_RGB_24x3, dtype=np.float64)
    idx = np.asarray(neutral_idx, dtype=int)
    R,G,B = M[idx,0], M[idx,1], M[idx,2]
    eps=1e-12
    gR = float(np.dot(R,G)/max(np.dot(R,R),eps))
    gB = float(np.dot(B,G)/max(np.dot(B,B),eps))
    return np.array([gR,1.0,gB], dtype=np.float64)

def _apply_wb_arr(M: np.ndarray, gains: np.ndarray):
    return np.clip(M * gains.reshape(1,3), 0.0, 1.0)

# ------------------ Train --------------------
def _save_ccm_json(path, M, scale, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {
        "M": np.asarray(M, dtype=float).tolist(),
        "scale": float(scale),
        "meta": meta
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

# -----------------Apply -----------------------
def _load_per_image_ccm(calib_dir, img_name):
    """
    우선순위:
      1) CCM_Mats/<exact filename>.json  (정확히 같은 파일명)
      2) CCM_Mats/<camid>_*.json         (카메라 ID만 일치하면 매칭)
      3) Calib/CCM_per_image_*.json      (번들 JSON에서 키/카메라ID 매칭)

    반환: (M, scale, meta, path) 또는 (None, None, None, None)
    """
    # 0) 경로들
    mats_dir = os.path.join(calib_dir, "CCM_Mats")
    exact_path = os.path.join(mats_dir, f"{img_name}.json")
    cam_id = _norm_cam_id_from_name(img_name)

    # 1) exact filename match
    if os.path.isfile(exact_path):
        with open(exact_path, "r", encoding="utf-8") as f:
            j = json.load(f)
        M = np.asarray(j.get("M", j.get("matrix")), dtype=np.float64)
        sc = float(j.get("scale", 1.0))
        meta = j.get("meta", {})
        return M, sc, meta, exact_path

    # 2) camera-id prefix match inside CCM_Mats
    if cam_id is not None and os.path.isdir(mats_dir):
        # 최신 파일 우선하도록 정렬
        cand_files = sorted(
            [os.path.join(mats_dir, f) for f in os.listdir(mats_dir) if f.lower().endswith(".json")],
            key=os.path.getmtime
        )[::-1]  # 최신부터
        for p in cand_files:
            stem = os.path.splitext(os.path.basename(p))[0]
            tok = stem.split('_')[0]
            try:
                if str(int(tok)) == cam_id:
                    with open(p, "r", encoding="utf-8") as f:
                        j = json.load(f)
                    M = np.asarray(j.get("M", j.get("matrix")), dtype=np.float64)
                    sc = float(j.get("scale", 1.0))
                    meta = j.get("meta", {})
                    return M, sc, meta, p
            except Exception:
                continue

    # 3) bundle JSON 매칭 (Calib/CCM_per_image_*.json)
    #    키가 원본 파일명이어도, 카메라ID만 맞으면 해당 엔트리 사용
    bundle_cands = sorted(
        [os.path.join(calib_dir, f) for f in os.listdir(calib_dir)
         if f.startswith("CCM_per_image_") and f.endswith(".json")],
        key=os.path.getmtime
    )[::-1]
    for bp in bundle_cands:
        try:
            with open(bp, "r", encoding="utf-8") as f:
                bundle = json.load(f)  # {img_name: {M, scale, meta}}
        except Exception:
            continue
        # 3-1) exact key
        if img_name in bundle:
            j = bundle[img_name]
            M = np.asarray(j.get("M", j.get("matrix")), dtype=np.float64)
            sc = float(j.get("scale", 1.0))
            meta = j.get("meta", {})
            return M, sc, meta, f"{bp}::{img_name}"
        # 3-2) camera id key
        if cam_id is not None:
            # 최신 항목 우선
            for k in sorted(bundle.keys()):
                kid = _norm_cam_id_from_name(k)
                if kid is not None and kid == cam_id:
                    j = bundle[k]
                    M = np.asarray(j.get("M", j.get("matrix")), dtype=np.float64)
                    sc = float(j.get("scale", 1.0))
                    meta = j.get("meta", {})
                    return M, sc, meta, f"{bp}::{k}"

    # not found
    return None, None, None, None

# ---------------- Restore ---------------------
def _norm_cam_id_from_name(name: str):
    """
    파일명에서 맨 앞 토큰( '_' 이전 )을 카메라 ID로 간주하고
    정수화(leading zero 제거)하여 문자열로 반환. 실패 시 None.
    ex) '01_000000.jpg' -> '1', '1_282_...png.json' -> '1'
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    if not stem:
        return None
    tok = stem.split('_')[0]
    try:
        return str(int(tok))  # '01' -> 1 -> '1'
    except Exception:
        return None

def _lookup_wb_gain(wb_map: dict, img_name: str):
    """wb_map에서 img_name과 가장 그럴듯하게 매칭되는 WB 게인을 찾아 반환.
       우선순위: 완전일치 → stem(확장자 제거) 일치 → 카메라ID(equal) → 카메라ID 유사(앞토큰 제로패딩 무시) → 실패시 [1,1,1]
       반환: (np.array([r,g,b]), "match_source")
    """
    if not wb_map:
        return np.array([1.0, 1.0, 1.0], dtype=np.float64), "none"

    # 0) 완전 일치 (확장자 포함)
    if img_name in wb_map:
        return np.array(wb_map[img_name], dtype=np.float64), "exact"

    base = os.path.basename(img_name)
    stem = os.path.splitext(base)[0]            # 예: "01_000000"
    cam_id = _norm_cam_id_from_name(base)       # 예: "1" 또는 None
    stem_first_tok = stem.split('_', 1)[0]      # 예: "01"

    # 1) stem(확장자 제외) 완전 일치
    for k in wb_map.keys():
        if os.path.splitext(os.path.basename(k))[0] == stem:
            return np.array(wb_map[k], dtype=np.float64), f"stem:{k}"

    # 2) 카메라 ID 완전 일치 (정수 동일성 비교)
    if cam_id is not None:
        cand_keys = []
        for k in wb_map.keys():
            kid = _norm_cam_id_from_name(k)     # 예: "1" 또는 None
            if kid is not None and kid == cam_id:
                cand_keys.append(k)
        if cand_keys:
            cand_keys.sort()
            pick = cand_keys[-1]                # 정책: 사전순 마지막(안정 선택)
            return np.array(wb_map[pick], dtype=np.float64), f"camid:{pick}"

    # 3) 카메라 ID 유사 (앞토큰 제로패딩 무시한 문자열 비교)
    cand_keys = []
    for k in wb_map.keys():
        k_stem = os.path.splitext(os.path.basename(k))[0]
        k_first_tok = k_stem.split('_', 1)[0]
        if k_first_tok.lstrip('0') == stem_first_tok.lstrip('0'):
            cand_keys.append(k)
    if cand_keys:
        cand_keys.sort()
        pick = cand_keys[-1]
        return np.array(wb_map[pick], dtype=np.float64), f"camtok:{pick}"

    # 4) 실패 → 단위 게인
    return np.array([1.0, 1.0, 1.0], dtype=np.float64), "fallback"


# ---------------- EXTRACT(+WB) ----------------
def run_extract(args):
    base=args.base_dir
    ensure_dirs(calib_dir(base))
    rect_csv=rects_csv(base)
    if not os.path.exists(rect_csv):
        raise FileNotFoundError("ROI 사각형 CSV가 없습니다. 먼저 get_patches.py를 실행시켜 24개 패치를 지정하세요.")
    imgs=[f for f in sorted(os.listdir(input_dir(base))) if f.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff",".bmp"))]
    if not imgs: raise FileNotFoundError("Input 폴더에 이미지가 없습니다.")

    cam_all=[]; cam_all_wb=[]; rows=[]; wb_map={}
    neutral_idx = _default_neutral_indices(args.checker)

    for name in imgs:
        path=os.path.join(input_dir(base), name)
        img=_load_image_bgr(path)
        if img is None:
            print(f"[SKIP] load fail: {name}"); continue
        rects=_load_rects_for_image(rect_csv, name)
        if rects is None:
            print(f"[SKIP] rects not found(24x): {name}"); continue

        # 평균 패치값 (감마공간 평균; GUI 동작과 일치화)
        means = _extract_patch_means_encoded(img, rects, inset_ratio=args.inset_ratio)
        cam_all.append(means)

        # WB gains per image (R/G, B/G 최소제곱 정렬)
        if args.wb.lower()=="neutral":
            gains=_compute_wb_gains_from_neutrals(means, neutral_idx)
        else:
            gains=np.array([1.0,1.0,1.0],dtype=np.float64)
        wb_map[name]=gains.tolist()

        means_wb=_apply_wb_arr(means, gains)
        cam_all_wb.append(means_wb)

        for i in range(24):
            rows.append([name, i, means_wb[i,0], means_wb[i,1], means_wb[i,2]])  # 저장은 WB적용본으로

    cam_stack      = np.vstack(cam_all)       # 원본 패치 (기록/디버그용)
    cam_stack_wb   = np.vstack(cam_all_wb)    # WB적용 패치 (학습/검증에 사용)

    # ---- 타깃: 스펙트럼에서 적분해 생성 (checker/observer/white_point 반영) ----
    tgt24 = _get_target_ref_24(
        color=args.color,
        white_point=args.white_point,
        source="spectra",
        checker_key=args.checker,
        observer="1931",
    )
    reps           = len(cam_stack_wb)//24
    tgt_stack      = np.vstack([tgt24 for _ in range(reps)])

    # 저장
    calib = calib_dir(base)
    cam_csv_path      = os.path.join(calib, "camera_responses_raw.csv")
    cam_wb_csv_path   = os.path.join(calib, "camera_responses_wb.csv")
    tgt_csv_path      = os.path.join(calib, "target_responses.csv")
    perimg_csv        = os.path.join(calib, "patch_means_per_image_wb.csv")
    wb_json_path      = os.path.join(calib, "wb_gains.json")

    with open(cam_csv_path,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["R","G","B"]); w.writerows(cam_stack.tolist())
    with open(cam_wb_csv_path,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["R","G","B"]); w.writerows(cam_stack_wb.tolist())
    with open(tgt_csv_path,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);
        w.writerow(["X","Y","Z"] if args.color.lower()=="xyz" else ["R","G","B"])
        w.writerows(tgt_stack.tolist())
    with open(perimg_csv,"w",newline="",encoding="utf-8") as f:
        w=csv.writer(f); w.writerow(["image","idx","R","G","B"]); w.writerows(rows)
    with open(wb_json_path,"w",encoding="utf-8") as f:
        json.dump(wb_map,f,indent=2)

    print(f"[EXTRACT] camera_responses_raw : {cam_csv_path}")
    print(f"[EXTRACT] camera_responses_wb  : {cam_wb_csv_path}")
    print(f"[EXTRACT] target_responses     : {tgt_csv_path}")
    print(f"[EXTRACT] wb_gains per image   : {wb_json_path}")
    return cam_stack_wb, tgt_stack, wb_map  # 학습/검증에는 WB 적용본 사용

# ---------------- TRAIN ----------------
def run_train(args, cam_wb, tgt):
    """
    반환: (M_global, scale_global)
    - per_image=True  → Calib/CCM_Mats/<이미지>.json 들을 추가로 학습/저장
    - per_image=False → 기존 글로벌 CCM만 학습/저장
    """
    # ---------- 0) 공통 파라미터 ----------
    tp = dict(
        allowscale=True,
        bias=False,
        loss='ciede00',
        metric=['ciede00','ciedelab'],
        model=args.fitting,
        observer='1931',
        omitlightness=False,
        preservewhite=True,                # MATLAB preserve white point
        refilluminant=args.white_point,
        targetcolorspace=('XYZ' if args.color.lower()=='xyz' else 'sRGB'),
    )
    calib = calib_dir(args.base_dir)
    mats_dir = os.path.join(calib, "CCM_Mats")
    os.makedirs(mats_dir, exist_ok=True)

    # ---------- 1) 글로벌 CCM (항상 수행) ----------
    M_global, scale_global, pred, errs = ccmtrain(cam_wb, tgt, **tp)
    meta_global = {
        "model": args.fitting,
        "targetcolorspace": tp["targetcolorspace"],
        "refilluminant": args.white_point,
        "allowscale": True,
        "preservewhite": True,
        "metrics": {k: {
            "mean": float(np.mean(v)),
            "median": float(np.median(v)),
            "max": float(np.max(v))
        } for k, v in errs.items()}
    }
    out_json_global = os.path.join(
        calib, f"CCM_{args.fitting}_{tp['targetcolorspace']}_{args.white_point}.json"
    )
    with open(out_json_global, "w", encoding="utf-8") as f:
        json.dump({"M": M_global.tolist(),
                   "scale": float(scale_global),
                   "meta": meta_global}, f, indent=2)
    print(f"[TRAIN] saved GLOBAL CCM → {out_json_global}")

    # ---------- 2) 이미지별 CCM (per_image=True일 때만) ----------
    if not getattr(args, "per_image", True):
        print("[TRAIN][per-image] disabled by --per_image=False → skip per-image CCM training.")
        return M_global, scale_global

    # run_extract가 만든 per-image CSV를 사용해 이미지별 24패치만 따로 학습
    perimg_csv = os.path.join(calib, "patch_means_per_image_wb.csv")
    if not os.path.isfile(perimg_csv):
        print("[TRAIN][per-image] skip: Calib/patch_means_per_image_wb.csv not found")
        return M_global, scale_global

    # 타깃 24패치 (이미지별 동일)
    tgt24 = _get_target_ref_24(
        color=args.color,
        white_point=args.white_point,
        source="spectra",
        checker_key=args.checker,
        observer="1931",
    )

    # CSV 로드: image,idx,R,G,B
    per_map = {}  # {img_name: 24x3}
    with open(perimg_csv, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        tmp = {}
        for row in r:
            name = os.path.basename(row["image"])
            idx  = int(row["idx"])
            R = float(row["R"]); G = float(row["G"]); B = float(row["B"])
            tmp.setdefault(name, {})[idx] = (R, G, B)
        for name, d in tmp.items():
            if len(d) != 24:
                print(f"[TRAIN][per-image] skip {name}: patches={len(d)} (need 24)")
                continue
            cam24 = np.array([d[i] for i in range(24)], dtype=np.float64)
            per_map[name] = cam24

    if not per_map:
        print("[TRAIN][per-image] no valid 24-patch groups; skip.")
        return M_global, scale_global

    bundle = {}
    for name, cam24 in sorted(per_map.items()):
        try:
            M, scale, pred, errs = ccmtrain(cam24, tgt24, **tp)
            meta = {
                "model": args.fitting,
                "targetcolorspace": tp["targetcolorspace"],
                "refilluminant": args.white_point,
                "allowscale": True,
                "preservewhite": True,
                "metrics": {k: {
                    "mean": float(np.mean(v)),
                    "median": float(np.median(v)),
                    "max": float(np.max(v))
                } for k, v in errs.items()}
            }
            per_path = os.path.join(mats_dir, f"{name}.json")
            with open(per_path, "w", encoding="utf-8") as f:
                json.dump({"M": M.tolist(), "scale": float(scale), "meta": meta}, f, indent=2)
            print(f"[TRAIN][per-image] {name}: saved → {per_path}")
            bundle[name] = {"M": M.tolist(), "scale": float(scale), "meta": meta}
        except Exception as e:
            print(f"[TRAIN][per-image] {name}: FAILED ({e})")

    bundle_path = os.path.join(
        calib, f"CCM_per_image_{args.fitting}_{tp['targetcolorspace']}_{args.white_point}.json"
    )
    with open(bundle_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, indent=2, ensure_ascii=False)
    print(f"[TRAIN][per-image] wrote bundle → {bundle_path}")

    return M_global, scale_global



# ---------------- VALIDATE ----------------
def run_validate(args, cam_wb, tgt, M):
    vp=dict(
        model=args.fitting, bias=False,
        targetcolorspace=('XYZ' if args.color.lower()=='xyz' else 'sRGB'),
        refilluminant=args.white_point, observer='1931',
        omitlightness=False, metrics=['ciede00','ciedelab'],
    )
    out=ccmvalidate(cam_wb, tgt, M, **vp)
    summary=out["summary"]
    out_path=os.path.join(calib_dir(args.base_dir), f"validate_{args.fitting}_{vp['targetcolorspace']}_{args.white_point}.json")
    with open(out_path,"w",encoding="utf-8") as f:
        json.dump({"summary":summary},f,indent=2)
    print(f"[VALIDATE] ΔE summary → {out_path}")
    return summary

# ---------------- APPLY (이미지에도 동일 WB 게인 적용) ----------------
def run_apply(args, M, scale, wb_map):
    """
    per_image=True  → 각 이미지 처리 직전에 Calib/CCM_Mats/<이미지>.json을 찾아 그걸 우선 적용
    per_image=False → 항상 인자로 받은 글로벌 M/scale만 사용
    """
    base = args.base_dir
    ensure_dirs(out_dir(base))
    calibd = calib_dir(base)

    imgs = [f for f in sorted(os.listdir(input_dir(base)))
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))]

    tc = ('XYZ' if args.color.lower() == 'xyz' else 'sRGB')
    target_is_srgb = (tc == 'sRGB')
    per_image_on = getattr(args, "per_image", True)

    for name in imgs:
        path = os.path.join(input_dir(base), name)
        img_bgr = _load_image_bgr(path)
        if img_bgr is None:
            print(f"[SKIP] load fail: {name}")
            continue

        # --- 1) CCM 선택: per-image or global ---
        if per_image_on:
            Mi, si, meta, used_path = _load_per_image_ccm(calibd, name)
            if Mi is None:
                Mi, si = M, scale
                used_path = "(global)"
                used_kind = "global(fallback)"
            else:
                used_kind = "per-image"
        else:
            Mi, si = M, scale
            used_path = "(global-forced)"
            used_kind = "global(forced)"

        # --- 2) 인코딩 RGB [0,1] & per-image WB 적용 ---
        enc = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
        g_vec, wb_src = _lookup_wb_gain(wb_map, name)
        g = g_vec.reshape(1, 3)
        enc_wb = np.clip(enc * g, 0.0, 1.0)

        wb_flag = "yes" if wb_src != "fallback" and wb_src != "none" else "no"
        print(f"[APPLY] {name} | CCM={used_kind}:{os.path.basename(used_path) if used_path not in ('(global)','(global-forced)') else used_path} | scale={si:.6f} | WB={wb_flag} ({wb_src})")

        # --- 3) 적용 경로: sRGB vs XYZ (기존 로직 유지) ---
        if target_is_srgb:
            pred_enc = np.clip(ccmapply_image(enc_wb, args.fitting, Mi, scale=si), 0.0, 1.0)
            if args.adjust_gamma != 1.0:
                pred_enc = np.clip(pred_enc, 0, 1) ** (1.0 / float(args.adjust_gamma))
            out_rgb = (pred_enc * 255.0 + 0.5).astype(np.uint8)
        else:
            pred_xyz01 = np.clip(ccmapply_image(enc_wb, args.fitting, Mi, scale=si), 0.0, 1.0)
            pred_lin = colorspace.xyz_to_linsrgb(pred_xyz01)
            if args.adjust_gamma != 1.0:
                pred_lin = np.clip(pred_lin, 0, 1) ** (1.0 / float(args.adjust_gamma))
            out_rgb = (colorspace.linear_to_srgb(np.clip(pred_lin, 0, 1)) * 255.0 + 0.5).astype(np.uint8)

        # --- 4) 저장 ---
        out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        out_path = os.path.join(out_dir(base), f"cc_{os.path.splitext(name)[0]}.png")
        cv2.imwrite(out_path, out_bgr)
        print(f"[APPLY] {name} → {out_path}")


# ---------------- PIPELINE ----------------
def run_pipeline(args):
    ensure_dirs(input_dir(args.base_dir), calib_dir(args.base_dir), out_dir(args.base_dir))

    if args.run in ("roi","all"):
        print("[STEP] ROI mode — ColorChecker 24개 영역 지정")
        crop_rect=tuple(args.crop) if args.crop else None
        roi_mode(args.base_dir, crop_rect=crop_rect, scale=max(0.2, min(args.scale, 3.0)))

    cam_wb=tgt=wb_map=None
    if args.run in ("extract","train","validate","apply","all"):
        print("[STEP] Extract patches (+ WB gains per image)")
        cam_wb, tgt, wb_map = run_extract(args)

    if args.run in ("train","validate","apply","all"):
        print("[STEP] Train CCM (preserve white point)")
        M, scale = run_train(args, cam_wb, tgt)

    if args.run in ("validate","apply","all"):
        print("[STEP] Validate CCM")
        _ = run_validate(args, cam_wb, tgt, M)

    if args.run in ("apply","all"):
        print("[STEP] Apply CCM to images (with same WB gains)")
        if wb_map is None:
            wb_json_path=os.path.join(calib_dir(args.base_dir),"wb_gains.json")
            wb_map = json.load(open(wb_json_path,"r",encoding="utf-8")) if os.path.exists(wb_json_path) else {}
        run_apply(args, M, scale, wb_map)

    if args.run == "restore":
        print("[STEP] Load Calib file and apply")
        base = args.base_dir
        cdir = calib_dir(base)
    
        def _is_per_image_bundle(ccm_obj):
            if not isinstance(ccm_obj, dict): 
                return False
            if ("M" in ccm_obj) or ("matrix" in ccm_obj):
                return False
            for _, v in list(ccm_obj.items())[:3]:
                if isinstance(v, dict) and (("M" in v) or ("matrix" in v)):
                    return True
            return False
    
        exact = os.path.join(cdir, f"CCM_Mat_{args.fitting}_{args.color.upper()}_{getattr(args,'white_point','D65')}.json")
    
        def _is_global_ccm_name(fn: str) -> bool:
            name = os.path.basename(fn)
            return (name.startswith("CCM_")
                    and not name.startswith("CCM_per_image_")
                    and name.endswith(".json")
                    and ("_XYZ_" in name or "_sRGB_" in name))
    
        patt_files = [os.path.join(cdir,f) for f in os.listdir(cdir) if _is_global_ccm_name(f)]
        patt_files.sort(key=os.path.getmtime)
        plain = os.path.join(cdir, "CCM.json")
    
        ccm_path = exact if os.path.isfile(exact) else (patt_files[-1] if patt_files else (plain if os.path.isfile(plain) else None))
    
        M = None
        scale = 1.0
        if ccm_path and os.path.isfile(ccm_path):
            with open(ccm_path,"r",encoding="utf-8") as f:
                ccm = json.load(f)
            if _is_per_image_bundle(ccm):
                print(f"[RESTORE] Detected per-image bundle at {os.path.basename(ccm_path)} → global CCM skipped.")
            else:
                M = np.asarray(ccm.get("M", ccm.get("matrix")), dtype=np.float64)
                if M.ndim != 2 or M.shape[1] != 3:
                    raise ValueError(f"Invalid CCM shape in {os.path.basename(ccm_path)}: {M.shape} (expected F×3)")
                scale = float(ccm.get("scale", 1.0))
                print(f"[RESTORE] Use GLOBAL CCM: {os.path.basename(ccm_path)}  |  scale={scale}")
        else:
            print("[RESTORE] No global CCM found. Will rely on per-image CCMs only.")
    
        wb_map = None
        for wb_name in ("wb_gains.json", "WB.json"):
            wp = os.path.join(cdir, wb_name)
            if os.path.isfile(wp):
                wb_map = json.load(open(wp,"r",encoding="utf-8"))
                break
            
        run_apply(args, M, scale, wb_map)
        return


# ---------------- CLI ----------------
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--base_dir", type=str, default="./20250313_WB_sample")
    ap.add_argument("--white_point", type=str, default="D65",
                    choices=["A","C","D50","D55","D65"])
    ap.add_argument("--checker", type=str, default="XRite_Classic",
                    choices=["XRite_DSG","XRite_DC","XRite_Classic"])
    ap.add_argument("--fitting", type=str, required=True,
                    choices=["linear3x3","root6x3","root13x3","poly4x3","poly6x3","poly7x3","poly9x3"])
    ap.add_argument("--color", type=str, required=True, choices=["xyz","sRGB"])
    ap.add_argument("--adjust_gamma", type=float, default=1.0)

    # ROI/extract
    ap.add_argument("--scale", type=float, default=0.5, help="ROI 표시 배율(0.2~3.0)")
    ap.add_argument("--crop", type=int, nargs=4, metavar=("x","y","w","h"))
    ap.add_argument("--inset_ratio", type=float, default=0.20, help="패치 내부 평균 inset 비율")

    # WB
    ap.add_argument("--wb", type=str, default="neutral", choices=["off","neutral"],
                    help="WB 방식: off(무게인), neutral(뉴트럴 패치 R/B를 G에 최소제곱 정렬)")

    # color_calib.py (기존 main() 내부 인자 정의 하단 근처에 추가)
    ap.add_argument("--per_image", type=lambda s: str(s).lower() in ("1","true","yes","y"),
                default=True,
                help="이미지별 개별 CCM 학습/적용 (기본 true). false면 전체 묶음 1개 CCM.")

    # Run mode
    ap.add_argument("--run", type=str, default="all",
                    choices=["roi","extract","train","validate","apply","all","restore"])
    args=ap.parse_args()
    run_pipeline(args)

if __name__=="__main__":
    main()