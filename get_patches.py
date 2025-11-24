# roi_rect_picker.py - ColorChecker 24 rectangle ROIs (BGR input, crop & scale & CSV upsert)
# Usage examples:
#   python roi_rect_picker.py --base_dir "DATA\\250313_Input_Cropped"
#   python roi_rect_picker.py --base_dir "DATA\\250313_Input_Cropped" --scale 0.8
#   python roi_rect_picker.py --base_dir "DATA\\250313_Input_Cropped" --crop 200 150 2200 1600 --scale 1.2

import cv2, natsort, argparse, os, csv, tempfile, shutil

# -------------------- Globals --------------------
ref_pt=[]; drawing=False
rect_x=rect_y=rect_w=rect_h=0
drag_done=False

rects=[]                # list[(x,y,w,h)] length=24  (ALWAYS in cropped-image coords)
selected_rect_idx=-1
mode=None               # None | 'move' | 'resize'
resize_corner=None      # 'tl'|'tr'|'br'|'bl'
drag_offset=(0,0)       # for move (in image coords)
HANDLE_R=8              # corner-handle radius on DISPLAY (scaled); hit-test uses image coords
MIN_W=6; MIN_H=6
ROWS=4; COLS=6

# -------------------- IO helpers --------------------
def rects_csv_path(folder): 
    return os.path.join(folder,"colorchecker_rects.csv")

def centers_csv_path(folder): 
    return os.path.join(folder,"colorchecker_centers.csv")

def _norm_name(name: str) -> str:
    # 파일명만, 대소문자 무시하여 비교 (경로·대소문자 차이로 인한 중복 방지)
    return os.path.basename(name).strip().lower()

def _atomic_write_csv(csv_path: str, fieldnames, rows: list):
    # 안전하게 임시파일에 쓴 후 교체
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="tmp_", suffix=".csv", dir=os.path.dirname(csv_path))
    os.close(fd)
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        shutil.move(tmp, csv_path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)

def save_rects_for_image(csv_path, image_name, rect_list):
    """
    기존 CSV에서 같은 이미지(대소문자/경로 무시)의 모든 행을 제거하고
    새 rect_list로 교체. 다른 이미지의 행은 그대로 유지.
    """
    fn = ["image", "idx", "x", "y", "w", "h"]
    rows_keep = []
    key = _norm_name(image_name)

    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if _norm_name(row.get("image","")) != key:
                    rows_keep.append(row)

    # 새 값 추가
    for i, (x, y, w, h) in enumerate(rect_list):
        rows_keep.append({
            "image": os.path.basename(image_name),  # 파일명만 저장
            "idx": str(i),
            "x": str(int(x)), "y": str(int(y)),
            "w": str(int(w)), "h": str(int(h)),
        })

    _atomic_write_csv(csv_path, fn, rows_keep)
    print(f"[SAVE] rects → {csv_path} ({image_name})  (upsert)")

def load_rects_for_image(csv_path, image_name):
    if not os.path.exists(csv_path):
        return None
    key = _norm_name(image_name)
    picked = []
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            if _norm_name(row.get("image","")) == key:
                picked.append(row)
    if len(picked) != 24:
        return None
    picked.sort(key=lambda d: int(d["idx"]))
    out = []
    for d in picked:
        x = int(float(d["x"])); y = int(float(d["y"]))
        w = int(float(d["w"])); h = int(float(d["h"]))
        out.append((x, y, w, h))
    return out

def save_centers_for_image(csv_path, image_name, rect_list):
    """
    rects와 동일한 upsert 정책으로 센터도 갱신.
    """
    fn = ["image", "idx", "x", "y"]
    rows_keep = []
    key = _norm_name(image_name)

    if os.path.exists(csv_path):
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                if _norm_name(row.get("image","")) != key:
                    rows_keep.append(row)

    for i, (x, y, w, h) in enumerate(rect_list):
        cx = x + w // 2
        cy = y + h // 2
        rows_keep.append({
            "image": os.path.basename(image_name),
            "idx": str(i),
            "x": str(cx), "y": str(cy),
        })

    _atomic_write_csv(csv_path, fn, rows_keep)
    print(f"[SAVE] centers → {csv_path} ({image_name})  (upsert)")

# -------------------- Geometry helpers (IMAGE COORDS) --------------------
def clamp_rect(x,y,w,h,W,H):
    x=max(0,min(x,W-1)); y=max(0,min(y,H-1))
    w=max(MIN_W,min(w,W-x)); h=max(MIN_H,min(h,H-y))
    return x,y,w,h

def point_in_rect(px,py,r):
    x,y,w,h=r; return (px>=x) and (px<=x+w) and (py>=y) and (py<=y+h)

def near_img(p1,p2,tol):
    return abs(p1[0]-p2[0])<=tol and abs(p1[1]-p2[1])<=tol

def hit_test_corner_img(px,py,r,tol):
    x,y,w,h=r; tl=(x,y); tr=(x+w,y); br=(x+w,y+h); bl=(x,y+h)
    if near_img((px,py),tl,tol): return 'tl'
    if near_img((px,py),tr,tol): return 'tr'
    if near_img((px,py),br,tol): return 'br'
    if near_img((px,py),bl,tol): return 'bl'
    return None

def rect_from_rects(rect_list,pad=6):
    xs0=[x for (x,_,_,_) in rect_list]; ys0=[y for (_,y,_,_) in rect_list]
    xs1=[x+w for (x,y,w,h) in rect_list]; ys1=[y+h for (x,y,w,h) in rect_list]
    x0=max(min(xs0)-pad,0); y0=max(min(ys0)-pad,0)
    x1=max(xs1)+pad; y1=max(ys1)+pad
    return x0,y0,x1-x0,y1-y0

# -------------------- Initialization (IMAGE COORDS) --------------------
def initialize_rects_from_bigROI(x,y,w,h,rows=ROWS,cols=COLS,inset_ratio=0.3):
    """
    큰 ROI를 rows x cols 격자로 나누고 각 칸을 inset_ratio만큼 안쪽으로 줄여 사각형 생성
    inset_ratio를 바꾸면 내부 사각형 크기/여백이 조절됩니다. (예: 0.05 ~ 0.25)
    """
    global rects; rects=[]
    sx=w/cols; sy=h/rows; dx=sx*inset_ratio; dy=sy*inset_ratio
    for r in range(rows):
        for c in range(cols):
            rx=int(x+c*sx+dx); ry=int(y+r*sy+dy)
            rw=int(max(MIN_W,sx-2*dx)); rh=int(max(MIN_H,sy-2*dy))
            rects.append((rx,ry,rw,rh))

# -------------------- Image load / crop / scale --------------------
def crop_image(img, x, y, w, h):
    H, W = img.shape[:2]
    x0=max(0,min(x,W-1)); y0=max(0,min(y,H-1))
    x1=max(x0+1,min(x0+w,W)); y1=max(y0+1,min(y0+h,H))
    if (y1-y0) < 16 or (x1-x0) < 16:
        print(f"[WARN] crop ignored: too small or out of bounds ({x},{y},{w},{h})")
        return img
    return img[y0:y1, x0:x1]

def load_prepare_image(img_path, crop_rect=None):
    """
    - BGR/BGRA/GRAY 입력 지원 (디모자이킹 없음)
    - crop_rect=(x,y,w,h) 있으면 크롭 적용
    - 반환: img_cropped
    """
    img=cv2.imread(img_path,cv2.IMREAD_UNCHANGED)
    if img is None: return None
    if img.ndim==2: img=cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)
    elif img.shape[2]==4: img=cv2.cvtColor(img,cv2.COLOR_BGRA2BGR)
    if crop_rect is not None:
        x,y,w,h = crop_rect
        img = crop_image(img, x, y, w, h)
    return img

def make_display(img, scale):
    if scale == 1.0: return img
    H, W = img.shape[:2]
    Wd = max(1, int(round(W * scale)))
    Hd = max(1, int(round(H * scale)))
    return cv2.resize(img, (Wd, Hd), interpolation=cv2.INTER_AREA)

# -------------------- Drawing on DISPLAY (scaled) --------------------
def draw_colorchecker_rects_display(img_disp, scale, rows=ROWS, cols=COLS):
    global rect_x,rect_y,rect_w,rect_h
    disp = img_disp.copy()
    if len(rects)==24:
        rect_x,rect_y,rect_w,rect_h=rect_from_rects(rects)
    if rect_w>0 and rect_h>0:
        x0=int(round(rect_x*scale)); y0=int(round(rect_y*scale))
        x1=int(round((rect_x+rect_w)*scale)); y1=int(round((rect_y+rect_h)*scale))
        cv2.rectangle(disp,(x0,y0),(x1,y1),(0,180,0),2)
        sx=(x1-x0)/cols; sy=(y1-y0)/rows
        for r in range(rows+1):
            y=int(round(y0+r*sy)); cv2.line(disp,(x0,y),(x1,y),(0,120,0),1)
        for c in range(cols+1):
            x=int(round(x0+c*sx)); cv2.line(disp,(x,y0),(x,y1),(0,120,0),1)

    for i,(x,y,w,h) in enumerate(rects):
        X=int(round(x*scale)); Y=int(round(y*scale))
        Wd=int(round(w*scale)); Hd=int(round(h*scale))
        cv2.rectangle(disp,(X,Y),(X+Wd,Y+Hd),(0,255,255),2)
        cx=X+Wd//2; cy=Y+Hd//2
        cv2.circle(disp,(cx,cy),3,(0,255,255),-1)
        cv2.putText(disp,str(i),(X+4,Y-4),cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,255,255),1)
        for (hx,hy) in [(X,Y),(X+Wd,Y),(X+Wd,Y+Hd),(X,Y+Hd)]:
            cv2.circle(disp,(hx,hy),HANDLE_R,(255,0,0),2)
    return disp

# -------------------- Mouse callback (DISPLAY→IMAGE coord) --------------------
def mouse_callback(event,x,y,flags,param):
    global ref_pt,drawing,drag_done,rect_x,rect_y,rect_w,rect_h
    global rects,selected_rect_idx,mode,resize_corner,drag_offset
    H,W,scale = param  # H/W are of CROPPED image

    # convert display→image coords
    ix = int(round(x / scale))
    iy = int(round(y / scale))
    corner_tol_img = max(3, int(round(HANDLE_R / scale)))  # keep similar hit area

    if event==cv2.EVENT_LBUTTONDOWN:
        if not drag_done:
            ref_pt=[(ix,iy)]; drawing=True
        else:
            hit_idx=-1; corner=None
            for i in range(len(rects)):
                c=hit_test_corner_img(ix,iy,rects[i],corner_tol_img)
                if c is not None: hit_idx=i; corner=c; break
            if hit_idx>=0:
                selected_rect_idx=hit_idx; mode='resize'; resize_corner=corner
            else:
                for i in range(len(rects)):
                    if point_in_rect(ix,iy,rects[i]):
                        selected_rect_idx=i; mode='move'
                        rx,ry,rw,rh=rects[i]; drag_offset=(ix-rx,iy-ry); break

    elif event==cv2.EVENT_MOUSEMOVE:
        if drawing and not drag_done:
            pass
        elif selected_rect_idx!=-1 and mode=='move':
            rx,ry,rw,rh=rects[selected_rect_idx]
            offx,offy=drag_offset; nx=ix-offx; ny=iy-offy
            nx,ny,rw,rh=clamp_rect(nx,ny,rw,rh,W,H)
            rects[selected_rect_idx]=(nx,ny,rw,rh)
        elif selected_rect_idx!=-1 and mode=='resize':
            rx,ry,rw,rh=rects[selected_rect_idx]; x2=rx+rw; y2=ry+rh
            if resize_corner=='tl':
                nx=min(ix,x2-MIN_W); ny=min(iy,y2-MIN_H)
                rects[selected_rect_idx]=clamp_rect(nx,ny,x2-nx,y2-ny,W,H)
            elif resize_corner=='tr':
                nx2=max(ix,rx+MIN_W); ny=min(iy,y2-MIN_H)
                rects[selected_rect_idx]=clamp_rect(rx,ny,nx2-rx,y2-ny,W,H)
            elif resize_corner=='br':
                nx2=max(ix,rx+MIN_W); ny2=max(iy,ry+MIN_H)
                rects[selected_rect_idx]=clamp_rect(rx,ry,nx2-rx,ny2-ry,W,H)
            elif resize_corner=='bl':
                nx=min(ix,x2-MIN_W); ny2=max(iy,ry+MIN_H)
                rects[selected_rect_idx]=clamp_rect(nx,ry,x2-nx,ny2-ry,W,H)

    elif event==cv2.EVENT_LBUTTONUP:
        if drawing and not drag_done:
            ref_pt.append((ix,iy)); drawing=False
            x0,y0=ref_pt[0]; x1,y1=ref_pt[1]
            rect_x,rect_y=min(x0,x1),min(y0,y1)
            rect_w,rect_h=abs(x1-x0),abs(y1-y0)
            drag_done=True
            initialize_rects_from_bigROI(rect_x,rect_y,rect_w,rect_h,ROWS,COLS)
            print(f"[ROI] x={rect_x} y={rect_y} w={rect_w} h={rect_h}")
        elif selected_rect_idx!=-1:
            selected_rect_idx=-1; mode=None; resize_corner=None

# -------------------- Main UI loop --------------------
def roi_mode(base_dir, crop_rect=None, scale=1.0):
    input_dir=os.path.join(base_dir,"Input")
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"이미지 폴더를 찾을 수 없습니다: {input_dir}")

    csv_rects=rects_csv_path(input_dir)
    csv_centers=centers_csv_path(input_dir)

    print(f"[INFO] images: {os.path.abspath(input_dir)}")
    print(f"[INFO] save  : {os.path.abspath(input_dir)}")
    if crop_rect:
        print(f"[INFO] crop  : x={crop_rect[0]} y={crop_rect[1]} w={crop_rect[2]} h={crop_rect[3]}")
    print(f"[INFO] scale : {scale}")

    files=[f for f in os.listdir(input_dir) if f.lower().endswith((".png",".jpg",".jpeg",".tif",".tiff",".bmp"))]
    files=natsort.natsorted(files)

    for img_name in files:
        img_path=os.path.join(input_dir,img_name)
        img=load_prepare_image(img_path, crop_rect=crop_rect)
        if img is None:
            print(f"[SKIP] Cannot load: {img_path}")
            continue

        H,W=img.shape[:2]
        disp = make_display(img, scale)

        win="Rect ROI Picker"
        cv2.namedWindow(win,cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(win,mouse_callback,param=(H,W,scale))

        global rect_x,rect_y,rect_w,rect_h,drag_done,rects
        loaded=load_rects_for_image(csv_rects,img_name)
        if loaded and len(loaded)==24:
            rects=loaded
            rect_x,rect_y,rect_w,rect_h=rect_from_rects(rects)
            drag_done=True
            print(f"[AUTO-LOAD] {img_name} rects loaded")

        print("Drag big ROI → (필요시) 각 사각형 이동/리사이즈, 'c':저장, 'r':리셋, 'q':다음")
        while True:
            disp_frame = draw_colorchecker_rects_display(disp, scale, ROWS, COLS)
            cv2.imshow(win, disp_frame)
            k=cv2.waitKey(20)&0xFF
            if k==ord('q'):
                break
            elif k==ord('r'):
                rect_x=rect_y=rect_w=rect_h=0; drag_done=False; rects.clear()
                print("[RESET]")
            elif k==ord('c'):
                if drag_done and len(rects)==24:
                    save_rects_for_image(csv_rects,img_name,rects)
                    save_centers_for_image(csv_centers,img_name,rects)

        cv2.destroyWindow(win)
        rect_x=rect_y=rect_w=rect_h=0; drag_done=False; rects.clear()


# -------------------- Entry --------------------
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--base_dir",type=str,default=r"DATA/251114_colorchecker",
                    help=r'예: DATA/250313_Input_Cropped  (이 안에 "Input" 폴더가 있어야 함)')
    ap.add_argument("--crop",type=int,nargs=4,metavar=("x","y","w","h"),
                    help="크롭 사각형 (미지정 시 원본 전체)")
    ap.add_argument("--scale",type=float,default=0.5,
                    help="표시 배율(0.2~3.0 권장). 저장 좌표에는 영향 없음")
    args=ap.parse_args()

    base_dir = os.path.normpath(args.base_dir)
    # scale sanity
    s = max(0.2, min(args.scale, 3.0))

    # 폴더 체크
    input_dir = os.path.join(base_dir, "Input")
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(
            f'이미지 폴더를 찾을 수 없습니다.\n'
            f'  기대 경로: {os.path.abspath(input_dir)}'
        )

    roi_mode(base_dir, crop_rect=tuple(args.crop) if args.crop else None, scale=s)
