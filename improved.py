import cv2
import numpy as np
import os, pickle, argparse, time, sys
from collections import defaultdict, Counter, deque
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings; warnings.filterwarnings('ignore')
import pandas as pd

# J (9) and Z (25) are moving signs, typically excluded in static Sign MNIST datasets
LABEL_MAP = {i: chr(i + 65) for i in range(26) if i not in [9, 25]}

def load_sign_mnist(max_per_class=None, img_size=48):
    train_path = "data/sign_mnist_train.csv"
    test_path  = "data/sign_mnist_test.csv"

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError("Dataset CSV files not found in /data folder")

    print("Loading dataset from CSV files...")

    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path)

    def process_df(df, max_pc=None):
        X, y = [], []
        counts = Counter()

        for _, row in df.iterrows():
            label = int(row['label'])

            if max_pc and counts[label] >= max_pc:
                continue

            counts[label] += 1

            pixels = row.values[1:].reshape(28, 28).astype(np.uint8)

            # Resize to match the pipeline's expected resolution
            if img_size != 28:
                pixels = cv2.resize(pixels, (img_size, img_size))

            X.append(pixels)
            y.append(label)

        return np.array(X), np.array(y)

    X_tr, y_tr = process_df(train_df, max_per_class)
    X_te, y_te = process_df(test_df, None)

    print(f"Train: {len(X_tr)} images | Test: {len(X_te)} images")

    return X_tr, y_tr, X_te, y_te, LABEL_MAP

# --- Configuration ---
IMG_SIZE       = 48
INDEX_PATH     = "models/m2_final_index.pkl"
RESULTS_DIR    = "results"
MAX_TRAIN      = 80
RATIO_TEST     = 0.72
TOP_K          = 7
MIN_SCORE_INIT = 6
ROI_X, ROI_Y   = 80, 80
ROI_W, ROI_H   = 320, 320
SCALES         = [0.8, 1.0, 1.25]

os.makedirs("models",    exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# --- FAST Corner Detector Implementation ---

# Bresenham circle of radius 3: 16 pixel offsets listed clockwise from top.
BRESENHAM_CIRCLE_16 = [
    (-3,  0), (-3,  1), (-2,  2), (-1,  3),   # pixels 1-4
    ( 0,  3), ( 1,  3), ( 2,  2), ( 3,  1),   # pixels 5-8
    ( 3,  0), ( 3, -1), ( 2, -2), ( 1, -3),   # pixels 9-12
    ( 0, -3), (-1, -3), (-2, -2), (-3, -1),   # pixels 13-16
]

# Indices of the 4 compass pixels (top, bottom, right, left) for quick rejection
COMPASS_IDX = [0, 8, 4, 12]

def _fast_corner_score(gray_i32, x, y, t):
    """Calculates corner score for Non-Maximum Suppression."""
    ip = gray_i32[y, x]
    ring = [gray_i32[y + dy, x + dx] for dy, dx in BRESENHAM_CIRCLE_16]
    bright_excess = sum(max(0, v - (ip + t)) for v in ring)
    dark_excess   = sum(max(0, (ip - t) - v) for v in ring)
    return max(bright_excess, dark_excess)

def fast_detect(gray, t=15, n=9, nms=True):
    """Custom FAST corner detector implementation."""
    H, W  = gray.shape
    margin = 4           
    g     = gray.astype(np.int32)   
    raw_corners = []

    for y in range(margin, H - margin):
        for x in range(margin, W - margin):
            ip = g[y, x]
            lo = ip - t             
            hi = ip + t             

            # 1. Accelerated 4-pixel rejection
            compass_vals = [
                g[y + BRESENHAM_CIRCLE_16[i][0],
                  x + BRESENHAM_CIRCLE_16[i][1]]
                for i in COMPASS_IDX
            ]
            n_bright = sum(v > hi for v in compass_vals)
            n_dark   = sum(v < lo for v in compass_vals)

            compass_thr = 2 if n <= 9 else 3
            if n_bright < compass_thr and n_dark < compass_thr:
                continue

            # 2. Full 16-pixel arc sweep
            ring = [g[y + dy, x + dx] for dy, dx in BRESENHAM_CIRCLE_16]
            status = []
            for v in ring:
                if   v > hi: status.append( 1)   
                elif v < lo: status.append(-1)   
                else:        status.append( 0)   

            status_doubled = status + status
            is_corner = False
            
            for polarity in (1, -1):             
                run_length = 0
                for s in status_doubled:
                    if s == polarity:
                        run_length += 1
                        if run_length >= n:
                            is_corner = True
                            break
                    else:
                        run_length = 0
                if is_corner:
                    break

            if not is_corner:
                continue

            # 3. Calculate corner score
            bright_excess = sum(max(0, v - hi) for v in ring)
            dark_excess   = sum(max(0, lo - v) for v in ring)
            score = max(bright_excess, dark_excess)

            raw_corners.append((x, y, score))

    # 4. Non-Maximum Suppression (NMS)
    if not nms or not raw_corners:
        return sorted(raw_corners, key=lambda c: -c[2])

    score_map = {(cx, cy): sc for cx, cy, sc in raw_corners}
    kept = []
    for cx, cy, sc in raw_corners:
        is_local_max = True
        # Check 5x5 neighbourhood
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                if (dx, dy) == (0, 0):
                    continue
                nb_score = score_map.get((cx + dx, cy + dy), -1)
                if nb_score > sc:
                    is_local_max = False
                    break
            if not is_local_max:
                break
        if is_local_max:
            kept.append((cx, cy, sc))

    return sorted(kept, key=lambda c: -c[2])

def fast_corners_to_keypoints(corners, size=7.0):
    return [cv2.KeyPoint(float(x), float(y), size, response=float(sc))
            for x, y, sc in corners]


# --- Image Preprocessing ---

def skin_mask_ycrcb(bgr):
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    return cv2.inRange(ycrcb,
                       np.array([0,  133,  77], np.uint8),
                       np.array([255,173, 127], np.uint8))

def skin_mask_hsv(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv,
                       np.array([0,  15,  60], np.uint8),
                       np.array([25, 180, 255], np.uint8))

def get_hand_mask(bgr):
    """Combines YCrCb and HSV skin masks with morphological noise cleanup."""
    combined = cv2.bitwise_or(skin_mask_ycrcb(bgr), skin_mask_hsv(bgr))
    k3  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k7  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(combined, cv2.MORPH_OPEN,  k3)
    mask = cv2.morphologyEx(mask,     cv2.MORPH_CLOSE, k15)
    mask = cv2.dilate(mask, k7, iterations=2)
    
    # Isolate the largest connected component (the hand)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n > 1:
        biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        mask = np.uint8(labels == biggest) * 255
    return mask

def normalise_hand(bgr_roi, mask=None, out_size=IMG_SIZE):
    """Crops to hand bounds, places on white background, and resizes."""
    if mask is None:
        mask = get_hand_mask(bgr_roi)
    hand_frac = mask.mean() / 255.0
    
    # Fallback if no hand is detected
    if hand_frac < 0.08:
        gray = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        out  = cv2.resize(gray, (out_size, out_size))
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
        return clahe.apply(out), None, False

    ys, xs = np.where(mask > 0)
    pad = 12
    x1 = max(0,                    xs.min() - pad)
    y1 = max(0,                    ys.min() - pad)
    x2 = min(bgr_roi.shape[1] - 1, xs.max() + pad)
    y2 = min(bgr_roi.shape[0] - 1, ys.max() + pad)

    crop = bgr_roi[y1:y2, x1:x2]
    cmask = mask[y1:y2, x1:x2]
    white = np.full_like(crop, 255)
    
    fg  = cv2.bitwise_and(crop,  crop,  mask=cmask)
    bg  = cv2.bitwise_and(white, white, mask=cv2.bitwise_not(cmask))
    composite = cv2.add(fg, bg)

    # Place in a square canvas to preserve aspect ratio
    h, w = composite.shape[:2]
    side = max(h, w)
    canvas = np.full((side, side, 3), 255, dtype=np.uint8)
    canvas[(side-h)//2:(side-h)//2+h, (side-w)//2:(side-w)//2+w] = composite
    
    resized = cv2.resize(canvas, (out_size, out_size))
    gray    = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    clahe   = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    return clahe.apply(gray), resized, True

def apply_clahe(gray, clip=2.5, tile=4):
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(gray)


# --- Feature Extraction (FAST-guided SIFT & ORB) ---

def _sift():
    return cv2.SIFT_create(nfeatures=0,
                            contrastThreshold=0.01,
                            edgeThreshold=15,
                            sigma=1.4)

def _orb():
    return cv2.ORB_create(nfeatures=150, scaleFactor=1.2, nlevels=8)

def fast_guided_sift(gray, t=15, n=9, max_kp=120):
    """Uses FAST to find corners, then computes SIFT descriptors only at those points."""
    corners = fast_detect(gray, t=t, n=n, nms=True)[:max_kp]
    if not corners:
        return _sift().detectAndCompute(gray, None)
    
    kps  = fast_corners_to_keypoints(corners, size=9.0)
    sift = _sift()
    kps, desc = sift.compute(gray, kps)
    return kps, desc

def multiscale_fast_sift(gray, t=15, n=9, max_kp=120):
    """Extracts features across multiple scales to improve scale invariance."""
    all_desc = []
    for scale in SCALES:
        h, w = gray.shape
        scaled = cv2.resize(gray, (int(w * scale), int(h * scale)))
        _, desc = fast_guided_sift(scaled, t=t, n=n, max_kp=max_kp)
        if desc is not None and len(desc) > 0:
            all_desc.append(desc.astype(np.float32))
    return np.vstack(all_desc) if all_desc else None


# --- Matching Engine ---

def _sift_match(q_desc, t_desc, ratio=RATIO_TEST):
    if q_desc is None or t_desc is None:
        return 0
    if len(q_desc) < 2 or len(t_desc) < 2:
        return 0
    try:
        pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(
            q_desc.astype(np.float32), t_desc, k=2)
        return sum(1 for p in pairs
                   if len(p) == 2 and p[0].distance < ratio * p[1].distance)
    except Exception:
        return 0

def _orb_match(q_desc, t_desc):
    if q_desc is None or t_desc is None:
        return 0
    if len(q_desc) < 2 or len(t_desc) < 2:
        return 0
    try:
        pairs = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(q_desc, t_desc, k=2)
        return sum(1 for p in pairs
                   if len(p) == 2 and p[0].distance < 0.80 * p[1].distance)
    except Exception:
        return 0

def compute_scores(q_sift, q_orb, index, top_k=TOP_K):
    """Fuses SIFT and ORB matching scores."""
    sift_class = defaultdict(list)
    orb_class  = defaultdict(list)
    for lbl, t_sift, t_orb in index:
        sift_class[lbl].append(_sift_match(q_sift, t_sift))
        orb_class[lbl].append(_orb_match(q_orb,  t_orb))

    def agg(d):
        return {l: float(sum(sorted(v, reverse=True)[:top_k])) for l, v in d.items()}

    s_agg = agg(sift_class)
    o_agg = agg(orb_class)
    ms = max(s_agg.values(), default=1) or 1
    mo = max(o_agg.values(), default=1) or 1
    
    # Weighted fusion of normalized scores
    fused = {l: 0.65 * s_agg.get(l, 0) / ms + 0.35 * o_agg.get(l, 0) / mo
             for l in set(s_agg) | set(o_agg)}
    return fused, s_agg


# --- Indexing and Evaluation ---

def build_index(max_per_class=MAX_TRAIN):
    X_tr, y_tr, _, _, _ = load_sign_mnist(max_per_class=max_per_class,
                                           img_size=IMG_SIZE)
    print(f"\nBuilding FAST+SIFT index from {len(X_tr)} training images…")
    orb = _orb()
    index      = []    
    class_repr = {}
    n_sift_kp  = []

    for i, (img, lbl) in enumerate(zip(X_tr, y_tr)):
        enhanced = apply_clahe(img)
        ms_desc = multiscale_fast_sift(enhanced)
        _, desc_o = orb.detectAndCompute(enhanced, None)

        corners = fast_detect(enhanced, t=15, n=9)
        n_sift_kp.append(len(corners))

        index.append((int(lbl),
                       ms_desc.astype(np.float32) if ms_desc is not None else None,
                       desc_o))
        if lbl not in class_repr:
            class_repr[lbl] = enhanced
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(X_tr)}  avg FAST corners: {np.mean(n_sift_kp):.1f}")

    valid = sum(1 for _, s, _ in index if s is not None)
    print(f"  Index: {len(index)} entries ({valid} with SIFT desc)")
    print(f"  Avg FAST corners/image: {np.mean(n_sift_kp):.1f}")

    data = dict(index=index, label_map=LABEL_MAP, class_repr=class_repr)
    with open(INDEX_PATH, 'wb') as f:
        pickle.dump(data, f)
    print(f"  Saved → {INDEX_PATH}")
    return data

def load_index():
    if not os.path.exists(INDEX_PATH):
        print("Index not found. Run with --build_index first."); sys.exit(1)
    with open(INDEX_PATH, 'rb') as f:
        return pickle.load(f)


# --- Temporal & Adaptive Utilities ---

class TemporalSmoother:
    """Applies Exponential Moving Average to smooth frame-to-frame predictions."""
    def __init__(self, label_map, alpha=0.40):
        self.labels = sorted(label_map.keys())
        self.alpha  = alpha
        self.state  = {l: 0.0 for l in self.labels}

    def update(self, fused):
        for l in self.labels:
            self.state[l] = (1 - self.alpha) * self.state[l] + self.alpha * fused.get(l, 0.0)

    def predict(self, min_score=0.10):
        if not self.state:
            return 'No Match', 0.0
        best = max(self.state, key=self.state.get)
        total = sum(self.state.values()) or 1
        conf  = self.state[best] / total
        if self.state[best] < min_score:
            return 'No Match', conf
        return LABEL_MAP.get(best, '?'), conf

    def reset(self):
        self.state = {l: 0.0 for l in self.labels}

class AdaptiveThreshold:
    """Maintains a rolling threshold to adjust to changing lighting/environments."""
    def __init__(self, init=MIN_SCORE_INIT):
        self._buf   = deque(maxlen=60)
        self._fixed = init

    def update(self, score):
        self._buf.append(score)

    @property
    def value(self):
        if len(self._buf) < 10:
            return self._fixed
        a = np.array(self._buf)
        return max(3.0, a.mean() - 0.5 * a.std())


def evaluate(data=None):
    if data is None:
        data = load_index()
    index     = data['index']
    label_map = data['label_map']
    orb       = _orb()

    _, _, X_te, y_te, _ = load_sign_mnist(img_size=IMG_SIZE)
    MAX_EVAL = 25
    c = Counter(); sel = []
    for i, l in enumerate(y_te):
        if c[l] < MAX_EVAL: sel.append(i); c[l] += 1
    X_te = X_te[sel]; y_te = y_te[sel]

    print(f"\nEvaluating on {len(X_te)} test images…")
    y_pred = []
    for i, (img, lbl) in enumerate(zip(X_te, y_te)):
        enhanced = apply_clahe(img)
        q_sift   = multiscale_fast_sift(enhanced)
        _, q_orb = orb.detectAndCompute(enhanced, None)
        fused, _ = compute_scores(q_sift, q_orb, index)
        pred     = max(fused, key=fused.get) if fused else -1
        y_pred.append(pred)
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(X_te)}…")

    y_pred = np.array(y_pred)
    valid  = y_pred != -1
    acc    = accuracy_score(y_te[valid], y_pred[valid])
    classes     = sorted(label_map.keys())
    class_names = [label_map[c] for c in classes]
    print(f"\nAccuracy (matched only): {acc*100:.2f}%")
    print(classification_report(y_te[valid], y_pred[valid],
                                  labels=classes, target_names=class_names,
                                  zero_division=0))
    _save_cm(y_te[valid], y_pred[valid], classes, class_names)
    return acc

def _save_cm(y_true, y_pred, classes, names):
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    fig, ax = plt.subplots(figsize=(15, 13))
    im = ax.imshow(cm, cmap='YlOrRd')
    plt.colorbar(im, ax=ax)
    ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    thresh = cm.max() / 2.0
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] > 0:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        fontsize=7,
                        color='white' if cm[i, j] > thresh else 'black')
    ax.set_xlabel('Predicted', fontsize=11); ax.set_ylabel('True', fontsize=11)
    ax.set_title('Method 2 Final (FAST+SIFT) — Confusion Matrix',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, 'm2_final_confusion.png')
    plt.savefig(path, dpi=130); plt.close()
    print(f"  CM saved → {path}")


# --- Live Webcam Demo ---

def webcam_demo(data=None):
    if data is None:
        data = load_index()
    index      = data['index']
    label_map  = data['label_map']
    class_repr = data.get('class_repr', {})

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam."); return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    smoother      = TemporalSmoother(label_map, alpha=0.45)
    adapt_thr     = AdaptiveThreshold()
    orb_det       = _orb()

    letter_display = "?"
    conf_display   = 0.0
    raw_score      = 0.0
    hand_detected  = False
    debug_mode     = False
    last_repr      = None
    last_norm_dbg  = None
    last_mask_dbg  = None
    last_fast_kps  = []       
    last_t         = 0.0
    INTERVAL       = 0.17     

    print("\n[Webcam] FAST+SIFT")
    print("  Q=quit | D=debug | R=reset | S=screenshot")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)
        H, W  = frame.shape[:2]

        x1, y1 = ROI_X, ROI_Y
        x2, y2 = ROI_X + ROI_W, ROI_Y + ROI_H
        roi_bgr = frame[y1:y2, x1:x2].copy()

        # Update skin mask
        mask      = get_hand_mask(roi_bgr)
        hand_frac = mask.mean() / 255.0
        hand_detected = hand_frac > 0.08

        # Normalize ROI to match training data style
        norm_gray, norm_dbg, seg_ok = normalise_hand(roi_bgr, mask)

        now = time.time()
        if now - last_t > INTERVAL:
            last_t = now
            if hand_detected:
                last_fast_kps = fast_detect(norm_gray, t=15, n=9, nms=True)[:80]

                q_sift = multiscale_fast_sift(norm_gray)
                _, q_orb = orb_det.detectAndCompute(norm_gray, None)

                fused, s_agg = compute_scores(q_sift, q_orb, index)
                raw_score    = max(s_agg.values(), default=0)
                adapt_thr.update(raw_score)
                smoother.update(fused)
                letter_display, conf_display = smoother.predict(min_score=0.10)

                if fused:
                    best_lbl  = max(fused, key=fused.get)
                    last_repr = class_repr.get(best_lbl)

                last_norm_dbg = norm_dbg
                last_mask_dbg = mask.copy()
            else:
                smoother.reset()
                letter_display = "No Hand"
                conf_display   = 0.0
                last_fast_kps  = []

        # UI Overlay: Skin Mask Blending
        mc = np.zeros_like(roi_bgr)
        mc[:, :, 1] = mask                    
        blended = cv2.addWeighted(roi_bgr, 0.78, mc, 0.22, 0)
        frame[y1:y2, x1:x2] = blended

        # Draw detected keypoints
        sx = ROI_W / IMG_SIZE; sy = ROI_H / IMG_SIZE
        for cx, cy, sc in last_fast_kps:
            fx = int(cx * sx) + x1; fy = int(cy * sy) + y1
            radius = max(3, int(sc / 400))    
            cv2.circle(frame, (fx, fy), radius, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.circle(frame, (fx, fy), 2,      (255, 50, 0),  -1, cv2.LINE_AA)

        if   letter_display == 'No Hand':    box_c = (80,  80,  80)
        elif letter_display == 'No Match':   box_c = (0,   60, 220)
        else:                                box_c = (0,  230, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), box_c, 3)

        cv2.putText(frame,
                    f"Hand: {hand_frac*100:.0f}%  FAST KPs: {len(last_fast_kps)}",
                    (x1 + 6, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 180), 1, cv2.LINE_AA)

        # Bottom HUD
        hud_h = 165
        ov = frame.copy()
        cv2.rectangle(ov, (0, H - hud_h), (W, H), (12, 12, 12), -1)
        cv2.addWeighted(ov, 0.72, frame, 0.28, 0, frame)

        if letter_display in ('No Match', 'No Hand'):
            lc   = (60, 80, 255) if letter_display == 'No Match' else (110, 110, 110)
            lsz  = 1.1
        else:
            lc   = (0, 255, 100)
            lsz  = 4.2
        cv2.putText(frame, letter_display, (20, H - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, lsz, lc, 3, cv2.LINE_AA)

        bx = 195; by_top = H-118; by_bot = H-88; bmax = 220
        bw = int(conf_display * bmax)
        cv2.rectangle(frame, (bx, by_top), (bx+bmax, by_bot), (50,50,50), -1)
        cv2.rectangle(frame, (bx, by_top), (bx+bw,   by_bot), lc,        -1)
        cv2.putText(frame, f"Conf: {conf_display*100:.0f}%",
                    (bx, H-126), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (200,200,200), 1, cv2.LINE_AA)

        cv2.putText(frame,
                    f"SIFT score: {int(raw_score)}   Adaptive thr: {adapt_thr.value:.1f}",
                    (bx, H - 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (155,155,155), 1, cv2.LINE_AA)

        cv2.putText(frame, "FAST+SIFT+ORB+EMA",
                    (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255,255,255), 1, cv2.LINE_AA)
        cv2.putText(frame, "Q=quit  D=debug  R=reset  S=screenshot",
                    (8, H - hud_h + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (160,160,160), 1, cv2.LINE_AA)

        # Side Debug Panel (Toggled via 'D')
        if debug_mode:
            PW, PH, GAP = 100, 100, 5
            panels, labels_p = [], []

            p1 = cv2.resize(roi_bgr, (PW, PH)); panels.append(p1); labels_p.append("Raw ROI")
            
            mk_vis = cv2.cvtColor(last_mask_dbg if last_mask_dbg is not None
                                   else mask, cv2.COLOR_GRAY2BGR)
            mk_vis[:,:,0]=0; mk_vis[:,:,2]=0
            p2 = cv2.resize(mk_vis,(PW,PH)); panels.append(p2); labels_p.append("Skin Mask")
            
            if last_norm_dbg is not None:
                p3 = cv2.resize(last_norm_dbg, (PW,PH))
            else:
                p3 = cv2.resize(cv2.cvtColor(norm_gray,cv2.COLOR_GRAY2BGR),(PW,PH))
            
            scale_p = PW / IMG_SIZE
            for fx2, fy2, sc2 in last_fast_kps[:40]:
                px2 = int(fx2*scale_p); py2=int(fy2*scale_p)
                cv2.circle(p3,(px2,py2),max(2,int(sc2/500)),(0,255,255),1)
                cv2.circle(p3,(px2,py2),1,(255,50,0),-1)
            panels.append(p3); labels_p.append("Normalised+KPs")
            
            if last_repr is not None:
                p4 = cv2.resize(cv2.cvtColor(last_repr,cv2.COLOR_GRAY2BGR),(PW,PH))
            else:
                p4 = np.zeros((PH,PW,3),np.uint8)
            panels.append(p4); labels_p.append("Best Match")

            strip = panels[0]
            for p in panels[1:]:
                strip = np.hstack([strip, np.full((PH,GAP,3),25,np.uint8), p])
            
            label_bar = np.zeros((18, strip.shape[1], 3), np.uint8)
            for pi, lbl_p in enumerate(labels_p):
                lx = pi*(PW+GAP) + 2
                cv2.putText(label_bar, lbl_p, (lx, 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0,220,220), 1)
            strip = np.vstack([label_bar, strip])

            sh, sw = strip.shape[:2]
            px_off = W - sw - 8; py_off = 34
            frame[py_off:py_off+sh, px_off:px_off+sw] = strip
            cv2.rectangle(frame,(px_off-2,py_off-2),(px_off+sw+2,py_off+sh+2),(0,200,255),2)

            if smoother.state:
                top3  = sorted(smoother.state.items(), key=lambda x:-x[1])[:3]
                total = sum(smoother.state.values()) or 1
                for rank, (lbl, sc) in enumerate(top3):
                    nm  = label_map.get(lbl,'?')
                    pct = sc/total*100
                    bw2 = int(pct*2)
                    by2 = y1+35 + rank*32
                    bx2 = x2+10
                    cv2.rectangle(frame,(bx2,by2),(bx2+bw2,by2+22),(60,110,180),-1)
                    cv2.putText(frame,f"{nm}: {pct:.0f}%",(bx2+4,by2+16),
                                cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1,cv2.LINE_AA)

        cv2.imshow("Sign Language", frame)
        key = cv2.waitKey(1) & 0xFF
        if   key == ord('q'): break
        elif key == ord('d'): debug_mode = not debug_mode
        elif key == ord('r'): smoother.reset(); print("  Smoother reset.")
        elif key == ord('s'):
            fn = f"shot_{int(time.time())}.png"; cv2.imwrite(fn,frame)
            print(f"  Screenshot saved: {fn}")

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='FAST + SIFT')
    parser.add_argument('--build_index', action='store_true')
    parser.add_argument('--webcam',      action='store_true')
    parser.add_argument('--evaluate',    action='store_true')
    args = parser.parse_args()

    data = None
    if args.build_index:
        data = build_index()
    if args.evaluate:
        evaluate(data)
    if args.webcam:
        webcam_demo(data)
    if not any([args.build_index, args.webcam, args.evaluate]):
        data = build_index()
        webcam_demo(data)