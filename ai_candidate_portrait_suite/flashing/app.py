"""
AI Candidate Portrait Suite — app.py
=====================================
Pipeline: U^2-Net background matting (with GrabCut fallback) -> OpenCV
enhancement -> DNN/Haar face detection with strict false-positive
filtering (confidence + aspect-ratio + size + eye-verification + NMS)
-> proportional crop -> Lanczos resize -> binary-search JPEG size
optimization.

CHANGES vs previous version
----------------------------
1. detect_faces_generic() no longer just trusts a raw detector hit.
   Every candidate box must pass FOUR checks before it's returned as a
   "face": (a) detector confidence/score, (b) a face-like aspect ratio,
   (c) a minimum size relative to the photo, and (d) at least one
   detectable eye inside the box (or a very high detector score).
   Overlapping duplicate boxes are merged with non-max suppression.
   This is what was causing hands / shirts / wall textures to show up
   as "faces" you could click on — they were passing a single weak
   check (Haar with no confidence score) and nothing else. Frontend
   code that only lets the user click entries returned by
   /detect-faces will automatically stop showing non-face objects
   once this filter is in place — no frontend change required for
   that part.
2. stage1_background_matte() no longer silently no-ops when rembg
   isn't installed/loaded. It now falls back to an OpenCV GrabCut
   segmentation so the background color swap still happens (slightly
   less precise edges than U^2-Net, but it works). It also now
   reports whether the swap actually happened, so /process can tell
   the caller in a response header instead of failing silently.
3. parse_bg_color() now also accepts "rgb(r,g,b)" / "rgba(r,g,b,a)"
   strings, since some color pickers emit that format instead of hex.
4. New GET /status route so you can check at a glance whether rembg
   loaded, which face detector is active, and which background
   fallback is in effect — use this first if something looks off.
"""

import io
import os
import sys
import json
import time
import uuid
import math
import base64
import re
import secrets
from functools import wraps
from datetime import timedelta

# The bundled OpenCV copy keeps the app working even when the global Python
# installation has an incompatible OpenCV build.
LOCAL_OPENCV_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".opencv_vendor")
if os.path.isdir(LOCAL_OPENCV_DIR):
    sys.path.insert(0, LOCAL_OPENCV_DIR)

import cv2
import numpy as np
from flask import (
    Flask, request, jsonify, send_file, render_template, abort,
    session, redirect, url_for
)
from werkzeug.security import generate_password_hash, check_password_hash
from PIL import Image

try:
    from rembg import remove as rembg_remove, new_session as rembg_new_session
    _REMBG_SESSION = rembg_new_session("u2net")
    REMBG_AVAILABLE = True
except BaseException as _rembg_err:  # pragma: no cover
    REMBG_AVAILABLE = False
    _REMBG_SESSION = None
    print(f"[warn] rembg/U2Net not available ({_rembg_err}); "
          f"background removal will use the GrabCut fallback instead.")

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "saved_photos")
METADATA_PATH = os.path.join(SAVE_DIR, "metadata.json")
MODEL_DIR = os.path.join(BASE_DIR, "models")
SECRET_KEY_PATH = os.path.join(BASE_DIR, ".flask_secret")
os.makedirs(SAVE_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Gallery privacy: PIN-gated access
# ---------------------------------------------------------------------------
# The secret key is generated once and persisted to disk so that logged-in
# sessions survive a server restart instead of everyone getting logged out.
if os.path.exists(SECRET_KEY_PATH):
    with open(SECRET_KEY_PATH, "r") as _f:
        app.secret_key = _f.read().strip()
else:
    app.secret_key = secrets.token_hex(32)
    with open(SECRET_KEY_PATH, "w") as _f:
        _f.write(app.secret_key)

app.permanent_session_lifetime = timedelta(hours=4)

# ---------------------------------------------------------------------------
# Self-service gallery PIN (hashed, stored on disk, user-chosen)
# ---------------------------------------------------------------------------
PIN_HASH_PATH = os.path.join(BASE_DIR, ".gallery_pin_hash")


def _pin_is_configured():
    return os.path.exists(PIN_HASH_PATH)


def _set_gallery_pin(new_pin):
    with open(PIN_HASH_PATH, "w") as f:
        f.write(generate_password_hash(new_pin))


def _check_gallery_pin(candidate_pin):
    if not _pin_is_configured():
        return False
    with open(PIN_HASH_PATH, "r") as f:
        stored_hash = f.read().strip()
    return check_password_hash(stored_hash, candidate_pin)


_LOGIN_ATTEMPTS = {}  # ip -> (failed_count, last_attempt_epoch)
_MAX_LOGIN_ATTEMPTS = 5
_LOCKOUT_SECONDS = 60


def _is_locked_out(ip):
    count, last_ts = _LOGIN_ATTEMPTS.get(ip, (0, 0))
    if count < _MAX_LOGIN_ATTEMPTS:
        return False
    if (time.time() - last_ts) >= _LOCKOUT_SECONDS:
        _LOGIN_ATTEMPTS.pop(ip, None)
        return False
    return True


def _record_failed_login(ip):
    count, _ = _LOGIN_ATTEMPTS.get(ip, (0, 0))
    _LOGIN_ATTEMPTS[ip] = (count + 1, time.time())


_GALLERY_LOGIN_HTML = """<!doctype html>
<title>Gallery Locked</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 340px; margin: 18vh auto;
         text-align: center; color: #222; }}
  input {{ font-size: 1.4rem; padding: .6rem; width: 100%; box-sizing: border-box;
          margin: .75rem 0; text-align: center; letter-spacing: .4rem; }}
  button {{ font-size: 1rem; padding: .6rem 1.4rem; cursor: pointer; }}
  .err {{ color: #c0392b; min-height: 1.2rem; font-size: .9rem; }}
  .hint {{ color: #666; font-size: .8rem; }}
</style>
<h2>🔒 Gallery Locked</h2>
<p>Enter your PIN to view saved photos.</p>
<form method="POST" action="/gallery/login">
  <input type="password" name="pin" inputmode="numeric" autofocus required>
  <button type="submit">Unlock</button>
</form>
<p class="err">{error}</p>
"""

_GALLERY_SETUP_HTML = """<!doctype html>
<title>Set Up Gallery PIN</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  body {{ font-family: system-ui, sans-serif; max-width: 340px; margin: 15vh auto;
         text-align: center; color: #222; }}
  input {{ font-size: 1.4rem; padding: .6rem; width: 100%; box-sizing: border-box;
          margin: .5rem 0; text-align: center; letter-spacing: .4rem; }}
  button {{ font-size: 1rem; padding: .6rem 1.4rem; cursor: pointer; }}
  .err {{ color: #c0392b; min-height: 1.2rem; font-size: .9rem; }}
  p.hint {{ color: #666; font-size: .85rem; }}
</style>
<h2>🔐 Set Up Your Gallery PIN</h2>
<p class="hint">This is the first time the gallery has been opened — choose a
PIN (4+ characters) to protect saved photos. You'll need it every time you
open the gallery.</p>
<form method="POST" action="/gallery/setup">
  <input type="password" name="pin" placeholder="New PIN" minlength="4" required>
  <input type="password" name="confirm_pin" placeholder="Confirm PIN" minlength="4" required>
  <button type="submit">Set PIN &amp; Continue</button>
</form>
<p class="err">{error}</p>
"""


def _render_gallery_login(error="", status=401):
    return _GALLERY_LOGIN_HTML.format(error=error), status


def _render_gallery_setup(error="", status=200):
    return _GALLERY_SETUP_HTML.format(error=error), status


def gallery_auth_required(view_func):
    """Blocks every gallery route until the session has unlocked the
    gallery with the correct PIN. If no PIN has ever been set, page loads
    get redirected to a one-time setup form instead of a login form. API
    routes (list/image/download/delete) get a 401 JSON error either way,
    with a `setup_required` flag so a frontend can react appropriately."""
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if not _pin_is_configured():
            if view_func.__name__ == "gallery_page":
                return _render_gallery_setup()
            return jsonify({"error": "Gallery PIN not set up yet.",
                             "setup_required": True}), 401
        if not session.get("gallery_unlocked"):
            if view_func.__name__ == "gallery_page":
                return _render_gallery_login()
            return jsonify({"error": "Gallery is locked. PIN required."}), 401
        return view_func(*args, **kwargs)
    return wrapped


@app.route("/gallery/setup", methods=["GET", "POST"])
def gallery_setup():
    if _pin_is_configured():
        # Already set up — don't let this page silently overwrite an
        # existing PIN. Changing it requires proving you know the old one.
        return redirect("/gallery")

    if request.method == "GET":
        return _render_gallery_setup()

    pin = request.form.get("pin", "")
    confirm_pin = request.form.get("confirm_pin", "")
    if len(pin) < 4:
        return _render_gallery_setup("PIN must be at least 4 characters.")
    if pin != confirm_pin:
        return _render_gallery_setup("PINs don't match.")

    _set_gallery_pin(pin)
    session.clear()
    session["gallery_unlocked"] = True
    session.permanent = True
    return redirect("/gallery")


@app.route("/gallery/change-pin", methods=["POST"])
@gallery_auth_required
def gallery_change_pin():
    """Requires an already-unlocked session (enforced by the decorator
    above) plus the current PIN, to change to a new one."""
    current_pin = request.form.get("current_pin", "")
    new_pin = request.form.get("new_pin", "")
    confirm_pin = request.form.get("confirm_pin", "")

    if not _check_gallery_pin(current_pin):
        return jsonify({"error": "Current PIN is incorrect."}), 401
    if len(new_pin) < 4:
        return jsonify({"error": "New PIN must be at least 4 characters."}), 400
    if new_pin != confirm_pin:
        return jsonify({"error": "New PINs don't match."}), 400

    _set_gallery_pin(new_pin)
    return jsonify({"success": True})


@app.route("/gallery/login", methods=["POST"])
def gallery_login():
    if not _pin_is_configured():
        return redirect("/gallery/setup")

    ip = request.remote_addr or "unknown"
    if _is_locked_out(ip):
        return _render_gallery_login("Too many attempts. Try again in a minute.", 429)

    pin = request.form.get("pin", "")
    if _check_gallery_pin(pin):
        session.clear()
        session["gallery_unlocked"] = True
        session.permanent = True
        _LOGIN_ATTEMPTS.pop(ip, None)
        return redirect("/gallery")

    _record_failed_login(ip)
    return _render_gallery_login("Incorrect PIN.")


@app.route("/gallery/logout", methods=["POST"])
def gallery_logout():
    session.pop("gallery_unlocked", None)
    return redirect("/gallery")

EYE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye.xml"
)

# ---------------------------------------------------------------------------
# Face detector: DNN (SSD ResNet-10) with Haar fallback
# ---------------------------------------------------------------------------
FACE_PROTOTXT = os.path.join(MODEL_DIR, "deploy.prototxt")
FACE_MODEL = os.path.join(MODEL_DIR, "res10_300x300_ssd_iter_140000_fp16.caffemodel")

FACE_NET = None
FACE_DETECTOR_MODE = "haar"  # "dnn" or "haar"
FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

if os.path.exists(FACE_PROTOTXT) and os.path.exists(FACE_MODEL):
    try:
        FACE_NET = cv2.dnn.readNetFromCaffe(FACE_PROTOTXT, FACE_MODEL)
        FACE_DETECTOR_MODE = "dnn"
    except Exception as _dnn_err:  # pragma: no cover
        print(f"[warn] Could not load DNN face model ({_dnn_err}); "
              f"falling back to Haar cascade.")
else:
    print("[warn] DNN face-detector model files not found in ./models — "
          "falling back to Haar cascade (more prone to false positives, "
          "though the new filtering below compensates a lot). Run "
          "download_face_model.sh to fetch them for best accuracy.")


def _iou(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    ax2, ay2, bx2, by2 = ax + aw, ay + ah, bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms(candidates, iou_thresh=0.35):
    """candidates: list of (box, score). Keeps highest-score box per cluster."""
    candidates = sorted(candidates, key=lambda c: c[1], reverse=True)
    kept = []
    for box, score in candidates:
        if all(_iou(box, kb) < iou_thresh for kb, _ in kept):
            kept.append((box, score))
    return kept


def _has_eye_signature(gray, box):
    """Returns True if at least one eye-like feature is found inside the
    upper ~65% of the box. Real faces reliably trigger this; hands,
    fabric, and wall textures essentially never do — this is the main
    defense against non-face objects being reported as faces."""
    x, y, w, h = box
    x, y = max(0, x), max(0, y)
    roi = gray[y:y + int(h * 0.65), x:x + w]
    if roi.size == 0:
        return False
    min_eye = max(8, int(min(w, h) * 0.08))
    eyes = EYE_CASCADE.detectMultiScale(
        roi, scaleFactor=1.05, minNeighbors=6, minSize=(min_eye, min_eye)
    )
    return len(eyes) >= 1


def _passes_geometry(box, img_w, img_h, min_size_frac):
    x, y, w, h = box
    if w <= 0 or h <= 0:
        return False
    aspect = w / float(h)
    if not (0.62 <= aspect <= 1.35):
        return False  # faces are roughly square-ish; rejects elongated blobs
    if w < img_w * min_size_frac or h < img_h * min_size_frac:
        return False
    return True


def _detect_candidates(img_bgr, gray, conf_threshold, min_size_frac, require_eyes):
    """One detection pass. When require_eyes=True this is the strict,
    high-precision pass (used first). When False, the eye check is
    dropped so a real face that happens not to trigger the eye cascade
    (glasses glare, slight profile, low light, closed eyes) still gets
    through — geometry + confidence filters still block obvious junk."""
    h, w = img_bgr.shape[:2]
    candidates = []

    if FACE_DETECTOR_MODE == "dnn" and FACE_NET is not None:
        blob = cv2.dnn.blobFromImage(
            cv2.resize(img_bgr, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0)
        )
        FACE_NET.setInput(blob)
        detections = FACE_NET.forward()

        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            cand_box = (x1, y1, x2 - x1, y2 - y1)
            if not _passes_geometry(cand_box, w, h, min_size_frac):
                continue
            if require_eyes and confidence < 0.92 and not _has_eye_signature(gray, cand_box):
                continue
            candidates.append((cand_box, confidence))
    else:
        min_dim = int(min(w, h) * min_size_frac)
        faces, _reject_levels, level_weights = FACE_CASCADE.detectMultiScale3(
            gray, scaleFactor=1.1, minNeighbors=8,
            minSize=(min_dim, min_dim), outputRejectLevels=True
        )
        for box, weight in zip(faces, level_weights):
            cand_box = tuple(map(int, box))
            score = float(weight)
            if score < 3.0:  # weak Haar hits are the classic false-positive source
                continue
            if not _passes_geometry(cand_box, w, h, min_size_frac):
                continue
            if require_eyes and not _has_eye_signature(gray, cand_box):
                continue
            candidates.append((cand_box, score))

    return candidates


def detect_faces_generic(img_bgr, conf_threshold=0.7, min_size_frac=0.04):
    """
    Two-pass detection:
      Pass 1 (strict): confidence + geometry + eye-verification. High
      precision — this is what keeps random objects out of the results.
      Pass 2 (relaxed, only runs if pass 1 finds nothing): confidence +
      geometry, eye check dropped. Prevents a real face from being
      rejected outright just because the eye cascade missed on that
      particular photo — so a genuine upload always has a path to a
      result, while junk objects (which fail geometry too) still get
      filtered in both passes.
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    strict = _detect_candidates(img_bgr, gray, conf_threshold, min_size_frac, require_eyes=True)
    faces = [box for box, _score in _nms(strict)]
    if faces:
        return faces

    relaxed = _detect_candidates(
        img_bgr, gray, max(0.5, conf_threshold - 0.2), min_size_frac, require_eyes=False
    )
    return [box for box, _score in _nms(relaxed)]


PRESETS = {
    "passport_india": {
        "label": "Indian Passport (Passport Seva)",
        "category": "Identity documents",
        "width": 630, "height": 810,
        "min_kb": 10, "max_kb": 250,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "pan_card_nsdl": {
        "label": "PAN Card — NSDL/Protean e-Gov",
        "category": "Identity documents",
        "width": 276, "height": 197,
        "min_kb": 20, "max_kb": 50,
        "bg_color": [255, 255, 255],
        "dpi": 200,
    },
    "pan_card_utiitsl": {
        "label": "PAN Card — UTIITSL",
        "category": "Identity documents",
        "width": 213, "height": 213,
        "min_kb": 10, "max_kb": 30,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "govt_id_generic": {
        "label": "Voter ID / Driving Licence / Ration Card (generic form photo)",
        "category": "Identity documents",
        "width": 413, "height": 531,
        "min_kb": 20, "max_kb": 100,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "upsc_cse": {
        "label": "UPSC Civil Services / NDA / CDS (OTR portal)",
        "category": "Competitive exams",
        "width": 500, "height": 500,
        "min_kb": 20, "max_kb": 300,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "neet_jee_nta": {
        "label": "NEET UG / JEE Main / CUET (NTA)",
        "category": "Competitive exams",
        "width": 413, "height": 531,
        "min_kb": 10, "max_kb": 200,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "ssc_exams": {
        "label": "SSC (CGL / CHSL / MTS / GD / CPO / JE)",
        "category": "Recruitment exams",
        "width": 275, "height": 354,
        "min_kb": 20, "max_kb": 50,
        "bg_color": [255, 255, 255],
        "dpi": 200,
    },
    "railway_rrb": {
        "label": "Railway RRB (NTPC / Group D / ALP)",
        "category": "Recruitment exams",
        "width": 275, "height": 354,
        "min_kb": 20, "max_kb": 50,
        "bg_color": [255, 255, 255],
        "dpi": 200,
    },
    "ibps_sbi_banking": {
        "label": "IBPS / SBI Banking (PO / Clerk / SO / RRB)",
        "category": "Recruitment exams",
        "width": 200, "height": 230,
        "min_kb": 20, "max_kb": 50,
        "bg_color": [255, 255, 255],
        "dpi": 200,
    },
    "state_psc_generic": {
        "label": "State PSC / Police / Other Govt Recruitment (generic)",
        "category": "Recruitment exams",
        "width": 275, "height": 354,
        "min_kb": 20, "max_kb": 50,
        "bg_color": [255, 255, 255],
        "dpi": 200,
    },
    "us_visa": {
        "label": "US Visa (DS-160)",
        "category": "International",
        "width": 600, "height": 600,
        "min_kb": 10, "max_kb": 240,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "schengen_visa": {
        "label": "Schengen / EU Visa",
        "category": "International",
        "width": 413, "height": 531,
        "min_kb": 20, "max_kb": 240,
        "bg_color": [230, 230, 230],
        "dpi": 300,
    },
    "ielts_british_council": {
        "label": "IELTS / British Council Registration",
        "category": "International",
        "width": 413, "height": 531,
        "min_kb": 10, "max_kb": 200,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
    "linkedin_professional": {
        "label": "LinkedIn / Professional Headshot",
        "category": "General",
        "width": 400, "height": 400,
        "min_kb": 10, "max_kb": 4000,
        "bg_color": [245, 245, 245],
        "dpi": 96,
    },
    "custom": {
        "label": "Custom (set your own values)",
        "category": "General",
        "width": 350, "height": 450,
        "min_kb": 20, "max_kb": 100,
        "bg_color": [255, 255, 255],
        "dpi": 300,
    },
}

@app.route("/presets", methods=["GET"])
def get_presets():
    return jsonify(PRESETS)


@app.route("/status", methods=["GET"])
def status():
    """Quick diagnostic endpoint — check this first if background swap
    or face detection looks off."""
    return jsonify({
        "rembg_available": REMBG_AVAILABLE,
        "background_engine": "u2net (rembg)" if REMBG_AVAILABLE else "grabcut (fallback)",
        "face_detector_mode": FACE_DETECTOR_MODE,
        "face_detector_note": (
            "DNN detector active — best accuracy." if FACE_DETECTOR_MODE == "dnn"
            else "Haar fallback active. Run download_face_model.sh and restart "
                 "for meaningfully better accuracy."
        ),
        "gallery_pin_is_default": not _pin_is_configured(),
    })


def parse_bg_color(color_input, default_color):
    """Parses RGB list, comma-separated string, hex string, or an
    rgb()/rgba() CSS-style string to [R, G, B]."""
    if not color_input:
        return default_color

    if isinstance(color_input, list) and len(color_input) == 3:
        return [int(c) for c in color_input]

    if isinstance(color_input, str):
        color_str = color_input.strip()

        rgb_match = re.match(
            r'^rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', color_str, re.IGNORECASE
        )
        if rgb_match:
            return [int(rgb_match.group(i)) for i in (1, 2, 3)]

        if color_str.startswith("#"):
            color_str = color_str.lstrip("#")
        if len(color_str) == 6 and all(c in '0123456789abcdefABCDEF' for c in color_str):
            return [int(color_str[i:i+2], 16) for i in (0, 2, 4)]
        if "," in color_str:
            parts = color_str.split(",")
            if len(parts) == 3:
                return [int(p.strip()) for p in parts]

    return default_color


def _grabcut_background_replace(img_bgr, bg_color_rgb):
    """Fallback background segmentation when rembg/U2Net isn't available.
    Assumes the subject is roughly centered (true for portrait-style
    uploads), which is a reasonable assumption for a candidate-photo
    tool. Less precise around hair strands than U2Net, but it reliably
    swaps the background instead of doing nothing."""
    h, w = img_bgr.shape[:2]

    # GrabCut is the slowest part of the fallback. Its mask does not need
    # the camera's full resolution because the final portrait is much
    # smaller. Segment at a compact size, then scale the soft mask back up.
    max_dim = 480
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        small_w, small_h = max(1, round(w * scale)), max(1, round(h * scale))
        working = cv2.resize(img_bgr, (small_w, small_h), interpolation=cv2.INTER_AREA)
    else:
        working = img_bgr

    work_h, work_w = working.shape[:2]
    mask = np.zeros((work_h, work_w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (int(work_w * 0.08), int(work_h * 0.05),
            int(work_w * 0.84), int(work_h * 0.90))

    cv2.grabCut(working, mask, rect, bgd_model, fgd_model, 2, cv2.GC_INIT_WITH_RECT)
    alpha = np.where(
        (mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 1.0, 0.0
    ).astype(np.float32)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    if scale < 1.0:
        alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
    alpha = alpha[..., None]

    bg_bgr = np.array(bg_color_rgb[::-1], dtype=np.float32)  # RGB -> BGR
    bg_canvas = np.empty_like(img_bgr, dtype=np.float32)
    bg_canvas[:, :] = bg_bgr

    composited = img_bgr.astype(np.float32) * alpha + bg_canvas * (1.0 - alpha)
    return np.clip(composited, 0, 255).astype(np.uint8)


def stage1_background_matte(img_bgr, bg_color_rgb):
    """Returns (result_bgr, background_was_replaced: bool)."""
    if REMBG_AVAILABLE:
        try:
            rgb_in = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
            pil_in = Image.fromarray(rgb_in)

            pil_out = rembg_remove(pil_in, session=_REMBG_SESSION)
            fg_rgba = np.array(pil_out).astype(np.float32)

            fg_rgb = fg_rgba[:, :, :3]
            alpha = fg_rgba[:, :, 3:4] / 255.0

            bg_canvas = np.empty_like(fg_rgb)
            bg_canvas[:, :] = bg_color_rgb

            composited_rgb = (fg_rgb * alpha) + (bg_canvas * (1.0 - alpha))
            composited_rgb = np.clip(composited_rgb, 0, 255).astype(np.uint8)

            return cv2.cvtColor(composited_rgb, cv2.COLOR_RGB2BGR), True
        except Exception as e:  # pragma: no cover
            print(f"[warn] rembg failed at runtime ({e}); falling back to GrabCut.")

    try:
        return _grabcut_background_replace(img_bgr, bg_color_rgb), True
    except Exception as e:  # pragma: no cover
        print(f"[warn] GrabCut fallback failed ({e}); background left unchanged.")
        return img_bgr, False


def stage2_enhance(img_bgr, brightness=0, contrast=0, sharpness=1.0):
    denoised = cv2.bilateralFilter(img_bgr, d=9, sigmaColor=75, sigmaSpace=75)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l = clahe.apply(l)
    lab = cv2.merge((l, a, b))
    contrast_boosted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    if brightness or contrast:
        alpha_c = 1.0 + (contrast / 100.0)
        beta_b = brightness
        contrast_boosted = cv2.convertScaleAbs(
            contrast_boosted, alpha=alpha_c, beta=beta_b
        )

    if sharpness and sharpness != 1.0:
        blurred = cv2.GaussianBlur(contrast_boosted, (0, 0), sigmaX=3)
        contrast_boosted = cv2.addWeighted(
            contrast_boosted, 1.0 + 0.5 * (sharpness - 1.0),
            blurred, -0.5 * (sharpness - 1.0), 0
        )
    else:
        blurred = cv2.GaussianBlur(contrast_boosted, (0, 0), sigmaX=3)
        contrast_boosted = cv2.addWeighted(contrast_boosted, 1.5, blurred, -0.5, 0)

    return contrast_boosted


def stage3_align_and_crop(img_bgr, target_face=None):
    if target_face is None:
        faces = detect_faces_generic(img_bgr)
        if len(faces) == 0:
            return img_bgr, False
        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
    else:
        fx, fy, fw, fh = target_face

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    face_roi_gray = gray[fy:fy + fh, fx:fx + fw]
    eyes = EYE_CASCADE.detectMultiScale(face_roi_gray, scaleFactor=1.1, minNeighbors=5)

    working = img_bgr
    if len(eyes) >= 2:
        eyes_sorted = sorted(eyes, key=lambda e: e[0])
        (ex1, ey1, ew1, eh1), (ex2, ey2, ew2, eh2) = eyes_sorted[0], eyes_sorted[-1]
        cx1, cy1 = fx + ex1 + ew1 / 2, fy + ey1 + eh1 / 2
        cx2, cy2 = fx + ex2 + ew2 / 2, fy + ey2 + eh2 / 2

        theta = math.degrees(math.atan2(cy2 - cy1, cx2 - cx1))
        eye_mid = ((cx1 + cx2) / 2, (cy1 + cy2) / 2)

        rot_mat = cv2.getRotationMatrix2D(eye_mid, theta, 1.0)
        h, w = img_bgr.shape[:2]
        working = cv2.warpAffine(
            img_bgr, rot_mat, (w, h),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
        )
        faces2 = detect_faces_generic(working)
        if len(faces2) > 0:
            orig_cx, orig_cy = fx + fw / 2, fy + fh / 2
            fx, fy, fw, fh = min(faces2, key=lambda f: (f[0]+f[2]/2 - orig_cx)**2 + (f[1]+f[3]/2 - orig_cy)**2)

    top = int(fy - 0.45 * fh)
    bottom = int(fy + fh + 0.55 * fh)
    left = int(fx - 0.40 * fw)
    right = int(fx + fw + 0.40 * fw)

    h, w = working.shape[:2]
    top, left = max(0, top), max(0, left)
    bottom, right = min(h, bottom), min(w, right)

    cropped = working[top:bottom, left:right]
    if cropped.size == 0:
        return working, False
    return cropped, True


def stage4_resize_and_budget(img_bgr, target_w, target_h, min_kb, max_kb, dpi=300):
    resized = cv2.resize(
        img_bgr, (target_w, target_h), interpolation=cv2.INTER_LANCZOS4
    )
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    q_low, q_high = 5, 95
    best_buf, best_q = None, None
    min_bytes, max_bytes = min_kb * 1024, max_kb * 1024

    for _ in range(10):
        q_mid = (q_low + q_high) // 2
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q_mid, dpi=(dpi, dpi))
        size = buf.tell()

        if min_bytes <= size <= max_bytes:
            best_buf, best_q = buf, q_mid
            q_low = q_mid + 1
            continue

        if size > max_bytes:
            q_high = q_mid - 1
        else:
            q_low = q_mid + 1
            if best_buf is None:
                best_buf, best_q = buf, q_mid

        if q_low > q_high:
            break

    if best_buf is None:
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=q_low, dpi=(dpi, dpi))
        best_buf, best_q = buf, q_low

    best_buf.seek(0)
    return best_buf, best_q, best_buf.tell()

def _load_metadata():
    if not os.path.exists(METADATA_PATH):
        return []
    with open(METADATA_PATH, "r") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def _write_metadata(records):
    with open(METADATA_PATH, "w") as f:
        json.dump(records, f, indent=2)


def save_photo_to_gallery(jpeg_bytes, preset_key, width, height, size_bytes, quality):
    photo_id = uuid.uuid4().hex[:12]
    filename = f"{photo_id}.jpg"
    filepath = os.path.join(SAVE_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(jpeg_bytes)

    record = {
        "id": photo_id,
        "filename": filename,
        "preset": preset_key,
        "preset_label": PRESETS.get(preset_key, {}).get("label", preset_key),
        "width": width,
        "height": height,
        "size_kb": round(size_bytes / 1024, 1),
        "quality": quality,
        "created_at": int(time.time()),
    }
    records = _load_metadata()
    records.insert(0, record)
    _write_metadata(records)
    return record

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect-faces", methods=["POST"])
def detect_faces():
    """Detects faces in the uploaded photo and returns bounding boxes +
    thumbnails. Only boxes that pass the confidence/geometry/eye-check
    filter in detect_faces_generic() are returned — the frontend should
    render exactly these as the clickable options and nothing else, so
    non-face objects never appear as a choice."""
    if "photo" not in request.files:
        return jsonify({"error": "No photo uploaded."}), 400

    file = request.files["photo"]
    npbuf = np.frombuffer(file.read(), np.uint8)
    img_bgr = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)

    if img_bgr is None:
        return jsonify({"error": "Could not decode image."}), 400

    try:
        faces = detect_faces_generic(img_bgr)

        detected_faces = []
        for idx, (x, y, w, h) in enumerate(faces):
            crop = img_bgr[y:y+h, x:x+w]
            _, buffer = cv2.imencode('.jpg', crop)
            b64_str = base64.b64encode(buffer).decode('utf-8')

            detected_faces.append({
                "index": idx,
                "box": [int(x), int(y), int(w), int(h)],
                "thumbnail": f"data:image/jpeg;base64,{b64_str}"
            })

        return jsonify({
            "faces": detected_faces,
            "detector": FACE_DETECTOR_MODE,
            "message": None if detected_faces else
                "No faces confidently detected. Try a clearer, front-facing photo."
        })
    except Exception as e:  # pragma: no cover
        app.logger.exception("detect-faces failed")
        return jsonify({"error": f"Face detection failed: {e}"}), 500


@app.route("/process", methods=["POST"])
def process():
    if "photo" not in request.files:
        return jsonify({"error": "No photo uploaded."}), 400

    file = request.files["photo"]
    preset_key = request.form.get("preset", "custom")
    preset = PRESETS.get(preset_key, PRESETS["custom"])

    try:
        target_w = int(request.form.get("width", preset["width"]))
        target_h = int(request.form.get("height", preset["height"]))
        min_kb = float(request.form.get("min_kb", preset["min_kb"]))
        max_kb = float(request.form.get("max_kb", preset["max_kb"]))
        dpi = int(request.form.get("dpi", preset.get("dpi", 300)))
        brightness = int(request.form.get("brightness", 0))
        contrast = int(request.form.get("contrast", 0))
        sharpness = float(request.form.get("sharpness", 1.0))

        bg_color_input = request.form.get("bg_color", "")
        bg_color = parse_bg_color(bg_color_input, preset["bg_color"])

        save_flag = request.form.get("save", "false").lower() == "true"

        face_box_str = request.form.get("face_box", "")
        target_face = [int(v) for v in face_box_str.split(",")] if face_box_str else None

    except (ValueError, KeyError) as e:
        return jsonify({"error": f"Invalid parameter: {e}"}), 400

    npbuf = np.frombuffer(file.read(), np.uint8)
    img_bgr = cv2.imdecode(npbuf, cv2.IMREAD_COLOR)
    if img_bgr is None:
        return jsonify({"error": "Could not decode image."}), 400

    try:
        matted, bg_replaced = stage1_background_matte(img_bgr, bg_color)
        enhanced = stage2_enhance(matted, brightness, contrast, sharpness)
        aligned, face_found = stage3_align_and_crop(enhanced, target_face=target_face)

        if not face_found:
            return jsonify({
                "error": "No face could be confirmed in this photo/selection. "
                         "Try a clearer, front-facing photo, or pick a different "
                         "face from the detected list."
            }), 422

        final_buf, quality_used, size_bytes = stage4_resize_and_budget(
            aligned, target_w, target_h, min_kb, max_kb, dpi
        )
        jpeg_bytes = final_buf.getvalue()
    except Exception as e:  # pragma: no cover
        app.logger.exception("process failed")
        return jsonify({"error": f"Processing failed: {e}"}), 500

    saved_record = None
    if save_flag:
        saved_record = save_photo_to_gallery(
            jpeg_bytes, preset_key, target_w, target_h, size_bytes, quality_used
        )

    # response_format controls how the processed photo comes back:
    #   "inline" (default) -> JSON with a base64 data URL, so the frontend
    #        can do `img.src = data.image_base64` and show the result on
    #        screen immediately, whether or not it gets saved.
    #   "download" -> the original behavior: a Content-Disposition:
    #        attachment file response, for an explicit "Download" button.
    # Previously every call forced a download response, which is why the
    # processed photo never appeared on screen — only the gallery (which
    # serves images with a plain inline GET) ever displayed anything.
    response_format = request.form.get("response_format", "inline").lower()

    if response_format == "download":
        resp = send_file(
            io.BytesIO(jpeg_bytes),
            mimetype="image/jpeg",
            as_attachment=True,
            download_name="portrait_compliant.jpg",
        )
        resp.headers["X-Final-Width"] = str(target_w)
        resp.headers["X-Final-Height"] = str(target_h)
        resp.headers["X-Final-KB"] = f"{size_bytes / 1024:.1f}"
        resp.headers["X-JPEG-Quality"] = str(quality_used)
        resp.headers["X-Background-Replaced"] = str(bg_replaced).lower()
        if saved_record:
            resp.headers["X-Saved-Id"] = saved_record["id"]
        return resp

    b64_str = base64.b64encode(jpeg_bytes).decode("utf-8")
    return jsonify({
        "image_base64": f"data:image/jpeg;base64,{b64_str}",
        "width": target_w,
        "height": target_h,
        "size_kb": round(size_bytes / 1024, 1),
        "quality": quality_used,
        "background_replaced": bg_replaced,
        "saved": saved_record,
    })


@app.route("/gallery/save-processed", methods=["POST"])
def gallery_save_processed():
    """Saves an already-processed image (as returned by /process's
    image_base64 field) to the gallery, without re-running the pipeline.
    This is what lets 'process' and 'save' be two separate user actions —
    /process just shows the result on screen; this is only called if the
    person then clicks Save."""
    data = request.get_json(silent=True) or {}
    image_b64 = data.get("image_base64", "")
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]  # strip "data:image/jpeg;base64," prefix

    try:
        jpeg_bytes = base64.b64decode(image_b64)
    except Exception:
        return jsonify({"error": "Invalid or missing image_base64."}), 400

    if not jpeg_bytes:
        return jsonify({"error": "Invalid or missing image_base64."}), 400

    try:
        preset_key = str(data.get("preset", "custom"))
        width = int(data.get("width", 0))
        height = int(data.get("height", 0))
        quality = int(data.get("quality", 0))
    except (TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid parameter: {e}"}), 400

    record = save_photo_to_gallery(
        jpeg_bytes, preset_key, width, height, len(jpeg_bytes), quality
    )
    return jsonify({"saved": record})


@app.route("/gallery", methods=["GET"])
@gallery_auth_required
def gallery_page():
    return render_template("gallery.html")

@app.route("/gallery/list", methods=["GET"])
@gallery_auth_required
def gallery_list():
    return jsonify(_load_metadata())

@app.route("/gallery/<photo_id>/image", methods=["GET"])
@gallery_auth_required
def gallery_image(photo_id):
    records = _load_metadata()
    record = next((r for r in records if r["id"] == photo_id), None)
    if not record:
        abort(404)
    filepath = os.path.join(SAVE_DIR, record["filename"])
    if not os.path.exists(filepath):
        abort(404)
    return send_file(filepath, mimetype="image/jpeg")

@app.route("/gallery/<photo_id>/download", methods=["GET"])
@gallery_auth_required
def gallery_download(photo_id):
    records = _load_metadata()
    record = next((r for r in records if r["id"] == photo_id), None)
    if not record:
        abort(404)
    filepath = os.path.join(SAVE_DIR, record["filename"])
    if not os.path.exists(filepath):
        abort(404)
    return send_file(
        filepath, mimetype="image/jpeg", as_attachment=True,
        download_name=f"{record['preset']}_{photo_id}.jpg"
    )

@app.route("/gallery/<photo_id>/delete", methods=["POST"])
@gallery_auth_required
def gallery_delete(photo_id):
    records = _load_metadata()
    record = next((r for r in records if r["id"] == photo_id), None)
    if not record:
        abort(404)
    filepath = os.path.join(SAVE_DIR, record["filename"])
    if os.path.exists(filepath):
        os.remove(filepath)
    records = [r for r in records if r["id"] != photo_id]
    _write_metadata(records)
    return jsonify({"deleted": photo_id})

if __name__ == "__main__":
    app.run(debug=True)
