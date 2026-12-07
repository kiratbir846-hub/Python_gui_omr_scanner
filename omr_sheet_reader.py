#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
OMR Sheet Reader -> JSON + TXT
==============================
Complete, modular pipeline for scanned OMR answer sheets:

  1. Detect 6 solid black circular fiducials (corners of top / middle / bottom
     sections) plus the black timing bars on the left/right edges, estimate a
     homography and warp the sheet to a FIXED canvas (default 1000 x 2400).
  2. Red-channel dropout (cv2.split(img)[2]) so red/pink printed boxes and empty
     bubble outlines vanish; only black ink (filled bubbles, handwriting,
     serial number, barcode) survives Otsu thresholding.
  3. Read vertical digit bubble grids (digits 0-9 top-to-bottom) AND horizontal
     MCQ bubble grids (questions top-to-bottom, choices A/B/C/D left-to-right),
     automatically handling GUI templates where cols=30, rows=4 on vertical ROIs,
     and saving each question's serial number (1..150) -> choice (A/B/C/D).
  4. Decode barcodes/QR codes (pyzbar, OpenCV BarcodeDetector, plus a built-in
     pure-Python Code 128 decoder fallback).
  5. OCR (easyocr or paddleocr) for printed/handwritten boxes with hw_roi.
  6. Write a pipe-delimited TXT summary and an annotated debug image with green
     boxes (accepted) and red boxes (flagged errors). A JSON object is available
     when --json-output is supplied or printed to stdout.

INSTALL
-------
    py -3 -m pip install opencv-python numpy pyzbar
    py -3 -m pip install easyocr          # OCR backend 1 (default)
    # or: py -3 -m pip install paddleocr  # OCR backend 2; then use --ocr-backend paddleocr
    # OCR is OPTIONAL: use --ocr-backend none to skip it entirely.

USAGE
-----
    py -3 omr_sheet_reader.py ans/Code_Generated_Image.png ^
        --template omr_template_mcq1_2.json --target-size 1275 1650 ^
        --ocr-backend none --json-output omr_results.json --calibration
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
import warnings
from dataclasses import dataclass, field, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

try:
    from pyzbar.pyzbar import decode as pyzbar_decode
except Exception as exc:  # pyzbar can raise OSError when zbar DLL is missing
    pyzbar_decode = None
    PYZBAR_ERROR = str(exc)
else:
    PYZBAR_ERROR = ""


# ===========================================================================
# 0. CONFIGURATION - calibrated ROIs (x, y, w, h) for 1000x2400 warped sheet
# ===========================================================================

TARGET_SIZE = (1000, 2400)       # (width, height) fallback normalized page when no template specifies canvas
FILL_THRESHOLD = 0.25            # main fill-ratio threshold; configurable via CLI
PARTIAL_THRESHOLD = 0.14         # faint marks need this + a clear lead over runners-up
PARTIAL_DOMINANCE = 1.15         # best_ratio must beat 2nd-best by this factor
# Continuous ink-darkness score catches faint/partial pencil marks
# that binary thresholding can miss entirely.
PARTIAL_INK_MIN = 0.10           # minimum mean darkness (0=white, 1=black)
PARTIAL_INK_DOMINANCE = 1.15     # ink score must beat runner-up by this factor
PARTIAL_INK_GAP = 0.04           # ...or by this absolute amount
# How to treat a digit/question position with more than one filled bubble.
# "darkest" accepts the darkest one; "unique" flags the position for review.
MULTI_BUBBLE_MODE = "darkest"
MULTI_BUBBLE_CHOICES = ("darkest", "unique")
CELL_PAD = 0.08                  # sample inner 84% of each bubble cell (fallback)
DIGITS = "0123456789"

# Canonical (warped page) positions of the four extreme fiducials.
FIDUCIAL_LAYOUT = {
    "top_left":     (0.143, 0.123),
    "top_right":    (0.858, 0.123),
    "bottom_left":  (0.143, 0.878),
    "bottom_right": (0.858, 0.878),
}

# Expected positions of all six dots in the RAW scan (fractions of image size).
FIDUCIAL_SOURCE_LAYOUT = {
    "top_left":     (0.143, 0.130),
    "top_right":    (0.858, 0.130),
    "mid_left":     (0.143, 0.360),
    "mid_right":    (0.858, 0.360),
    "bottom_left":  (0.143, 0.878),
    "bottom_right": (0.858, 0.878),
}

# Default ROIs on the 1000x2400 warped canvas: (x, y, w, h).
DEFAULT_BARCODE_ROI = (490, 1540, 355, 510)

ALL_DIGITS: Set[int] = set(range(10))
HUNDREDS: Set[int] = {0, 1}


@dataclass
class FieldSpec:
    key: str
    name: str
    roi: Optional[Tuple[int, int, int, int]]          # OMR grid (x, y, w, h); None = no bubble grid
    cols: int                                          # physical X-axis columns in grid
    hw_roi: Optional[Tuple[int, int, int, int]] = None  # OCR / handwritten-entry ROI
    rows: int = 10                                     # physical Y-axis rows in grid
    valid_digits: Optional[List[Set[int]]] = None
    # None -> use the template-wide setting; bool -> whole field;
    # list[bool] -> one setting per item/question.
    multi_bubble_allowed: Optional[Any] = None
    is_printed: bool = False                           # True if this field is OCR-only printed text
    orientation: str = "vertical"                      # "vertical" (cols=items, rows=options) or "horizontal" (rows=questions, cols=options)
    choices: str = "0123456789"                        # option labels (e.g. "ABCD" or "0123456789")
    start_question: int = 1                            # starting serial number for MCQ blocks
    option_labels: Optional[Tuple[str, ...]] = None    # full option labels tuple
    fill_threshold: Optional[float] = None             # per-field fill threshold override (0..1)
    bubble_diameter_factor: Optional[float] = None     # per-field bubble diameter factor
    local_alignment: bool = True                       # enable local bubble center snapping
    digits_only: bool = True                           # OCR digit restriction
    item_prefix: str = "Q"                             # prefix for MCQ item keys
    field_type: str = "grid"                           # "grid", "mcq", "printed", "handwritten", "barcode"
    enabled: bool = True


@dataclass
class AlignmentConfig:
    mode: str = "auto"                                 # "auto", "anchors", "fiducials_6", "margin_squares", "none"
    anchors: Tuple[Tuple[float, float], ...] = ()
    search_radius: float = 48.0
    margin_mode: str = ""


@dataclass
class GradingConfig:
    enabled: bool = False
    marks_per_correct: float = 1.0
    negative_marking: bool = False
    negative_marks_per_wrong: float = 0.25
    multiple_mark_policy: str = "ZERO_MARKS"
    answer_key: Optional[Dict[str, str]] = None
    answer_keys: Optional[Dict[str, Dict[str, str]]] = None
    paper_code_key: str = ""


@dataclass
class TemplateConfig:
    """Normalized template configuration loaded from any supported JSON schema."""
    fields: List[FieldSpec]
    name: str = "OMR Template"
    barcode_roi: Optional[Tuple[int, int, int, int]] = None
    multi_bubble_mode: str = MULTI_BUBBLE_MODE
    canvas_size: Tuple[int, int] = TARGET_SIZE
    alignment: Optional[Any] = None
    color_dropout: str = "AUTO"                        # "AUTO" | "RED" | "BLUE" | "GREEN" | "NONE"
    local_grid_alignment: bool = True
    bubble_diameter_factor: Optional[float] = None
    grading: Optional[Any] = None
    answer_key: Optional[Dict[str, str]] = None
    answer_keys: Optional[Dict[str, Dict[str, str]]] = None
    paper_code_key: Optional[str] = None
    validation_rules: List[Dict[str, Any]] = field(default_factory=list)
    export_column_order: List[str] = field(default_factory=list)
    fiducial_margin_mode: Optional[str] = ""
    source_schema: str = "gui"


# Built-in fallback for the original 1000x2400 sheet. Used only when no
# --template is supplied; every real deployment should supply a designer JSON.
DEFAULT_FIELDS: List[FieldSpec] = [
    FieldSpec("printed_serial", "Serial No. (top-left printed)", None, 0,
              hw_roi=(8, 48, 175, 55), is_printed=True),
    FieldSpec("answer_book_code", "Answer Book Code No.",
              (160, 331, 316, 499), 6, hw_roi=(160, 247, 316, 80)),
    FieldSpec("subject_code", "Subject Code",
              (510, 331, 316, 499), 6, hw_roi=(510, 247, 316, 80)),
    FieldSpec("marks_examiner", "Total Marks (Examiner)",
              (270, 960, 158, 499), 3, hw_roi=(270, 880, 158, 77),
              valid_digits=[HUNDREDS, ALL_DIGITS, ALL_DIGITS]),
    FieldSpec("marks_checking_asst", "Total Marks (Checking Asst.)",
              (620, 960, 158, 499), 3, hw_roi=(620, 880, 158, 77),
              valid_digits=[HUNDREDS, ALL_DIGITS, ALL_DIGITS]),
    FieldSpec("examiner_id", "Examiner ID",
              (160, 1589, 264, 499), 5, hw_roi=(160, 1509, 264, 77)),
]


# ===========================================================================
# 1. GEOMETRY: fiducial detection, timing bars, homography, deskew/crop
# ===========================================================================

def order_points(pts: np.ndarray) -> np.ndarray:
    """Return 4 points ordered [top-left, top-right, bottom-right, bottom-left]."""
    pts = np.asarray(pts, dtype="float32")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([pts[np.argmin(s)], pts[np.argmin(diff)],
                     pts[np.argmax(s)], pts[np.argmax(diff)]], dtype="float32")


def _normalize_points(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize points (centroid at origin, mean distance sqrt(2)) for stable DLT."""
    pts = np.asarray(pts, dtype=np.float64)
    centroid = pts.mean(axis=0)
    mean_dist = np.linalg.norm(pts - centroid, axis=1).mean()
    scale = np.sqrt(2.0) / max(mean_dist, 1e-6)
    T = np.array([[scale, 0.0, -scale * centroid[0]],
                  [0.0, scale, -scale * centroid[1]],
                  [0.0, 0.0, 1.0]])
    homogeneous = np.hstack([pts, np.ones((len(pts), 1))])
    return (T @ homogeneous.T).T[:, :2], T


def estimate_homography(src_pts: Sequence, dst_pts: Sequence) -> np.ndarray:
    """Least-squares homography (DLT + SVD) from N >= 4 point correspondences."""
    if len(src_pts) < 4 or len(src_pts) != len(dst_pts):
        raise ValueError("Need at least 4 matching source/destination points")
    src_n, T = _normalize_points(np.asarray(src_pts))
    dst_n, U = _normalize_points(np.asarray(dst_pts))

    A = np.zeros((2 * len(src_n), 9), dtype=np.float64)
    for i, ((x, y), (u, v)) in enumerate(zip(src_n, dst_n)):
        A[2 * i] = [x, y, 1, 0, 0, 0, -u * x, -u * y, -u]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -v * x, -v * y, -v]

    _, _, Vt = np.linalg.svd(A)
    Hn = Vt[-1].reshape(3, 3)
    H = np.linalg.inv(U) @ Hn @ T
    return H / H[2, 2]


def detect_fiducials(gray: np.ndarray) -> List[Dict[str, Any]]:
    """Find solid black circular dots by area + circularity + squareness."""
    h, w = gray.shape
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, bw = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_area, max_area = 0.00015 * h * w, 0.006 * h * w
    candidates: List[Dict[str, Any]] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (min_area <= area <= max_area):
            continue
        x, y, bw_, bh_ = cv2.boundingRect(contour)
        aspect = bw_ / max(bh_, 1)
        if not (0.70 <= aspect <= 1.30):          # rejects thin timing bars
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / (perimeter * perimeter) if perimeter else 0
        if circularity < 0.62:                    # rejects rectangles/barcode bars
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius < 4:
            continue
        candidates.append({"center": (float(cx), float(cy)),
                           "radius": float(radius), "area": float(area)})

    candidates.sort(key=lambda d: -d["area"])
    kept: List[Dict[str, Any]] = []
    for cand in candidates:
        if all(np.hypot(cand["center"][0] - k["center"][0],
                        cand["center"][1] - k["center"][1])
               > max(cand["radius"], k["radius"]) * 1.5 for k in kept):
            kept.append(cand)
    return kept


def map_fiducials(candidates: List[Dict[str, Any]],
                  image_shape: Tuple[int, int]) -> Dict[str, Dict[str, Any]]:
    """Assign detected circles to the 6 known fiducial slots by expected position."""
    h, w = image_shape[:2]
    if not candidates:
        return {}

    used: Set[int] = set()
    mapping: Dict[str, Dict[str, Any]] = {}
    order = ("top_left", "top_right", "bottom_left", "bottom_right",
             "mid_left", "mid_right")
    for key in order:
        fx, fy = FIDUCIAL_SOURCE_LAYOUT[key]
        ex_x, ex_y = fx * w, fy * h
        tol_x, tol_y = 0.07 * w, 0.06 * h
        best_idx, best_score = -1, float("inf")
        for i, dot in enumerate(candidates):
            if i in used:
                continue
            cx, cy = dot["center"]
            dx, dy = abs(cx - ex_x), abs(cy - ex_y)
            if dx > tol_x or dy > tol_y:
                continue
            score = (dx / tol_x) ** 2 + (dy / tol_y) ** 2
            if score < best_score:
                best_idx, best_score = i, score
        if best_idx >= 0 and best_score <= 1.0:
            mapping[key] = candidates[best_idx]
            used.add(best_idx)
    return mapping


def refine_fiducials_from_expected(gray: np.ndarray,
                                   mapping: Dict[str, Dict[str, Any]]
                                   ) -> Dict[str, Dict[str, Any]]:
    """Recover dots that Otsu/contour filtering missed."""
    h, w = gray.shape
    for key, (fx, fy) in FIDUCIAL_SOURCE_LAYOUT.items():
        if key in mapping:
            continue
        ex, ey = int(round(fx * w)), int(round(fy * h))
        radius = max(22, int(0.025 * min(h, w)))
        x1, y1 = max(0, ex - radius), max(0, ey - radius)
        x2, y2 = min(w, ex + radius), min(h, ey + radius)
        window = gray[y1:y2, x1:x2]
        if window.size == 0:
            continue
        _, bw = cv2.threshold(window, 150, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best: Optional[Dict[str, Any]] = None
        for contour in contours:
            area = cv2.contourArea(contour)
            if not (180 <= area <= 2500):
                continue
            moments = cv2.moments(contour)
            if moments["m00"] <= 0:
                continue
            cx = moments["m10"] / moments["m00"] + x1
            cy = moments["m01"] / moments["m00"] + y1
            if abs(cx - ex) > radius * 0.8 or abs(cy - ey) > radius * 0.8:
                continue
            bx, by, bw_, bh_ = cv2.boundingRect(contour)
            if not (0.60 <= bw_ / max(bh_, 1) <= 1.60):
                continue
            if best is None or area > best["area"]:
                best = {"center": (float(cx), float(cy)),
                        "radius": float(max(bw_, bh_) / 2.0), "area": float(area)}
        if best is not None:
            mapping[key] = best
    return mapping


def detect_timing_bars(gray: np.ndarray) -> List[Dict[str, Any]]:
    """Detect the thin black timing bars along the left and right page edges."""
    h, w = gray.shape
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    bars: List[Dict[str, Any]] = []
    for contour in contours:
        x, y, bw_, bh_ = cv2.boundingRect(contour)
        cx = x + bw_ / 2.0
        if bh_ < 0.03 * h or bw_ > max(8, 0.012 * w) or bh_ / max(bw_, 1) < 4:
            continue
        if cx < 0.20 * w:
            side = "left"
        elif cx > 0.80 * w:
            side = "right"
        else:
            continue
        bars.append({"side": side, "center": (float(cx), float(y + bh_ / 2.0)),
                     "bbox": (int(x), int(y), int(bw_), int(bh_))})
    return bars


def _align_from_template_anchors(
    gray: np.ndarray,
    tw: int,
    th: int,
    alignment_cfg: Any,
    debug: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """Locate template-defined fiducial anchors and compute homography -> (tw, th)."""
    if isinstance(alignment_cfg, AlignmentConfig):
        anchors_raw = [{"x": p[0], "y": p[1]} for p in alignment_cfg.anchors]
        base_rad = float(alignment_cfg.search_radius or 48.0)
    else:
        anchors_raw = (alignment_cfg or {}).get("anchors") or []
        base_rad = float((alignment_cfg or {}).get("search_radius",
                         (alignment_cfg or {}).get("searchRadius", 48.0)) or 48.0)
    if len(anchors_raw) < 4:
        return None
    h, w = gray.shape
    sx, sy = w / float(tw), h / float(th)
    search_r = max(36, int(round(max(base_rad * max(sx, sy), 0.055 * min(w, h)))))

    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    src_pts: List[Tuple[float, float]] = []
    dst_pts: List[Tuple[float, float]] = []

    for anchor in anchors_raw:
        if isinstance(anchor, dict):
            ax = float(anchor["x"])
            ay = float(anchor["y"])
            exp_w = float(anchor.get("expectedWidth", 0.0) or 0.0) * sx
            exp_h = float(anchor.get("expectedHeight", 0.0) or 0.0) * sy
        else:
            ax, ay = float(anchor[0]), float(anchor[1])
            exp_w = exp_h = 0.0
        ex, ey = ax * sx, ay * sy
        x1 = max(0, int(round(ex - search_r)))
        y1 = max(0, int(round(ey - search_r)))
        x2 = min(w, int(round(ex + search_r)))
        y2 = min(h, int(round(ey + search_r)))
        win = blurred[y1:y2, x1:x2]
        if win.size == 0:
            continue

        _, bw = cv2.threshold(win, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_area = max(36.0, 0.00008 * w * h)
        max_area = 0.015 * w * h

        best_cand: Optional[Tuple[float, Tuple[float, float]]] = None
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if not (min_area <= area <= max_area):
                continue
            bx, by, bw_, bh_ = cv2.boundingRect(cnt)
            if bw_ < 5 or bh_ < 5:
                continue
            aspect = bw_ / float(bh_)
            if not (0.55 <= aspect <= 1.80):
                continue
            extent = area / float(bw_ * bh_)
            if extent < 0.60:
                continue
            if exp_w > 4 and exp_h > 4:
                if not (0.45 * exp_w <= bw_ <= 1.9 * exp_w and 0.45 * exp_h <= bh_ <= 1.9 * exp_h):
                    continue
            moments = cv2.moments(cnt)
            if moments["m00"] <= 0:
                continue
            cx = moments["m10"] / moments["m00"] + x1
            cy = moments["m01"] / moments["m00"] + y1
            dist = float(np.hypot(cx - ex, cy - ey))
            if dist > search_r * 0.95:
                continue
            score = dist - 0.12 * np.sqrt(area) - 10.0 * extent
            if best_cand is None or score < best_cand[0]:
                best_cand = (score, (float(cx), float(cy)))

        if best_cand is not None:
            cx, cy = best_cand[1]
            src_pts.append((cx, cy))
            dst_pts.append((ax, ay))
            if debug is not None:
                cv2.circle(debug, (int(round(cx)), int(round(cy))), 12, (0, 255, 255), 3)

    if len(src_pts) < 4:
        return None

    src_arr = np.float32(src_pts)
    dst_arr = np.float32(dst_pts)
    if len(src_pts) == 4:
        H = cv2.getPerspectiveTransform(src_arr, dst_arr)
    else:
        H, _ = cv2.findHomography(src_arr, dst_arr, cv2.RANSAC, 5.0)
        if H is None:
            H = estimate_homography(src_pts, dst_pts)

    projected = cv2.perspectiveTransform(src_arr.reshape(-1, 1, 2), H).reshape(-1, 2)
    reproj_err = float(np.mean(np.linalg.norm(projected - dst_arr, axis=1)))
    if reproj_err > max(20.0, 0.015 * max(tw, th)):
        return None

    return H, {
        "method": f"{len(src_pts)}-anchor template homography",
        "fiducials_detected": len(src_pts),
        "fiducials_used": len(src_pts),
        "fiducial_centers": [[round(p[0], 1), round(p[1], 1)] for p in src_pts],
        "reprojection_error_px": round(reproj_err, 3),
    }


def _align_margin_squares(
    gray: np.ndarray,
    tw: int,
    th: int,
    debug: Optional[np.ndarray] = None,
) -> Optional[Tuple[np.ndarray, Dict[str, Any]]]:
    """Detect 4 corner dark registration squares and warp them to page corners."""
    h, w = gray.shape
    _, binary = cv2.threshold(gray, 115, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_side = min(w, h) * 0.020
    max_side = min(w, h) * 0.065
    candidates: List[Tuple[float, float, float]] = []
    for cnt in contours:
        x, y, cw, ch = cv2.boundingRect(cnt)
        if not (min_side <= cw <= max_side and min_side <= ch <= max_side):
            continue
        aspect = cw / float(max(ch, 1))
        area = float(cv2.contourArea(cnt))
        extent = area / float(max(cw * ch, 1))
        if 0.72 <= aspect <= 1.35 and extent >= 0.78:
            candidates.append((x + cw / 2.0, y + ch / 2.0, area))
    if len(candidates) < 4:
        return None

    pts = np.array([(c[0], c[1]) for c in candidates], dtype=np.float32)
    areas = np.array([c[2] for c in candidates], dtype=np.float32)
    cx_img, cy_img = w / 2.0, h / 2.0

    def _pick(mask: np.ndarray, score_fn: Any) -> Optional[np.ndarray]:
        idxs = np.where(mask)[0]
        if len(idxs) == 0:
            return None
        best_i = max(idxs, key=lambda i: (score_fn(i), areas[i]))
        return pts[best_i]

    tl = _pick((pts[:, 0] < cx_img) & (pts[:, 1] < cy_img), lambda i: -(pts[i, 0] + pts[i, 1]))
    tr = _pick((pts[:, 0] >= cx_img) & (pts[:, 1] < cy_img), lambda i: pts[i, 0] - pts[i, 1])
    br = _pick((pts[:, 0] >= cx_img) & (pts[:, 1] >= cy_img), lambda i: pts[i, 0] + pts[i, 1])
    bl = _pick((pts[:, 0] < cx_img) & (pts[:, 1] >= cy_img), lambda i: pts[i, 1] - pts[i, 0])
    if any(p is None for p in (tl, tr, br, bl)):
        return None

    src = np.array([tl, tr, br, bl], dtype=np.float32)
    dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype=np.float32)
    if debug is not None:
        for p in src:
            cv2.circle(debug, (int(round(p[0])), int(round(p[1]))), 14, (0, 255, 255), 3)
    H = cv2.getPerspectiveTransform(src, dst)
    return H, {
        "method": "4-corner margin squares homography",
        "fiducials_detected": len(candidates),
        "fiducials_used": 4,
        "fiducial_centers": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in src],
    }


def _estimate_slight_skew(gray: np.ndarray) -> float:
    """Estimate minor rotational skew (in degrees) from long horizontal/vertical lines."""
    h, w = gray.shape
    scale = min(1.0, 1200.0 / float(max(h, w)))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))))
    edges = cv2.Canny(small, 60, 180)
    min_len = int(0.18 * min(small.shape[:2]))
    lines = cv2.HoughLinesP(edges, 1, np.pi / 720.0, threshold=80,
                            minLineLength=max(40, min_len), maxLineGap=15)
    if lines is None:
        return 0.0
    angles: List[float] = []
    for line in lines:
        coords = np.asarray(line).reshape(-1)
        if coords.size < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in coords[:4]]
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy)
        if length < 40:
            continue
        ang = float(np.degrees(np.arctan2(dy, dx)))
        # Fold near-horizontal and near-vertical lines to [-45, 45]
        while ang <= -45.0:
            ang += 90.0
        while ang > 45.0:
            ang -= 90.0
        if abs(ang) <= 8.0:
            angles.append(ang)
    if len(angles) < 4:
        return 0.0
    med = float(np.median(angles))
    return med if 0.18 <= abs(med) <= 8.0 else 0.0


def align_sheet(image: np.ndarray, target_size: Tuple[int, int],
                debug: Optional[np.ndarray] = None,
                template_config: Optional[TemplateConfig] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Deskew + perspective-correct + crop to a fixed-size normalized canvas."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    tw, th = target_size

    # 1. Template-defined anchor alignment (works for any sheet with anchors)
    if template_config and template_config.alignment:
        align_cfg = template_config.alignment
        if isinstance(align_cfg, AlignmentConfig):
            mode = str(align_cfg.mode or "").upper()
            has_anchors = len(align_cfg.anchors) >= 4
            margin_mode = align_cfg.margin_mode
        else:
            mode = str(align_cfg.get("mode", "")).upper()
            has_anchors = len(align_cfg.get("anchors") or []) >= 4
            margin_mode = str(align_cfg.get("margin_mode", ""))
        if has_anchors and mode in ("ANCHORS", "FIDUCIALS", "AUTO", ""):
            res = _align_from_template_anchors(gray, tw, th, align_cfg, debug=debug)
            if res is not None:
                H, meta = res
                warped = cv2.warpPerspective(image, H, (tw, th), flags=cv2.INTER_CUBIC,
                                             borderMode=cv2.BORDER_REPLICATE)
                meta.update({
                    "timing_bars_detected": 0,
                    "target_size": [tw, th],
                    "homography": [[round(float(v), 6) for v in row] for row in H],
                })
                return warped, meta
        if margin_mode == "inner_printed_squares" or mode == "MARGIN_SQUARES":
            res = _align_margin_squares(gray, tw, th, debug=debug)
            if res is not None:
                H, meta = res
                warped = cv2.warpPerspective(image, H, (tw, th), flags=cv2.INTER_CUBIC,
                                             borderMode=cv2.BORDER_REPLICATE)
                meta.update({
                    "timing_bars_detected": 0,
                    "target_size": [tw, th],
                    "homography": [[round(float(v), 6) for v in row] for row in H],
                })
                return warped, meta

    # 2. Inner printed margin squares (legacy attribute check)
    if template_config and getattr(template_config, "fiducial_margin_mode", "") == "inner_printed_squares":
        res = _align_margin_squares(gray, tw, th, debug=debug)
        if res is not None:
            H, meta = res
            warped = cv2.warpPerspective(image, H, (tw, th), flags=cv2.INTER_CUBIC,
                                         borderMode=cv2.BORDER_REPLICATE)
            meta.update({
                "timing_bars_detected": 0,
                "target_size": [tw, th],
                "homography": [[round(float(v), 6) for v in row] for row in H],
            })
            return warped, meta

    # 3. Classic 6-dot circular fiducials
    dots = detect_fiducials(gray)
    fid_map = map_fiducials(dots, gray.shape)
    fid_map = refine_fiducials_from_expected(gray, fid_map)
    bars = detect_timing_bars(gray)
    if debug is not None:
        for d in dots:
            cv2.circle(debug, tuple(int(v) for v in d["center"]),
                       max(3, int(d["radius"])), (255, 255, 0), 2)
        for b in bars:
            cv2.rectangle(debug, b["bbox"], (255, 0, 255), 1)

    pairs: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    corner_keys = ("top_left", "top_right", "bottom_right", "bottom_left")
    H0: Optional[np.ndarray] = None

    if all(key in fid_map for key in corner_keys):
        src = np.float32([fid_map[k]["center"] for k in corner_keys])
        dst = np.float32([[FIDUCIAL_LAYOUT[k][0] * tw, FIDUCIAL_LAYOUT[k][1] * th]
                          for k in corner_keys])
        H0 = cv2.getPerspectiveTransform(src, dst)
        pairs.extend(zip([fid_map[k]["center"] for k in corner_keys],
                         [(float(p[0]), float(p[1])) for p in dst]))

        for key in ("mid_left", "mid_right"):
            if key in fid_map:
                cx, cy = fid_map[key]["center"]
                mapped = cv2.perspectiveTransform(
                    np.float32([[[cx, cy]]]), H0)[0][0]
                pairs.append(((cx, cy), (float(mapped[0]), float(mapped[1]))))

    if len(pairs) >= 4:
        method = f"{len(pairs)}-fiducial homography (corners + derived mid dots)"
        H = estimate_homography([p[0] for p in pairs], [p[1] for p in pairs]) if len(pairs) > 4 else H0
        skew_deg = 0.0
    else:
        # 4. Smart deskew + proportional/canvas scaling fallback
        h, w = gray.shape
        skew_deg = _estimate_slight_skew(gray)
        if abs(skew_deg) > 0:
            rot_M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_deg, 1.0)
            image = cv2.warpAffine(image, rot_M, (w, h), flags=cv2.INTER_CUBIC,
                                   borderMode=cv2.BORDER_REPLICATE)
            method = f"deskewed ({skew_deg:+.2f} deg) + canvas fit"
        else:
            method = "canvas fit (no fiducials required/matched)"
        src = order_points(np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]))
        dst = np.array([[0, 0], [tw - 1, 0], [tw - 1, th - 1], [0, th - 1]], dtype="float32")
        H = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(image, H, (tw, th), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    info = {
        "method": method,
        "fiducials_detected": len(dots),
        "fiducials_used": len(pairs),
        "fiducial_centers": [[round(v, 1) for v in d["center"]] for d in dots],
        "timing_bars_detected": len(bars),
        "skew_angle_deg": round(skew_deg, 3),
        "target_size": [tw, th],
        "homography": [[round(float(v), 6) for v in row] for row in H],
    }
    return warped, info


# ===========================================================================
# 2. COLOR DROPOUT: isolate black ink with the RED channel
# ===========================================================================

def _has_colored_grid(warped: np.ndarray, roi: Optional[Tuple[int, int, int, int]] = None) -> bool:
    """Return True if the sheet/ROI uses red/pink dropout printing rather than black outlines."""
    if warped.ndim < 3 or warped.shape[2] < 3:
        return False
    patch = warped
    if roi is not None:
        x, y, w, h = roi
        ih, iw = warped.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(iw, x + w), min(ih, y + h)
        if x2 > x1 and y2 > y1:
            patch = warped[y1:y2, x1:x2]
    if patch.size == 0:
        return False
    red = patch[:, :, 2].astype(np.int16)
    green = patch[:, :, 1].astype(np.int16)
    pink = np.clip(red - green, 0, 255)
    return float(np.percentile(pink, 98)) > 30.0


def _select_dropout_channel(warped: np.ndarray, color_dropout: str = "AUTO") -> Tuple[np.ndarray, str]:
    """Select the optimal channel for ink isolation ('RED', 'BLUE', 'GREEN', or 'NONE')."""
    if warped.ndim < 3 or warped.shape[2] < 3:
        return warped if warped.ndim == 2 else warped[:, :, 0], "NONE"
    mode = str(color_dropout or "AUTO").strip().upper()
    if mode == "RED":
        return warped[:, :, 2], "RED"
    if mode == "BLUE":
        return warped[:, :, 0], "BLUE"
    if mode == "GREEN":
        return warped[:, :, 1], "GREEN"
    if mode == "NONE":
        return cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), "NONE"
    # AUTO: inspect R-G and B-G colour ink dominance
    blue = warped[:, :, 0].astype(np.int16)
    green = warped[:, :, 1].astype(np.int16)
    red = warped[:, :, 2].astype(np.int16)
    if float(np.percentile(np.clip(red - green, 0, 255), 98)) > 30.0:
        return warped[:, :, 2], "RED"
    if float(np.percentile(np.clip(blue - green, 0, 255), 98)) > 35.0:
        return warped[:, :, 0], "BLUE"
    return cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY), "NONE"


def _normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven scanner shadows/creases using fast background division."""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return gray
    # Estimate paper background on 4x downsampled image for speed & shadow immunity
    sw, sh = max(8, w // 4), max(8, h // 4)
    small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
    k = max(13, int(round(min(sw, sh) * 0.045)) | 1)
    k = min(k, 45)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (k | 1, k | 1), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    norm = (gray.astype(np.float32) * 255.0) / np.maximum(bg, 40.0)
    return np.clip(norm, 0, 255).astype(np.uint8)


def isolate_black_ink(warped: np.ndarray, color_dropout: str = "AUTO") -> np.ndarray:
    """
    Isolate filled dark ink with illumination normalization and automatic color dropout.
    On red/pink or blue sheets, dropout channel makes printed lines/empty outlines
    vanish. On black-printed sheets, illumination-normalized grayscale is used.
    """
    src, active_mode = _select_dropout_channel(warped, color_dropout)
    norm = _normalize_illumination(src)
    blurred = cv2.GaussianBlur(norm, (5, 5), 0)
    _, otsu = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if active_mode == "NONE":
        # Preserve faint marks on black-printed sheets without eroding small strokes
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    return cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel)


# ===========================================================================
# 3. OMR BUBBLE GRID READER (vertical digit grids & horizontal MCQ grids)
# ===========================================================================

@dataclass
class ColumnRead:
    digit: Optional[str]                 # accepted digit/choice (None if flagged)
    candidate_digit: str                 # densest bubble even when flagged
    fill_ratio: float
    status: str
    ratios: List[float]
    boxes: List[Optional[Tuple[int, int, int, int]]]
    ink_score: float = 0.0
    ink_scores: Optional[List[float]] = None
    confidence: float = 1.0


def _refine_grid_x_bounds(warped: np.ndarray, roi: Tuple[int, int, int, int],
                          cols: int) -> Tuple[int, int]:
    """
    Snap the horizontal left/right bounds of a bubble grid using the printed
    red/pink vertical border lines (visible in the GREEN channel) so columns
    never drift off-center even if a scan is slightly stretched.
    """
    x, y, w, h = roi
    if not _has_colored_grid(warped, roi):
        return x, x + w
    img_h, img_w = warped.shape[:2]
    margin = 24
    sx1 = max(0, x - margin)
    sx2 = min(img_w, x + w + margin)
    sy1 = max(0, y)
    sy2 = min(img_h, y + h)
    if sx2 <= sx1 or sy2 <= sy1:
        return x, x + w

    green = warped[sy1:sy2, sx1:sx2, 1].astype(np.float32)
    red = warped[sy1:sy2, sx1:sx2, 2].astype(np.float32)
    pink_ink = np.clip(red - green, 0, 255)
    if float(np.percentile(pink_ink, 95)) < 25.0:
        return x, x + w

    line_strength = np.percentile(pink_ink, 75, axis=0)
    smooth = np.convolve(line_strength, np.ones(3) / 3.0, mode="same")

    l_start = max(0, (x - sx1) - 20)
    l_end = min(len(smooth), (x - sx1) + 20)
    snapped_x1 = (sx1 + l_start + int(np.argmax(smooth[l_start:l_end]))
                  if l_end > l_start else x)

    r_start = max(0, (x + w - sx1) - 20)
    r_end = min(len(smooth), (x + w - sx1) + 20)
    snapped_x2 = (sx1 + r_start + int(np.argmax(smooth[r_start:r_end]))
                  if r_end > r_start else (x + w))

    refined_w = snapped_x2 - snapped_x1
    if 0.92 * w <= refined_w <= 1.08 * w:
        return snapped_x1, snapped_x2
    return x, x + w


def _find_column_centers(warped: np.ndarray, x: int, y: int, w: int, h: int,
                         cols: int) -> List[Tuple[float, float]]:
    """
    Determine exact (x_left, x_right) span for each column using the printed
    vertical column dividers inside the grid, falling back to uniform division.
    """
    cell_w = w / float(cols)
    default_spans = [(x + c * cell_w, x + (c + 1) * cell_w) for c in range(cols)]
    img_h, img_w = warped.shape[:2]
    if x < 0 or y < 0 or x + w > img_w or y + h > img_h or cols <= 1:
        return default_spans
    if not _has_colored_grid(warped, (x, y, w, h)):
        return default_spans

    green = warped[y:y + h, x:x + w, 1].astype(np.float32)
    red = warped[y:y + h, x:x + w, 2].astype(np.float32)
    pink_ink = np.clip(red - green, 0, 255)
    divider_profile = np.percentile(pink_ink, 75, axis=0)
    smooth = np.convolve(divider_profile, np.ones(3) / 3.0, mode="same")

    edges: List[float] = [float(x)]
    for c in range(1, cols):
        expected = c * cell_w
        lo = max(1, int(round(expected - cell_w * 0.22)))
        hi = min(w - 1, int(round(expected + cell_w * 0.22)))
        if hi > lo and np.max(smooth[lo:hi]) > max(20.0, np.median(smooth) * 1.25):
            peak = lo + int(np.argmax(smooth[lo:hi]))
            edges.append(float(x + peak))
        else:
            edges.append(float(x + expected))
    edges.append(float(x + w))

    spans = [(edges[c], edges[c + 1]) for c in range(cols)]
    if any((xr - xl) < 0.72 * cell_w or (xr - xl) > 1.28 * cell_w for xl, xr in spans):
        return default_spans
    return spans


def _align_black_bubble_grid(
    gray: np.ndarray,
    x: int, y: int, w: int, h: int,
    rows: int, cols: int,
) -> Tuple[List[float], List[float], float, Dict[Tuple[int, int], Tuple[float, float]]]:
    """
    Detect actual printed bubble circles (empty rings + filled marks) inside a
    black-printed ROI and snap column/row centers to the physical bubble lattice.
    Returns (col_centers, row_centers, bubble_radius, per_cell_centers).
    """
    cell_w = w / float(max(cols, 1))
    cell_h = h / float(max(rows, 1))
    col_centers = [x + (c + 0.5) * cell_w for c in range(cols)]
    row_centers = [y + (r + 0.5) * cell_h for r in range(rows)]
    est_r = 0.35 * min(cell_w, cell_h)

    ih, iw = gray.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(iw, x + w), min(ih, y + h)
    if x2 - x1 < 8 or y2 - y1 < 8 or rows <= 0 or cols <= 0:
        return col_centers, row_centers, est_r, {}

    patch = gray[y1:y2, x1:x2]
    blur = cv2.GaussianBlur(patch, (3, 3), 0)
    block = max(11, int(round(min(cell_w, cell_h) * 0.8)) | 1)
    bw = cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, block, 8)
    contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    min_d = max(6.0, 0.28 * min(cell_w, cell_h))
    max_d = max(min_d + 4.0, 0.94 * min(cell_w, cell_h))
    detected: List[Tuple[float, float, float]] = []

    for cnt in contours:
        bx, by, bw_, bh_ = cv2.boundingRect(cnt)
        if not (min_d <= bw_ <= max_d and min_d <= bh_ <= max_d):
            continue
        aspect = bw_ / float(max(bh_, 1))
        if not (0.72 <= aspect <= 1.38):
            continue
        hull = cv2.convexHull(cnt)
        area = float(cv2.contourArea(hull))
        peri = float(cv2.arcLength(hull, True))
        circ = (4.0 * np.pi * area / (peri * peri)) if peri > 0 else 0.0
        if circ < 0.62:
            continue
        # Center of bounding box / enclosing circle is stable for both rings and filled circles
        cx = x1 + bx + bw_ / 2.0
        cy = y1 + by + bh_ / 2.0
        r = (bw_ + bh_) / 4.0
        detected.append((cx, cy, r))

    # Deduplicate overlapping inner/outer ring contours (keep largest radius per center)
    detected.sort(key=lambda d: -d[2])
    unique: List[Tuple[float, float, float]] = []
    min_sep = max(4.0, 0.45 * min(cell_w, cell_h))
    for cx, cy, r in detected:
        if all(np.hypot(cx - ux, cy - uy) >= min_sep for ux, uy, _ in unique):
            unique.append((cx, cy, r))

    if len(unique) < max(3, min(rows * cols, 4)):
        return col_centers, row_centers, est_r, {}

    med_r = float(np.median([u[2] for u in unique]))
    # Keep only bubbles near median radius so stray text digits are excluded
    filtered = [(cx, cy, r) for (cx, cy, r) in unique if 0.68 * med_r <= r <= 1.38 * med_r]
    if len(filtered) >= max(3, min(rows * cols, 4)):
        unique = filtered
        med_r = float(np.median([u[2] for u in unique]))

    # Snap each column center and row center from matched bubbles
    col_buckets: List[List[float]] = [[] for _ in range(cols)]
    row_buckets: List[List[float]] = [[] for _ in range(rows)]
    cell_map: Dict[Tuple[int, int], Tuple[float, float]] = {}

    for cx, cy, _r in unique:
        c_idx = int(round((cx - x) / cell_w - 0.5))
        r_idx = int(round((cy - y) / cell_h - 0.5))
        if 0 <= c_idx < cols and abs(cx - col_centers[c_idx]) <= 0.40 * cell_w:
            col_buckets[c_idx].append(cx)
        if 0 <= r_idx < rows and abs(cy - row_centers[r_idx]) <= 0.40 * cell_h:
            row_buckets[r_idx].append(cy)
        if (0 <= c_idx < cols and 0 <= r_idx < rows and
                abs(cx - col_centers[c_idx]) <= 0.32 * cell_w and
                abs(cy - row_centers[r_idx]) <= 0.32 * cell_h):
            cell_map[(r_idx, c_idx)] = (cx, cy)

    # Regularized center refinement (fit linear lattice if >= 2 tracks have data, else median)
    def _fit_axis(buckets: List[List[float]], nominal: List[float], count: int, step: float) -> List[float]:
        if count <= 1:
            if buckets and buckets[0]:
                med = float(np.median(buckets[0]))
                if abs(med - nominal[0]) <= 0.30 * step:
                    return [med]
            return nominal
        pts_idx = []
        pts_val = []
        for idx, b in enumerate(buckets):
            if b:
                med = float(np.median(b))
                if abs(med - nominal[idx]) <= 0.35 * step:
                    pts_idx.append(float(idx))
                    pts_val.append(med)
        if len(pts_idx) >= max(2, count // 2):
            slope, intercept = np.polyfit(np.array(pts_idx), np.array(pts_val), 1)
            if 0.85 * step <= slope <= 1.15 * step:
                fitted = [float(intercept + slope * i) for i in range(count)]
                # Blend bucket medians gently when plenty of samples support a slot
                out = []
                for i in range(count):
                    if len(buckets[i]) >= 3:
                        med = float(np.median(buckets[i]))
                        if abs(med - fitted[i]) <= 0.15 * step:
                            out.append(0.5 * med + 0.5 * fitted[i])
                            continue
                    out.append(fitted[i])
                return out
        return nominal

    snapped_cols = _fit_axis(col_buckets, col_centers, cols, cell_w)
    snapped_rows = _fit_axis(row_buckets, row_centers, rows, cell_h)
    return snapped_cols, snapped_rows, med_r, cell_map


def _find_row_centers(binary: np.ndarray, warped: Optional[np.ndarray],
                      x: int, y: int, w: int, h: int,
                      rows: int, cols: int) -> List[Tuple[float, float]]:
    """
    Snap the vertical row spans of a bubble grid to the actual filled bubbles.
    Falls back to a uniform split when there is not enough ink evidence.
    """
    cell_h = h / float(rows)
    uniform = [(y + r * cell_h, y + (r + 1) * cell_h) for r in range(rows)]
    if (warped is None or rows <= 1 or cols <= 0 or w <= 0 or h <= 0 or
            x < 0 or y < 0 or x + w > binary.shape[1] or y + h > binary.shape[0]):
        return uniform

    roi = binary[y:y + h, x:x + w]
    count, _labels, stats, centres = cv2.connectedComponentsWithStats(roi, 8)
    cell_w = w / float(cols)
    min_area = max(80.0, 0.18 * cell_w * cell_h)
    ys: List[float] = []
    for i in range(1, count):
        area = float(stats[i, cv2.CC_STAT_AREA])
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        if area < min_area or bw > 2.2 * cell_w or bh > 1.8 * cell_h:
            continue
        cy = float(centres[i][1])
        if 0 <= cy < h:
            ys.append(cy)
    if not ys:
        return uniform

    best: Optional[Tuple[float, float, float, float]] = None
    for period in np.arange(0.60 * cell_h, 1.4501 * cell_h, 0.25):
        phases = {round(0.5 * cell_h * 4) / 4.0}
        for cy in ys:
            for row in range(rows):
                candidate = cy - row * period
                if -2.0 * period <= candidate <= 4.0 * period:
                    phases.add(round(candidate * 4) / 4.0)

        period_best: Optional[Tuple[float, float, float, float]] = None
        for phase in phases:
            residuals: List[float] = []
            valid = True
            for cy in ys:
                row = int(round((cy - phase) / period))
                if row < 0 or row >= rows:
                    valid = False
                    break
                residuals.append(cy - (phase + row * period))
            if not valid:
                continue
            rms = float(np.sqrt(np.mean(np.square(residuals))))
            first_edge = phase - period / 2.0
            last_edge = first_edge + rows * period
            coverage = abs(first_edge) + abs(h - last_edge)
            if len(ys) < 2:
                coverage += 3.0 * abs(phase - 0.5 * cell_h)
            phase_score = rms + 0.1 * coverage
            phase_key = (round(phase_score, 1), -phase)
            if (period_best is None or
                    phase_key < (round(period_best[3], 1), -period_best[2])):
                period_best = (rms, coverage, float(phase), phase_score)
        if period_best is None:
            continue
        rms, _coverage, phase, _phase_score = period_best
        score = rms + 0.4 * abs(period - cell_h)
        if best is None or score < best[2]:
            best = (float(period), phase, score, rms)

    if best is None or best[3] > max(5.0, 0.12 * cell_h):
        return uniform
    period, phase, _score, _rms = best
    edges = [phase - period / 2.0 + k * period for k in range(rows + 1)]
    if edges[0] < -1.5 * period or edges[0] > 0.6 * h or edges[-1] < 0.4 * h:
        return uniform
    return [(y + edges[k], y + edges[k + 1]) for k in range(rows)]


def read_bubble_grid(binary: np.ndarray, spec: FieldSpec, debug: np.ndarray,
                     fill_threshold: float, flags: List[str],
                     partial_threshold: float = PARTIAL_THRESHOLD,
                     dominance: float = PARTIAL_DOMINANCE,
                     calibration: bool = False,
                     warped: Optional[np.ndarray] = None,
                     partial_ink_min: float = PARTIAL_INK_MIN,
                     multi_bubble_mode: str = MULTI_BUBBLE_MODE,
                     color_dropout: str = "AUTO") -> Dict[str, Any]:
    """
    Read one bubble grid:
      - orientation == 'vertical': physical cols are items (e.g. Roll No digits),
        physical rows are choices ('0'..'9').
      - orientation == 'horizontal': physical rows are questions
        (start_question .. start_question + rows - 1), physical cols are
        choices ('A'..'D').
    """
    is_horizontal = (spec.orientation == "horizontal")
    x, y, w, h = spec.roi or (0, 0, 0, 0)
    if spec.rows <= 0 or spec.cols <= 0 or w <= 0 or h <= 0:
        return {
            "key": spec.key,
            "name": spec.name,
            "field_type": spec.field_type,
            "omr_value": "",
            "status": "REVIEW_NEEDED",
            "confidence": 0.0,
            "columns": [],
        }
    eff_fill_threshold = (spec.fill_threshold
                          if spec.fill_threshold is not None else fill_threshold)
    eff_partial_threshold = min(partial_threshold, eff_fill_threshold * 0.65)

    dropout_mode = str(color_dropout or "AUTO").upper()
    colored_grid = (dropout_mode == "RED") or (
        dropout_mode == "AUTO" and warped is not None and _has_colored_grid(warped, (x, y, w, h))
    )

    # Only snap X bounds on vertical digit grids that have printed red/pink outer borders;
    # horizontal MCQ ROIs start after the question numbers, where snapping left
    # would grab the outer border around '1.-30.' and shift C into D.
    if colored_grid and not is_horizontal and warped is not None and w > 0 and h > 0:
        x1_grid, x2_grid = _refine_grid_x_bounds(warped, (x, y, w, h), spec.cols)
        x = x1_grid
        w = x2_grid - x1_grid

    gray_img: Optional[np.ndarray] = None
    if warped is not None:
        gray_img = (cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
                    if warped.ndim >= 3 else warped)

    cell_center_map: Dict[Tuple[int, int], Tuple[float, float]] = {}
    bubble_r = 0.35 * min(w / float(max(spec.cols, 1)), h / float(max(spec.rows, 1)))

    if not colored_grid and gray_img is not None and w > 0 and h > 0 and spec.local_alignment:
        col_centers, row_centers, bubble_r, cell_center_map = _align_black_bubble_grid(
            gray_img, x, y, w, h, spec.rows, spec.cols)
        cell_w_est = w / float(max(spec.cols, 1))
        cell_h_est = h / float(max(spec.rows, 1))
        col_spans = [(cx - cell_w_est * 0.5, cx + cell_w_est * 0.5) for cx in col_centers]
        row_spans = [(cy - cell_h_est * 0.5, cy + cell_h_est * 0.5) for cy in row_centers]
    else:
        row_spans = _find_row_centers(binary, warped, x, y, w, h,
                                      spec.rows, spec.cols)
        if colored_grid and not is_horizontal and warped is not None and w > 0 and h > 0:
            col_spans = _find_column_centers(warped, x, y, w, h, spec.cols)
        else:
            col_spans = [(x + c * (w / float(max(spec.cols, 1))),
                          x + (c + 1) * (w / float(max(spec.cols, 1))))
                         for c in range(spec.cols)]

    cv2.rectangle(debug,
                  (x, int(round(row_spans[0][0]))),
                  (x + w, int(round(row_spans[-1][1]))),
                  (255, 140, 0), 1)
    cv2.putText(debug, spec.key, (x, max(0, y - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 140, 0), 1, cv2.LINE_AA)

    columns: List[ColumnRead] = []
    ink_source: Optional[np.ndarray] = None
    roi_bg_white = 245.0
    roi_ink_dark = 40.0
    if warped is not None:
        if colored_grid and warped.ndim >= 3:
            ink_source = cv2.GaussianBlur(warped[:, :, 2], (5, 5), 0)
        elif gray_img is not None:
            ink_source = cv2.GaussianBlur(gray_img, (3, 3), 0)
            ih, iw = gray_img.shape[:2]
            rx1, ry1 = max(0, x), max(0, y)
            rx2, ry2 = min(iw, x + w), min(ih, y + h)
            if rx2 > rx1 and ry2 > ry1:
                roi_patch = ink_source[ry1:ry2, rx1:rx2]
                roi_bg_white = float(np.percentile(roi_patch, 88))
                roi_ink_dark = min(90.0, float(np.percentile(roi_patch, 3)))

    num_items = spec.rows if is_horizontal else spec.cols
    num_options = spec.cols if is_horizontal else spec.rows
    if spec.option_labels and len(spec.option_labels) >= num_options:
        labels: Sequence[str] = spec.option_labels[:num_options]
    elif len(spec.choices) >= num_options:
        labels = list(spec.choices[:num_options])
    else:
        labels = list("ABCD"[:num_options] if num_options <= 4 else DIGITS[:num_options])

    # Pre-build circular core mask when using black-outline bubble core sampling
    mask_cache: Dict[int, np.ndarray] = {}

    def _circle_mask(rad: int) -> np.ndarray:
        if rad not in mask_cache:
            d = 2 * rad + 1
            yy, xx = np.ogrid[:d, :d]
            mask_cache[rad] = ((xx - rad) ** 2 + (yy - rad) ** 2) <= (rad * rad)
        return mask_cache[rad]

    for item_idx in range(num_items):
        field_multi = spec.multi_bubble_allowed
        if isinstance(field_multi, (list, tuple)):
            col_multi = (bool(field_multi[item_idx]) if item_idx < len(field_multi)
                         else bool(field_multi[0]) if field_multi else None)
        else:
            col_multi = field_multi
        column_mode = (("darkest" if col_multi else "unique")
                       if col_multi is not None else multi_bubble_mode)
        allowed = (spec.valid_digits[item_idx] if spec.valid_digits
                   and item_idx < len(spec.valid_digits) else set(range(num_options)))
        ratios: List[float] = []
        ink_scores: List[float] = []
        left_touch: List[bool] = []
        boxes: List[Optional[Tuple[int, int, int, int]]] = []

        for opt_idx in range(num_options):
            if opt_idx not in allowed:
                ratios.append(0.0)
                ink_scores.append(0.0)
                left_touch.append(False)
                boxes.append(None)
                continue
            r_idx = item_idx if is_horizontal else opt_idx
            c_idx = opt_idx if is_horizontal else item_idx
            col_x1, col_x2 = col_spans[c_idx]
            col_w = col_x2 - col_x1
            row_top, row_bottom = row_spans[r_idx]
            row_h = row_bottom - row_top

            if not colored_grid and gray_img is not None:
                # Black-outline bubble mode: sample strict inner circular core so the
                # printed empty ring never inflates fill ratios.
                cx, cy = cell_center_map.get(
                    (r_idx, c_idx),
                    ((col_x1 + col_x2) * 0.5, (row_top + row_bottom) * 0.5),
                )
                r_core = max(3, int(round(min(bubble_r * 0.60,
                                              min(col_w, row_h) * 0.30))))
                ih, iw = binary.shape[:2]
                x1 = max(0, int(round(cx)) - r_core)
                y1 = max(0, int(round(cy)) - r_core)
                x2 = min(iw, int(round(cx)) + r_core + 1)
                y2 = min(ih, int(round(cy)) + r_core + 1)
                if x2 > x1 and y2 > y1:
                    cmask = _circle_mask(r_core)[:y2 - y1, :x2 - x1]
                    bin_patch = binary[y1:y2, x1:x2]
                    masked_bin = bin_patch[cmask]
                    ratio = (float(np.count_nonzero(masked_bin)) / float(masked_bin.size)
                             if masked_bin.size else 0.0)
                    if ink_source is not None:
                        gray_patch = ink_source[y1:y2, x1:x2][cmask].astype(np.float32)
                        denom = max(roi_bg_white - roi_ink_dark, 45.0)
                        norm_ink = np.clip((roi_bg_white - gray_patch) / denom, 0.0, 1.0)
                        ink_val = float(np.mean(norm_ink)) if norm_ink.size else ratio
                        # Blend local binary & normalized darkness for resilience on faint marks
                        ratio = max(ratio, float(np.mean(norm_ink > 0.42)) if norm_ink.size else ratio)
                    else:
                        ink_val = ratio
                else:
                    ratio, ink_val = 0.0, 0.0
                ratios.append(ratio)
                ink_scores.append(ink_val)
                left_touch.append(False)
                boxes.append((x1, y1, x2, y2))
            else:
                pad_x = CELL_PAD * 0.5
                pad_y = CELL_PAD
                ih, iw = binary.shape[:2]
                x1 = max(0, int(round(col_x1 + col_w * pad_x)))
                y1 = max(0, int(round(row_top + row_h * pad_y)))
                x2 = min(iw, int(round(col_x2 - col_w * pad_x)))
                y2 = min(ih, int(round(row_bottom - row_h * pad_y)))
                cell = binary[y1:y2, x1:x2]
                ratio = float(cv2.countNonZero(cell)) / float(cell.size) if cell.size else 0.0
                ratios.append(ratio)
                touch = False
                if c_idx > 0 and cell.size:
                    count, _labels, stats, _centres = cv2.connectedComponentsWithStats(
                        cell, 8)
                    if count > 1:
                        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                        touch = stats[largest, cv2.CC_STAT_LEFT] <= 2
                left_touch.append(touch)
                if ink_source is not None and cell.size:
                    ink_scores.append(
                        float(np.mean(255 - ink_source[y1:y2, x1:x2])) / 255.0)
                else:
                    ink_scores.append(ratio)
                boxes.append((x1, y1, x2, y2))

            if calibration and boxes[-1] is not None:
                bx1, by1, bx2, by2 = boxes[-1]  # type: ignore[misc]
                cv2.rectangle(debug, (bx1, by1), (bx2, by2), (90, 90, 90), 1)
                cv2.putText(debug, labels[opt_idx], (bx2 + 1, by1 + 8),
                            cv2.FONT_HERSHEY_PLAIN, 0.7, (180, 180, 180), 1)

        above = [i for i, r in enumerate(ratios) if r > eff_fill_threshold]
        best = int(np.argmax(ratios))
        candidate = labels[best]
        item_label = (f"{spec.item_prefix}{spec.start_question + item_idx}"
                      if is_horizontal else f"col {item_idx + 1}")
        detail = ", ".join(
            f"{labels[i]}:{r:.2f}" for i, r in enumerate(ratios) if r > 0.05
        )

        ink_best = int(np.argmax(ink_scores))
        ink_runner = max((v for i, v in enumerate(ink_scores) if i != ink_best),
                         default=0.0)
        ink_ok = (ink_scores[ink_best] >= partial_ink_min and
                  (ink_scores[ink_best] >=
                   PARTIAL_INK_DOMINANCE * max(ink_runner, 1e-6)
                   or ink_scores[ink_best] - ink_runner >= PARTIAL_INK_GAP))

        def _box(index: int, colour: Tuple[int, int, int]) -> None:
            b = boxes[index]
            if b:
                cv2.rectangle(debug, (b[0], b[1]), (b[2], b[3]), colour, 2)

        def _prefer_non_bleed(candidates: List[int],
                              score: List[float]) -> Optional[int]:
            """Skip a near-tied blob that is just bleed from the prior column."""
            if not candidates:
                return None
            ranked = sorted(candidates, key=lambda i: score[i], reverse=True)
            top = ranked[0]
            if not left_touch[top] or score[top] <= 0:
                return top
            for other in ranked[1:]:
                if (not left_touch[other]
                        and score[other] >= 0.80 * score[top]):
                    return other
            return top

        digit: Optional[str]
        if len(above) == 1:
            status, digit, chosen = "ACCEPTED", labels[above[0]], above[0]
            _box(chosen, (0, 220, 0))
        elif len(above) > 1:
            if column_mode == "unique":
                status, digit, chosen = "REVIEW_NEEDED_MULTIPLE", None, best
                flags.append(f"{spec.key}[{item_label}]: multiple bubbles above "
                             f"{eff_fill_threshold:.2f} ({detail})")
                for i in above:
                    _box(i, (0, 0, 255))
            else:
                ranked = sorted(above, key=lambda i: ratios[i], reverse=True)
                preferred = _prefer_non_bleed(above, ratios)
                if preferred is not None and preferred != ranked[0]:
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[preferred],
                                             preferred)
                    _box(chosen, (0, 220, 0))
                elif ratios[ranked[0]] >= dominance * max(ratios[ranked[1]], 1e-6):
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[ranked[0]],
                                             ranked[0])
                    _box(chosen, (0, 220, 0))
                elif ink_ok and ink_best in above:
                    status, digit, chosen = "ACCEPTED_PARTIAL", labels[ink_best], ink_best
                    _box(chosen, (0, 160, 255))
                else:
                    status, digit, chosen = ("ACCEPTED_DARKEST", labels[ranked[0]],
                                             ranked[0])
                    _box(chosen, (0, 220, 0))
        else:
            ratio_cands = [i for i in range(num_options)
                           if ratios[i] >= eff_partial_threshold]
            preferred = _prefer_non_bleed(ratio_cands, ratios)
            ratio_swapped = preferred is not None and preferred != best
            if ratio_swapped:
                best = preferred
            ink_cands = [i for i in range(num_options)
                         if ink_scores[i] >= partial_ink_min]
            preferred_ink = _prefer_non_bleed(ink_cands, ink_scores)
            ink_swapped = preferred_ink is not None and preferred_ink != ink_best
            if ink_swapped:
                ink_best = preferred_ink
            runner_up = max((r for i, r in enumerate(ratios) if i != best), default=0.0)
            bleed_runner = any(
                left_touch[i] and ratios[i] >= 0.80 * ratios[best]
                for i in range(num_options) if i != best)
            is_partial = (ratios[best] >= eff_partial_threshold and
                          (ratio_swapped or bleed_runner or
                           ratios[best] >= dominance * max(runner_up, 1e-6)))
            ink_runner = max((v for i, v in enumerate(ink_scores) if i != ink_best),
                             default=0.0)
            ink_bleed = any(
                left_touch[i] and ink_scores[i] >= 0.80 * ink_scores[ink_best]
                for i in range(num_options) if i != ink_best)
            ink_ok = (ink_scores[ink_best] >= partial_ink_min and
                      (ink_swapped or ink_bleed or
                       ink_scores[ink_best] >=
                       PARTIAL_INK_DOMINANCE * max(ink_runner, 1e-6) or
                       ink_scores[ink_best] - ink_runner >= PARTIAL_INK_GAP))
            if is_partial:
                status, digit, chosen = ("ACCEPTED_PARTIAL", labels[best], best)
                _box(chosen, (0, 160, 255))
            elif ink_ok:
                status, digit, chosen = ("ACCEPTED_PARTIAL_INK",
                                         labels[ink_best], ink_best)
                _box(chosen, (0, 160, 255))
            else:
                status, digit, chosen = "REVIEW_NEEDED_NO_MARK", "#", best
                flags.append(f"{spec.key}[{item_label}]: no bubble above "
                             f"{eff_fill_threshold:.2f} (max {ratios[best]:.2f}, "
                             f"runner-up {runner_up:.2f}, ink "
                             f"{ink_scores[ink_best]:.2f}/{ink_runner:.2f})")
                if is_horizontal:
                    r_top, r_bot = row_spans[item_idx]
                    cv2.rectangle(debug, (x, int(round(r_top))),
                                  (x + w, int(round(r_bot))), (0, 0, 255), 2)
                else:
                    col_x1, col_x2 = col_spans[item_idx]
                    cv2.rectangle(debug, (int(round(col_x1)), y),
                                  (int(round(col_x2)), y + h), (0, 0, 255), 2)

        chosen_ratio = ratios[chosen]
        other_max = max((r for i, r in enumerate(ratios) if i != chosen), default=0.0)
        if status.startswith("ACCEPTED"):
            margin = max(0.0, chosen_ratio - other_max)
            item_conf = float(np.clip(0.45 + 0.55 * (margin / max(eff_fill_threshold, 0.25)), 0.0, 1.0))
        else:
            item_conf = 0.0

        columns.append(ColumnRead(
            digit=digit,
            candidate_digit=candidate,
            fill_ratio=round(ratios[chosen], 4),
            status=status,
            ratios=[round(r, 4) for r in ratios],
            boxes=boxes,
            ink_score=round(ink_scores[chosen], 4),
            ink_scores=[round(v, 4) for v in ink_scores],
            confidence=round(item_conf, 3),
        ))

    omr_value = "".join(c.digit if c.digit is not None else "?" for c in columns)
    grid_ok = all(c.status.startswith("ACCEPTED") for c in columns)
    avg_conf = round(float(np.mean([c.confidence for c in columns])), 3) if columns else 1.0
    answers_map: Optional[Dict[str, Optional[str]]] = (
        {f"{spec.item_prefix}{spec.start_question + idx}": c.digit
         for idx, c in enumerate(columns)}
        if (is_horizontal and spec.field_type == "mcq") else None
    )
    # Also map bare numeric question keys for backward compatibility on MCQ blocks
    answers_num_map: Optional[Dict[str, Optional[str]]] = (
        {str(spec.start_question + idx): c.digit for idx, c in enumerate(columns)}
        if (is_horizontal and spec.field_type == "mcq") else None
    )
    record: Dict[str, Any] = {
        "key": spec.key,
        "name": spec.name,
        "field_type": spec.field_type,
        "omr_value": omr_value,
        "status": "OK" if grid_ok else "REVIEW_NEEDED",
        "confidence": avg_conf,
        "columns": [
            {
                "question" if is_horizontal else "col": (
                    spec.start_question + idx if is_horizontal else idx + 1
                ),
                "digit": c.digit,
                "candidate_digit": c.candidate_digit,
                "fill_ratio": c.fill_ratio,
                "ink_score": c.ink_score,
                "confidence": c.confidence,
                "status": c.status,
                "ratios": c.ratios,
                "ink_scores": c.ink_scores,
            }
            for idx, c in enumerate(columns)
        ],
    }
    if answers_num_map is not None:
        record["answers"] = answers_num_map
        record["prefixed_answers"] = answers_map
    return record


# ===========================================================================
# 4. BARCODE DECODER (vertical Code 128 bottom-right + QR fallback)
# ===========================================================================

CODE128_PATTERNS: Tuple[Tuple[int, ...], ...] = (
    (2,1,2,2,2,2), (2,2,2,1,2,2), (2,2,2,2,2,1), (1,2,1,2,2,3), (1,2,1,3,2,2),
    (1,3,1,2,2,2), (1,2,2,2,1,3), (1,2,2,3,1,2), (1,3,2,2,1,2), (2,2,1,2,1,3),
    (2,2,1,3,1,2), (2,3,1,2,1,2), (1,1,2,2,3,2), (1,2,2,1,3,2), (1,2,2,2,3,1),
    (1,1,3,2,2,2), (1,2,3,1,2,2), (1,2,3,2,2,1), (2,2,3,2,1,1), (2,2,1,1,3,2),
    (2,2,1,2,3,1), (2,1,3,2,1,2), (2,2,3,1,1,2), (3,1,2,1,3,1), (3,1,1,2,2,2),
    (3,2,1,1,2,2), (3,2,1,2,2,1), (3,1,2,2,1,2), (3,2,2,1,1,2), (3,2,2,2,1,1),
    (2,1,2,1,2,3), (2,1,2,3,2,1), (2,3,2,1,2,1), (1,1,1,3,2,3), (1,3,1,1,2,3),
    (1,3,1,3,2,1), (1,1,2,3,1,3), (1,3,2,1,1,3), (1,3,2,3,1,1), (2,1,1,3,1,3),
    (2,3,1,1,1,3), (2,3,1,3,1,1), (1,1,2,1,3,3), (1,1,2,3,3,1), (1,3,2,1,3,1),
    (1,1,3,1,2,3), (1,1,3,3,2,1), (1,3,3,1,2,1), (3,1,3,1,2,1), (2,1,1,3,3,1),
    (2,3,1,1,3,1), (2,1,3,1,1,3), (2,1,3,3,1,1), (2,1,3,1,3,1), (3,1,1,1,2,3),
    (3,1,1,3,2,1), (3,3,1,1,2,1), (3,1,2,1,1,3), (3,1,2,3,1,1), (3,3,2,1,1,1),
    (3,1,4,1,1,1), (2,2,1,4,1,1), (4,3,1,1,1,1), (1,1,1,2,2,4), (1,1,1,4,2,2),
    (1,2,1,1,2,4), (1,2,1,4,2,1), (1,4,1,1,2,2), (1,4,1,2,2,1), (1,1,2,2,1,4),
    (1,1,2,4,1,2), (1,2,2,1,1,4), (1,2,2,4,1,1), (1,4,2,1,1,2), (1,4,2,2,1,1),
    (2,4,1,2,1,1), (2,2,1,1,1,4), (4,1,3,1,1,1), (2,4,1,1,1,2), (1,3,4,1,1,1),
    (1,1,1,2,4,2), (1,2,1,1,4,2), (1,2,1,2,4,1), (1,1,4,2,1,2), (1,2,4,1,1,2),
    (1,2,4,2,1,1), (4,1,1,2,1,2), (4,2,1,1,1,2), (4,2,1,2,1,1), (2,1,2,1,4,1),
    (2,1,4,1,2,1), (4,1,2,1,2,1), (1,1,1,1,4,3), (1,1,1,3,4,1), (1,3,1,1,4,1),
    (1,1,4,1,1,3), (1,1,4,3,1,1), (4,1,1,1,1,3), (4,1,1,3,1,1), (1,1,3,1,4,1),
    (1,1,4,1,3,1), (3,1,1,1,4,1), (4,1,1,1,3,1), (2,1,1,4,1,2), (2,1,1,2,1,4),
    (2,1,1,2,3,2), (2,3,3,1,1,1,2),
)


def _match_code128_symbol(widths: np.ndarray, is_stop: bool = False) -> Optional[int]:
    """Match a 6-element (or 7-element stop) bar/space run to a Code 128 symbol."""
    expected_len = 7 if is_stop else 6
    expected_modules = 13.0 if is_stop else 11.0
    if len(widths) != expected_len:
        return None
    total = float(np.sum(widths))
    if total <= 0:
        return None
    norm = (widths / total) * expected_modules
    if np.any(norm < 0.45) or np.any(norm > 4.65):
        return None

    if is_stop:
        stop_pat = np.array(CODE128_PATTERNS[106], dtype=np.float32)
        err = float(np.max(np.abs(norm - stop_pat)))
        return 106 if err <= 0.65 else None

    best_idx = -1
    best_err = float("inf")
    for idx in range(106):
        pat = np.array(CODE128_PATTERNS[idx], dtype=np.float32)
        err = float(np.sum((norm - pat) ** 2))
        if err < best_err:
            best_err = err
            best_idx = idx
    return best_idx if best_err <= 1.25 else None


def _locate_barcode_band(red_crop: np.ndarray) -> np.ndarray:
    """Isolate the actual barcode bar region inside the ROI."""
    h, w = red_crop.shape
    grad_y = cv2.Sobel(red_crop, cv2.CV_32F, 0, 1, ksize=3)
    grad_y = cv2.convertScaleAbs(grad_y)
    _, bw = cv2.threshold(grad_y, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
    closed = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 15))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return red_crop

    best = max(contours, key=cv2.contourArea)
    bx, by, bw_box, bh_box = cv2.boundingRect(best)
    if bw_box < 40 or bh_box < 80:
        return red_crop

    pad_y = 25
    trim_x = max(4, int(bw_box * 0.08))
    x1 = max(0, bx + trim_x)
    x2 = min(w, bx + bw_box - trim_x)
    y1 = max(0, by - pad_y)
    y2 = min(h, by + bh_box + pad_y)
    if x2 - x1 < 30 or y2 - y1 < 80:
        return red_crop
    return red_crop[y1:y2, x1:x2]


def _decode_code128_from_image(gray_horizontal: np.ndarray) -> Optional[str]:
    """Pure-Python Code 128 decoder for a horizontally oriented barcode image."""
    h, w = gray_horizontal.shape
    if h < 10 or w < 40:
        return None

    _, bw_inv = cv2.threshold(gray_horizontal, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    coords = cv2.findNonZero(bw_inv)
    if coords is not None and len(coords) > 50:
        rect = cv2.minAreaRect(coords)
        angle = rect[-1]
        if angle < -45:
            angle += 90
        elif angle > 45:
            angle -= 90
        if 0.3 <= abs(angle) <= 12.0:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
            gray_horizontal = cv2.warpAffine(
                gray_horizontal, M, (w, h),
                flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
            )

    profiles: List[np.ndarray] = []
    for frac in (0.50, 0.42, 0.58, 0.35, 0.65, 0.25, 0.75):
        yc = int(h * frac)
        profiles.append(gray_horizontal[yc, :].astype(np.float32))
        y1, y2 = max(0, yc - 2), min(h, yc + 3)
        profiles.append(np.mean(gray_horizontal[y1:y2, :], axis=0).astype(np.float32))

    for profile in profiles:
        for thresh_offset in (0.0, -10.0, 10.0, -20.0, 20.0, -30.0, 30.0):
            lo, hi = float(np.percentile(profile, 5)), float(np.percentile(profile, 95))
            if hi - lo < 25:
                continue
            mid = (lo + hi) * 0.5 + thresh_offset
            signal = (profile < mid).astype(np.uint8)
            edges = np.where(np.diff(signal) != 0)[0]
            if len(edges) < 20:
                continue

            first_bar_idx = 0 if signal[edges[0] + 1] == 1 else 1
            bar_edges = edges[first_bar_idx:]
            if len(bar_edges) < 20:
                continue
            widths = np.diff(bar_edges).astype(np.float32)

            max_start = max(2, len(widths) - 18)
            for start_offset in range(0, max_start, 2):
                start_val = _match_code128_symbol(widths[start_offset:start_offset + 6])
                if start_val not in (103, 104, 105):
                    continue

                values: List[int] = [start_val]
                pos = start_offset + 6
                valid_stop = False
                while pos + 6 <= len(widths):
                    if pos + 7 <= len(widths):
                        stop_val = _match_code128_symbol(widths[pos:pos + 7], is_stop=True)
                        if stop_val == 106:
                            valid_stop = True
                            break
                    sym = _match_code128_symbol(widths[pos:pos + 6])
                    if sym is None or sym > 105:
                        break
                    values.append(sym)
                    pos += 6

                if not valid_stop or len(values) < 3:
                    continue

                check_digit = values[-1]
                data_syms = values[1:-1]
                checksum = values[0] + sum((i + 1) * v for i, v in enumerate(data_syms))
                if (checksum % 103) != check_digit:
                    continue

                code_set = {103: "A", 104: "B", 105: "C"}[start_val]
                chars: List[str] = []
                shift_next = False
                for sym in data_syms:
                    if code_set == "C":
                        if sym <= 99:
                            chars.append(f"{sym:02d}")
                        elif sym == 100:
                            code_set = "B"
                        elif sym == 101:
                            code_set = "A"
                        elif sym == 102:
                            pass
                    elif code_set == "B":
                        if sym <= 95:
                            chars.append(chr(sym + 32))
                        elif sym == 98:
                            shift_next = True
                            continue
                        elif sym == 99:
                            code_set = "C"
                        elif sym == 101:
                            code_set = "A"
                    elif code_set == "A":
                        if sym <= 63:
                            chars.append(chr(sym + 32))
                        elif sym <= 95:
                            chars.append(chr(sym - 64))
                        elif sym == 98:
                            shift_next = True
                            continue
                        elif sym == 99:
                            code_set = "C"
                        elif sym == 100:
                            code_set = "B"
                    if shift_next:
                        shift_next = False

                decoded = "".join(chars).strip()
                if decoded:
                    return decoded
    return None


def decode_barcode(warped: np.ndarray, roi: Tuple[int, int, int, int],
                   debug: np.ndarray) -> Dict[str, Any]:
    ih, iw = warped.shape[:2]
    x, y, w, h = roi
    x1 = max(0, min(iw, int(x)))
    y1 = max(0, min(ih, int(y)))
    x2 = max(0, min(iw, int(x + w)))
    y2 = max(0, min(ih, int(y + h)))
    x, y, w, h = x1, y1, x2 - x1, y2 - y1
    crop = warped[y1:y2, x1:x2]
    if crop.size == 0 or w < 8 or h < 8:
        return {"value": None, "status": "UNREADABLE", "reason": "empty ROI"}

    red_crop = crop[:, :, 2] if crop.ndim >= 3 else crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim >= 3 else crop

    # First check QR / 2D codes directly on unrotated gray crop
    try:
        qr = cv2.QRCodeDetector()
        qr_text, _, _ = qr.detectAndDecode(gray)
        if qr_text and qr_text.strip():
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(debug, f"QR: {qr_text.strip()}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            return {"value": qr_text.strip(), "status": "DECODED",
                    "decoder": "opencv_qr", "variant": "gray", "attempts": 1}
    except Exception:
        pass

    localized = _locate_barcode_band(red_crop)
    _, otsu = cv2.threshold(localized, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    _, gray_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)

    variants: List[Tuple[str, np.ndarray]] = [("gray_raw", gray)]
    for name, source in (("localized", localized), ("otsu", otsu),
                         ("gray", gray), ("gray_otsu", gray_otsu)):
        scaled = cv2.resize(source, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        for rotation, rotated in (
            ("0", scaled),
            ("cw", cv2.rotate(scaled, cv2.ROTATE_90_CLOCKWISE)),
            ("ccw", cv2.rotate(scaled, cv2.ROTATE_90_COUNTERCLOCKWISE)),
        ):
            padded = cv2.copyMakeBorder(rotated, 40, 40, 40, 40,
                                        cv2.BORDER_CONSTANT, value=255)
            variants.append((f"{name}_{rotation}", padded))

    if pyzbar_decode is not None:
        for name, variant in variants:
            try:
                for obj in pyzbar_decode(variant):
                    text = obj.data.decode("utf-8", errors="ignore").strip()
                    if text:
                        cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
                        cv2.putText(debug, f"BARCODE: {text}", (x, max(0, y - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
                        return {"value": text, "status": "DECODED", "decoder": "pyzbar",
                                "variant": name, "attempts": len(variants)}
            except Exception:
                continue

    if hasattr(cv2, "barcode") and hasattr(cv2.barcode, "BarcodeDetector"):
        try:
            detector = cv2.barcode.BarcodeDetector()
            for name, variant in variants:
                ok, decoded, _, _ = detector.detectAndDecode(variant)
                if ok and decoded:
                    for text in decoded:
                        if text.strip():
                            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
                            cv2.putText(debug, f"BARCODE: {text.strip()}", (x, max(0, y - 8)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
                            return {"value": text.strip(), "status": "DECODED",
                                    "decoder": "opencv", "variant": name,
                                    "attempts": len(variants)}
        except Exception:
            pass

    for name, variant in variants:
        if name == "gray_raw":
            continue
        text = _decode_code128_from_image(variant)
        if text:
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 220, 0), 2)
            cv2.putText(debug, f"BARCODE: {text}", (x, max(0, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 0), 2)
            return {"value": text, "status": "DECODED", "decoder": "code128_builtin",
                    "variant": name, "attempts": len(variants)}

    rotated = variants[1][1] if len(variants) > 1 else variants[0][1]
    rh = rotated.shape[0]
    band = rotated[int(rh * 0.25):int(rh * 0.75), :]
    profile = np.mean(band, axis=0).astype(np.float32)
    if profile.size > 10:
        midpoint = (float(profile.max()) + float(profile.min())) / 2.0
        signal = (profile < midpoint).astype(np.uint8)
        edges = np.where(np.diff(signal) != 0)[0]
        if len(edges) > 10:
            widths = np.diff(edges)
            unit = np.percentile(widths, 15)
            if unit > 0:
                signature = "".join(str(v) for v in np.round(widths / unit).astype(int)[:16])
                value = f"BARCODE_DETECTED ({len(edges) // 2} bars | sig:{signature}...)"
                cv2.rectangle(debug, (x, y), (x + w, y + h), (255, 140, 0), 2)
                cv2.putText(debug, "BARCODE: UNDECODED (bar signature only)",
                            (x, max(0, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (255, 140, 0), 1)
                return {"value": value, "status": "BAR_SIGNATURE_ONLY",
                        "attempts": len(variants),
                        "reason": PYZBAR_ERROR or "no decoder returned a value"}

    cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(debug, "BARCODE: UNREADABLE", (x, max(0, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return {"value": None, "status": "UNREADABLE", "attempts": len(variants),
            "reason": PYZBAR_ERROR or "no decoder returned a value"}


# ===========================================================================
# 5. OCR (easyocr / paddleocr) for the printed serial number only
# ===========================================================================

class DigitOCR:
    """Lazy OCR wrapper. Missing dependencies degrade gracefully to NO OCR."""

    def __init__(self, backend: str = "easyocr", use_gpu: bool = False) -> None:
        self.backend = backend
        self.reader: Any = None
        self.error: str = ""

        if backend == "none":
            self.error = "OCR disabled (--ocr-backend none)"
            return
        try:
            if backend == "easyocr":
                warnings.filterwarnings(
                    "ignore", message=".*quantize_per_tensor.*",
                    category=UserWarning)
                warnings.filterwarnings(
                    "ignore", message=".*pin_memory.*",
                    category=UserWarning)
                import easyocr
                self.reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            elif backend == "paddleocr":
                from paddleocr import PaddleOCR
                try:
                    self.reader = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
                except TypeError:
                    self.reader = PaddleOCR(use_angle_cls=False, lang="en")
            else:
                self.error = f"Unknown OCR backend: {backend}"
        except Exception as exc:
            self.error = f"{backend} import/init failed: {exc}"
            print(f"[WARN] {self.error}", file=sys.stderr)

    @property
    def available(self) -> bool:
        return self.reader is not None

    def _raw_predictions(self, image: np.ndarray,
                         digits_only: bool = True) -> List[Tuple[str, float]]:
        if self.backend == "easyocr":
            kwargs: Dict[str, Any] = {"detail": 1, "paragraph": False}
            if digits_only:
                kwargs["allowlist"] = DIGITS
            results = self.reader.readtext(image, **kwargs)
            return [(str(text), float(conf)) for _, text, conf in results]
        try:
            results = self.reader.predict(image)
        except (AttributeError, TypeError):
            results = self.reader.ocr(image, cls=False)
        out: List[Tuple[str, float]] = []
        for block in results or []:
            if isinstance(block, dict) and "rec_texts" in block:
                for text, conf in zip(block["rec_texts"], block.get("rec_scores", [])):
                    out.append((str(text), float(conf)))
            else:
                for line in block or []:
                    try:
                        out.append((str(line[1][0]), float(line[1][1])))
                    except (IndexError, TypeError, ValueError):
                        continue
        return out

    def read(self, crop: np.ndarray, digits_only: bool = True) -> Dict[str, Any]:
        if not self.available:
            return {"value": "", "confidence": 0.0, "status": "UNAVAILABLE",
                    "note": self.error}
        if crop.size == 0:
            return {"value": "", "confidence": 0.0, "status": "EMPTY_ROI"}

        up = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        if up.ndim == 2:
            up = cv2.cvtColor(up, cv2.COLOR_GRAY2BGR)
        up_pad = cv2.copyMakeBorder(up, 16, 16, 16, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        gray = cv2.cvtColor(up_pad, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
        _, bw = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        variants = [
            up_pad,
            cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR),
            cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR),
        ]

        for variant in variants:
            try:
                raw_preds = self._raw_predictions(variant, digits_only=digits_only)
                if digits_only:
                    preds = [(t, c) for t, c in raw_preds
                             if "".join(ch for ch in t if ch in DIGITS)]
                else:
                    preds = [(t.strip(), c) for t, c in raw_preds if t.strip()]
            except Exception as exc:
                return {"value": "", "confidence": 0.0, "status": "ERROR",
                        "note": str(exc)}
            if preds:
                if digits_only:
                    value = "".join("".join(ch for ch in t if ch in DIGITS) for t, _ in preds)
                else:
                    value = " ".join(t for t, _ in preds).strip()
                confidence = round(float(np.mean([c for _, c in preds])), 4)
                return {"value": value, "confidence": confidence, "status": "OK"}
        return {"value": "", "confidence": 0.0, "status": "NO_TEXT"}


def run_ocr(ocr_source: np.ndarray, specs: Sequence[FieldSpec], ocr: DigitOCR,
            debug: np.ndarray) -> Dict[str, Dict[str, Any]]:
    """OCR every field that has a hw_roi (printed / handwritten entry boxes)."""
    output: Dict[str, Dict[str, Any]] = {}
    ih, iw = ocr_source.shape[:2]
    for spec in specs:
        if not spec.hw_roi:
            continue
        x, y, w, h = spec.hw_roi
        x1 = max(0, min(iw, int(x)))
        y1 = max(0, min(ih, int(y)))
        x2 = max(0, min(iw, int(x + w)))
        y2 = max(0, min(ih, int(y + h)))
        crop = ocr_source[y1:y2, x1:x2]
        result = ocr.read(crop, digits_only=spec.digits_only)
        output[spec.key] = result
        colour = (0, 220, 0) if result["status"] == "OK" else (255, 140, 0)
        cv2.rectangle(debug, (x1, y1), (x2, y2), colour, 1)
        label = f"OCR {spec.key}: {result['value'] or result['status']}"
        cv2.putText(debug, label, (x1, max(0, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, colour, 1, cv2.LINE_AA)
    return output


# ===========================================================================
# 6. TEMPLATE LOADING (optional) - omr_template.json ROIs are auto-scaled
# ===========================================================================

def _key_from_name(name: str) -> Optional[str]:
    """Generate a safe, snake_case key from a template field name."""
    if not name or not name.strip():
        return None
    key = re.sub(r"[^a-z0-9_]+", "_", name.strip().lower()).strip("_")
    key = re.sub(r"_+", "_", key)
    return key or None


def template_allows_multiple(tpl: Dict[str, Any]) -> bool:
    """Read the template's multiple-bubble setting (default: allowed)."""
    for key in ("multiple_bubbles_allowed", "allow_multiple_bubbles"):
        if key in tpl:
            return bool(tpl[key])
    mode = str(tpl.get("multi_bubble_mode", "")).strip().lower()
    if mode in MULTI_BUBBLE_CHOICES:
        return mode == "darkest"
    return True


def parse_field_multi_setting(value: Any) -> Optional[Any]:
    """Normalise a per-field/per-column multiple-bubble setting."""
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (list, tuple)):
        return [bool(v) for v in value]
    token = str(value).strip().lower()
    if token in ("", "default", "auto"):
        return None
    if token in ("yes", "y", "true", "1", "all", "darkest"):
        return True
    if token in ("no", "n", "false", "0", "none", "unique"):
        return False
    parts = [p.strip() for p in token.replace(";", ",").split(",") if p.strip()]
    if parts and all(p in ("0", "1", "yes", "no", "y", "n", "true", "false")
                     for p in parts):
        return [p in ("1", "yes", "y", "true") for p in parts]
    return None


def _parse_valid_digits(digits: Any, num_opts: int, choices: Sequence[str],
                       num_items: int) -> Optional[List[Set[int]]]:
    """Parse per-column or field-wide valid option restrictions."""
    if not digits:
        return None
    if isinstance(digits, str):
        raw = digits.strip()
        if not raw or raw.lower() in ("all", "*", "abcd", "abcde"):
            return None
        if ";" in raw:
            entries: Sequence[Any] = [p.strip() for p in raw.split(";")]
        else:
            # Comma-separated token list: if it lists option labels (e.g. "A,B,C,D"
            # or "1,2,3,4,5" for a 5-opt or 5-col grid), don't truncate other cols.
            tokens = [t.strip() for t in raw.split(",") if t.strip()]
            if len(tokens) > 1 and all(len(t) <= 2 for t in tokens):
                if len(tokens) >= num_opts:
                    return None
                if num_items > 1 and len(tokens) == num_items:
                    # Common designer shorthand where column labels were entered
                    return None
            entries = [raw] * max(1, num_items)
    elif isinstance(digits, (list, tuple)):
        entries = digits
    else:
        return None

    parsed: List[Set[int]] = []
    all_opts = set(range(num_opts))
    choice_list = list(choices)
    for entry in entries:
        token = entry if isinstance(entry, str) else "".join(map(str, entry))
        token = token.strip().lower()
        if token in ("all", "*", "", "abcd", "abcde"):
            parsed.append(all_opts)
        else:
            idx_set: Set[int] = set()
            for ch in token.upper():
                if ch in choice_list:
                    idx_set.add(choice_list.index(ch))
                elif ch.isdigit() and int(ch) < num_opts:
                    idx_set.add(int(ch))
            parsed.append(idx_set if idx_set else all_opts)
    return parsed


def _unique_key(name: str, used_keys: Set[str]) -> str:
    key = _key_from_name(name)
    if not key:
        base = "".join(ch if ch.isalnum() else "_" for ch in str(name).lower()).strip("_")
        key = base or "field"
    if key in used_keys:
        suffix = 2
        while f"{key}_{suffix}" in used_keys:
            suffix += 1
        key = f"{key}_{suffix}"
    used_keys.add(key)
    return key


def load_template_config(
    path: str,
    target_size: Optional[Tuple[int, int]] = None,
) -> TemplateConfig:
    """
    Load any supported OMR template JSON (GUI/Designer schema, Pro schemaVersion 1.0,
    or legacy bubble_grids schema) and normalize to a TemplateConfig.
    When target_size is None, preserves the template's native canvas dimensions.
    """
    with open(path, "r", encoding="utf-8") as fh:
        tpl = json.load(fh)

    if "referenceWidth" in tpl and "referenceHeight" in tpl:
        sw = float(tpl["referenceWidth"] or TARGET_SIZE[0])
        sh = float(tpl["referenceHeight"] or TARGET_SIZE[1])
    elif "page_size" in tpl and isinstance(tpl["page_size"], dict):
        sw = float(tpl["page_size"].get("width") or TARGET_SIZE[0])
        sh = float(tpl["page_size"].get("height") or TARGET_SIZE[1])
    else:
        c = tpl.get("canvas") or list(TARGET_SIZE)
        sw = float(c[0] or TARGET_SIZE[0])
        sh = float(c[1] or TARGET_SIZE[1])

    if target_size is None:
        tw, th = max(1, int(round(sw))), max(1, int(round(sh)))
    else:
        tw, th = int(target_size[0]), int(target_size[1])
    sx, sy = tw / sw, th / sh

    def convert_corners(roi: Optional[Sequence[Any]]) -> Optional[Tuple[int, int, int, int]]:
        if not roi or len(roi) != 4:
            return None
        x1, y1, x2, y2 = [float(v) for v in roi]
        return (int(round(x1 * sx)), int(round(y1 * sy)),
                max(1, int(round((x2 - x1) * sx))), max(1, int(round((y2 - y1) * sy))))

    def convert_xywh(x: float, y: float, w: float, h: float) -> Tuple[int, int, int, int]:
        return (int(round(x * sx)), int(round(y * sy)),
                max(1, int(round(w * sx))), max(1, int(round(h * sy))))

    fields: List[FieldSpec] = []
    used_keys: Set[str] = set()
    auto_q_cursor = 1
    barcode_roi: Optional[Tuple[int, int, int, int]] = None

    # ------------------------------------------------------------------
    # Schema A: Pro schemaVersion 1.0 (gndu_omr_1.json)
    # ------------------------------------------------------------------
    is_v1_schema = ("schemaVersion" in tpl) or any(
        isinstance(f, dict) and "x" in f and "width" in f and "columns" in f
        for f in (tpl.get("fields") or [])
    )
    # ------------------------------------------------------------------
    # Schema B: Legacy merged schema (sample_template_2.json)
    # ------------------------------------------------------------------
    is_merged_schema = ("bubble_grids" in tpl or "bubble_grid" in tpl) and not tpl.get("fields")

    if is_v1_schema:
        for item in tpl.get("fields", []):
            if not item.get("enabled", True):
                continue
            name = str(item.get("name", "") or "Field")
            key = _unique_key(name, used_keys)
            ftype_raw = str(item.get("type", "BUBBLE_GRID")).strip().upper()
            roi = convert_xywh(float(item.get("x", 0)), float(item.get("y", 0)),
                               float(item.get("width", 0)), float(item.get("height", 0)))

            if ftype_raw == "BARCODE":
                barcode_roi = roi
                continue
            if ftype_raw in ("PRINTED_TEXT", "PRINTED", "HANDWRITTEN", "OCR"):
                fields.append(FieldSpec(
                    key=key, name=name, roi=None, cols=0, hw_roi=roi,
                    rows=int(item.get("rows", 1) or 1),
                    is_printed=(ftype_raw in ("PRINTED_TEXT", "PRINTED")),
                    field_type="printed" if ftype_raw in ("PRINTED_TEXT", "PRINTED") else "handwritten",
                ))
                continue

            phys_rows = max(1, int(item.get("rows", 10) or 10))
            phys_cols = max(1, int(item.get("columns", item.get("cols", 1)) or 1))
            orient = str(item.get("orientation", "VERTICAL")).strip().lower()
            if orient not in ("horizontal", "vertical"):
                orient = "horizontal" if ftype_raw == "MCQ" else "vertical"

            raw_labels = [str(lbl) for lbl in (item.get("optionLabels") or [])]
            num_opts = phys_cols if orient == "horizontal" else phys_rows
            if len(raw_labels) < num_opts:
                if orient == "horizontal":
                    raw_labels = list("ABCDE"[:num_opts] if num_opts <= 5 else DIGITS[:num_opts])
                else:
                    raw_labels = list(DIGITS[:num_opts])
            choices_str = "".join(lbl[:1] for lbl in raw_labels)
            start_q = int(item.get("startNumber", auto_q_cursor) or auto_q_cursor)
            if orient == "horizontal" and ftype_raw == "MCQ":
                auto_q_cursor = start_q + phys_rows

            raw_thresh = item.get("fillThreshold")
            fill_thr = None
            if raw_thresh is not None:
                val = float(raw_thresh)
                fill_thr = val / 100.0 if val > 1.0 else val

            multi = item.get("allowMultiple", item.get("multiple_bubbles_allowed"))
            fields.append(FieldSpec(
                key=key,
                name=name,
                roi=roi,
                cols=phys_cols,
                hw_roi=None,
                rows=phys_rows,
                valid_digits=None,
                multi_bubble_allowed=parse_field_multi_setting(multi),
                orientation=orient,
                choices=choices_str,
                option_labels=tuple(raw_labels),
                start_question=start_q,
                item_prefix=str(item.get("itemPrefix", "Q") or ""),
                field_type="mcq" if ftype_raw == "MCQ" else "grid",
                fill_threshold=fill_thr,
                bubble_diameter_factor=float(item.get("bubbleDiameterFactor",
                                                      tpl.get("bubbleDiameterFactor", 0.6)) or 0.6),
                local_alignment=bool(item.get("localAlignment",
                                              tpl.get("localGridAlignment", True))),
            ))

    elif is_merged_schema:
        for ocr_reg in tpl.get("ocr_regions", []) or []:
            name = str(ocr_reg.get("name", "Serial") or "Serial")
            key = _unique_key(name, used_keys)
            roi = convert_xywh(float(ocr_reg.get("x", 0)), float(ocr_reg.get("y", 0)),
                               float(ocr_reg.get("w", 0)), float(ocr_reg.get("h", 0)))
            fields.append(FieldSpec(
                key=key, name=name, roi=None, cols=0, hw_roi=roi,
                is_printed=True, field_type="printed",
            ))
        grids = list(tpl.get("bubble_grids") or [])
        if tpl.get("bubble_grid"):
            grids.append(tpl["bubble_grid"])
        for g in grids:
            name = str(g.get("grid_name", "MCQ") or "MCQ")
            key = _unique_key(name, used_keys)
            rows = max(1, int(g.get("rows", 10) or 10))
            cols = max(1, int(g.get("cols", 4) or 4))
            gx = float(g.get("start_x", 0))
            gy = float(g.get("start_y", 0))
            gw = (cols - 1) * float(g.get("col_pitch", 40)) + float(g.get("bubble_w", 20))
            gh = (rows - 1) * float(g.get("row_pitch", 40)) + float(g.get("bubble_h", 20))
            roi = convert_xywh(gx - 10, gy - 10, gw + 20, gh + 20)
            read_dir = str(g.get("read_direction", "")).lower()
            orient = "vertical" if "vertical" in read_dir else "horizontal"
            raw_labels = [str(x) for x in (g.get("option_labels") or [])]
            num_opts = cols if orient == "horizontal" else rows
            if len(raw_labels) < num_opts:
                raw_labels = list(DIGITS[:num_opts] if orient == "vertical" else "ABCDE"[:num_opts])
            is_mcq = ("mcq" in name.lower()) or str(g.get("question_prefix", "Q")).upper() == "Q"
            fields.append(FieldSpec(
                key=key, name=name, roi=roi, cols=cols, rows=rows,
                orientation=orient,
                choices="".join(l[:1] for l in raw_labels),
                option_labels=tuple(raw_labels),
                start_question=int(g.get("question_start", 1) or 1),
                item_prefix=str(g.get("question_prefix", "Q") or "Q"),
                field_type="mcq" if is_mcq else "grid",
            ))
        b = tpl.get("barcode")
        if isinstance(b, dict) and b.get("w") and b.get("h"):
            barcode_roi = convert_xywh(float(b["x"]), float(b["y"]), float(b["w"]), float(b["h"]))

    else:
        # --------------------------------------------------------------
        # Schema C: Standard GUI / Designer JSON
        # --------------------------------------------------------------
        for item in tpl.get("fields", []):
            if item.get("enabled", True) is False:
                continue
            name = str(item.get("name", "") or "Field")
            key = _unique_key(name, used_keys)
            scaled_roi = convert_corners(item.get("omr_roi"))
            scaled_hw = convert_corners(item.get("hw_roi"))
            raw_kind = str(item.get("kind", "") or "").strip().lower()
            raw_cols = int(item.get("cols", 0) or 0)
            raw_rows = int(item.get("rows", 10) or 10)

            if scaled_roi is None or raw_cols == 0 or raw_kind in ("printed", "handwritten"):
                fields.append(FieldSpec(
                    key=key, name=name, roi=None, cols=0, hw_roi=scaled_hw,
                    rows=raw_rows, is_printed=(raw_kind == "printed"),
                    field_type="printed" if raw_kind == "printed" else "handwritten",
                ))
                continue

            orientation = str(item.get("orientation", "")).strip().lower()
            is_mcq_name = ("mcq" in name.lower() or "question" in name.lower()) and "booklet" not in name.lower()
            raw_vd = str(item.get("valid_digits", "") or "")
            vd_has_letters = any(ch.isalpha() for ch in raw_vd)
            vd_is_numeric = bool(raw_vd.strip()) and not vd_has_letters and any(ch.isdigit() for ch in raw_vd)

            if not orientation:
                # 1-row horizontal strip drawn as cols=1, rows=N (e.g. paper_code)
                if raw_cols == 1 and raw_rows > 1 and scaled_roi[2] > scaled_roi[3] * 1.8:
                    orientation = "horizontal"
                elif vd_is_numeric and not is_mcq_name:
                    orientation = "vertical"
                elif scaled_roi[3] > scaled_roi[2] and raw_cols > raw_rows and raw_rows <= 6:
                    orientation = "horizontal"
                elif is_mcq_name and raw_cols > raw_rows:
                    orientation = "horizontal"
                elif raw_cols > raw_rows and raw_rows == 1:
                    orientation = "horizontal"
                else:
                    orientation = "vertical"

            # Normalize physical X-columns vs physical Y-rows for horizontal blocks
            if orientation == "horizontal" and raw_cols == 1 and raw_rows > 1 and scaled_roi[2] > scaled_roi[3] * 1.8:
                phys_cols, phys_rows = raw_rows, 1
            elif orientation == "horizontal" and raw_cols > raw_rows and scaled_roi[3] > scaled_roi[2]:
                phys_cols, phys_rows = raw_rows, raw_cols
            else:
                phys_cols, phys_rows = raw_cols, raw_rows

            num_opts = phys_cols if orientation == "horizontal" else phys_rows
            num_items = phys_rows if orientation == "horizontal" else phys_cols

            opt_labels_raw = item.get("option_labels") or item.get("optionLabels")
            choices = str(item.get("choices", "") or "").strip()
            option_labels: Optional[Tuple[str, ...]] = None

            if isinstance(opt_labels_raw, (list, tuple)) and len(opt_labels_raw) >= num_opts:
                option_labels = tuple(str(x) for x in opt_labels_raw[:num_opts])
                choices = "".join(lbl[:1] for lbl in option_labels)
            elif choices:
                if "," in choices:
                    toks = [t.strip() for t in choices.split(",") if t.strip()]
                    option_labels = tuple(toks[:num_opts])
                    choices = "".join(lbl[:1] for lbl in option_labels)
                else:
                    option_labels = tuple(choices[:num_opts])
            else:
                if orientation == "horizontal":
                    if vd_is_numeric:
                        vd_tokens = [t.strip() for t in re.split(r'[,\s;]+', raw_vd) if t.strip().isdigit()]
                        if len(vd_tokens) >= num_opts:
                            option_labels = tuple(vd_tokens[:num_opts])
                            choices = "".join(option_labels)
                    if not choices:
                        choices = "ABCD"[:num_opts] if num_opts <= 4 else "ABCDE"[:num_opts]
                        option_labels = tuple(choices)
                else:
                    if vd_is_numeric:
                        vd_tokens = [t.strip() for t in re.split(r'[,\s;]+', raw_vd) if t.strip().isdigit()]
                        if len(vd_tokens) >= phys_rows:
                            choices = "".join(vd_tokens[:phys_rows])
                        elif vd_tokens:
                            choices = "".join(vd_tokens)
                            nxt = int(vd_tokens[-1]) + 1
                            while len(choices) < phys_rows and nxt <= 9:
                                choices += str(nxt)
                                nxt += 1
                            choices = (choices + DIGITS)[:phys_rows]
                        else:
                            choices = DIGITS[:phys_rows]
                    else:
                        choices = DIGITS[:phys_rows]
                    option_labels = tuple(choices)

            if "start_question" in item:
                start_q = int(item["start_question"])
            else:
                m = re.search(r"(\d+)\s*[-–to]+\s*(\d+)", name)
                if m and orientation == "horizontal":
                    start_q = int(m.group(1))
                else:
                    start_q = auto_q_cursor
            is_mcq_field = (raw_kind == "mcq") or (orientation == "horizontal" and (is_mcq_name or phys_rows > 1))
            if orientation == "horizontal" and is_mcq_field:
                auto_q_cursor = start_q + phys_rows

            parsed = _parse_valid_digits(item.get("valid_digits"), num_opts, choices, num_items)
            multi = item.get("multiple_bubbles_allowed")
            if multi is None:
                multi = item.get("allow_multiple_bubbles")

            raw_thresh = item.get("fill_threshold")
            fill_thr = None
            if raw_thresh is not None:
                val = float(raw_thresh)
                fill_thr = val / 100.0 if val > 1.0 else val

            fields.append(FieldSpec(
                key=key,
                name=name,
                roi=scaled_roi,
                cols=phys_cols,
                hw_roi=scaled_hw,
                rows=phys_rows,
                valid_digits=parsed,
                multi_bubble_allowed=parse_field_multi_setting(multi),
                orientation=orientation,
                choices=choices,
                option_labels=option_labels,
                start_question=start_q,
                item_prefix=str(item.get("item_prefix", "Q") or "Q"),
                field_type="mcq" if is_mcq_field else "grid",
                fill_threshold=fill_thr,
                bubble_diameter_factor=float(item.get("bubble_diameter_factor",
                                                      tpl.get("bubbleDiameterFactor", 0.6)) or 0.6),
                local_alignment=bool(item.get("local_alignment",
                                              tpl.get("localGridAlignment", True))),
            ))

        # Strictly honor template's barcode_roi: null/absent means NO barcode on this sheet!
        barcode_roi = convert_corners(tpl.get("barcode_roi"))

    # Alignment config (scale anchors to target canvas)
    alignment_cfg = None
    raw_align = tpl.get("alignment") or tpl.get("fiducials")
    if isinstance(raw_align, dict) and raw_align.get("anchors"):
        scaled_anchors = []
        for a in raw_align["anchors"]:
            scaled_anchors.append({
                "x": float(a["x"]) * sx,
                "y": float(a["y"]) * sy,
                "expectedWidth": float(a.get("expectedWidth", 0.0) or 0.0) * sx,
                "expectedHeight": float(a.get("expectedHeight", 0.0) or 0.0) * sy,
                "solidity": float(a.get("solidity", 0.0) or 0.0),
            })
        alignment_cfg = {
            "mode": raw_align.get("mode", "ANCHORS"),
            "anchors": scaled_anchors,
            "search_radius": float(raw_align.get("searchRadius",
                                                 raw_align.get("search_radius", 48.0)) or 48.0) * max(sx, sy),
        }

    # Warn when any physical grid column is too narrow to reliably detect bubbles
    min_col_px = 10.0
    for f in fields:
        if f.roi and f.cols > 0:
            _fx, _fy, fw, _fh = f.roi
            col_w = fw / float(f.cols)
            if col_w < min_col_px:
                warnings.warn(
                    "Template field '%s': column width %.1fpx is too narrow "
                    "for %d columns. Bubbles may not be detected. "
                    "Redraw the ROI wider in the template designer."
                    % (f.name, col_w, f.cols),
                    stacklevel=2)

    answer_key = tpl.get("answerKey") or tpl.get("answer_key") or None
    if isinstance(answer_key, dict) and not answer_key:
        answer_key = None
    answer_keys = tpl.get("answerKeys") or tpl.get("answer_keys") or None
    if isinstance(answer_keys, dict) and not answer_keys:
        answer_keys = None

    return TemplateConfig(
        fields=fields,
        barcode_roi=barcode_roi,
        multi_bubble_mode="darkest" if template_allows_multiple(tpl) else "unique",
        canvas_size=(tw, th),
        alignment=alignment_cfg,
        color_dropout=str(tpl.get("colorDropout", tpl.get("color_dropout", "AUTO")) or "AUTO").upper(),
        local_grid_alignment=bool(tpl.get("localGridAlignment", True)),
        bubble_diameter_factor=float(tpl.get("bubbleDiameterFactor", 0.6) or 0.6),
        grading=tpl.get("grading"),
        answer_key=answer_key,
        answer_keys=answer_keys,
        paper_code_key=tpl.get("paperCodeKey") or tpl.get("paper_code_key"),
        export_column_order=list(tpl.get("exportColumnOrder") or tpl.get("export_column_order") or []),
        validation_rules=list(tpl.get("validation_rules") or []),
        fiducial_margin_mode=tpl.get("fiducial_margin_mode"),
    )


def load_template(path: str, target_size: Optional[Tuple[int, int]] = None
                  ) -> Tuple[List[FieldSpec], Optional[Tuple[int, int, int, int]], str]:
    """Load template JSON (backward-compatible wrapper around load_template_config)."""
    cfg = load_template_config(path, target_size=target_size)
    return cfg.fields, cfg.barcode_roi, cfg.multi_bubble_mode


def get_template_column_schema(template_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Derive dynamic table/export/validation columns solely from the given template
    (or DEFAULT_FIELDS when no template is supplied).
    """
    if template_path and os.path.exists(template_path):
        cfg = load_template_config(template_path, target_size=None)
        specs = cfg.fields
        has_barcode = cfg.barcode_roi is not None
        has_grading = bool(
            (cfg.grading and cfg.grading.get("enabled"))
            or cfg.answer_key
            or cfg.answer_keys
        )
        export_order = cfg.export_column_order
        mode = cfg.multi_bubble_mode
        canvas_size = cfg.canvas_size
    else:
        specs = DEFAULT_FIELDS
        has_barcode = True
        has_grading = False
        export_order = []
        mode = MULTI_BUBBLE_MODE
        canvas_size = TARGET_SIZE

    field_keys: List[str] = []
    field_labels: Dict[str, str] = {}
    grid_keys: List[str] = []
    ocr_keys: List[str] = []
    question_keys: List[str] = []
    has_mcq = False

    for s in specs:
        field_keys.append(s.key)
        field_labels[s.key] = s.name
        if s.roi and s.cols > 0:
            grid_keys.append(s.key)
        if s.hw_roi:
            ocr_keys.append(s.key)
        if s.orientation == "horizontal" and s.field_type == "mcq":
            has_mcq = True
            for i in range(s.rows):
                q_key = f"{s.item_prefix}{s.start_question + i}"
                question_keys.append(q_key)
                field_labels[q_key] = q_key

    if has_barcode:
        field_labels["barcode"] = "Barcode"
    if has_mcq:
        field_labels["answers"] = "Answers"
    if has_grading:
        for gk, gl in (("score", "Score"), ("correct", "Correct"),
                       ("wrong", "Wrong"), ("blank", "Blank"),
                       ("percentage", "Score %")):
            field_labels[gk] = gl
    field_labels["confidence"] = "Confidence"
    field_labels["file"] = "File"
    field_labels["status"] = "Status"
    field_labels["flags"] = "Flags"

    available: List[str] = list(field_keys)
    if has_barcode:
        available.append("barcode")
    if has_mcq:
        available.append("answers")
    if has_grading:
        available.extend(["score", "correct", "wrong", "blank", "percentage"])
    available.extend(["confidence", "file", "status", "flags"])
    for qk in question_keys:
        if qk not in available:
            available.append(qk)

    if export_order:
        default_cols = [c for c in export_order if c in available]
        for tail in ("file", "status", "flags"):
            if tail not in default_cols:
                default_cols.append(tail)
    else:
        default_cols = list(field_keys)
        if has_barcode:
            default_cols.append("barcode")
        if has_mcq:
            default_cols.append("answers")
        if has_grading:
            default_cols.append("score")
        default_cols.extend(["file", "status", "flags"])

    rule_fields = list(field_keys)
    if has_barcode:
        rule_fields.append("barcode")
    if has_grading:
        rule_fields.append("score")

    return {
        "field_keys": field_keys,
        "field_labels": field_labels,
        "grid_keys": grid_keys,
        "ocr_keys": ocr_keys,
        "question_keys": question_keys,
        "has_barcode": has_barcode,
        "has_mcq": has_mcq,
        "has_grading": has_grading,
        "available_columns": available,
        "default_columns": default_cols,
        "rule_fields": rule_fields,
        "multi_bubble_mode": mode,
        "canvas_size": canvas_size,
    }


# ===========================================================================
# 7. PIPELINE ORCHESTRATION + OUTPUTS
# ===========================================================================

def collect_images(target: str) -> List[str]:
    if os.path.isdir(target):
        paths: Set[str] = set()
        for pattern in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG", "*.bmp"):
            paths.update(glob.glob(os.path.join(target, pattern)))
        return sorted(paths)
    return [target]


def _evaluate_grading(
    result: Dict[str, Any],
    template_config: Optional[TemplateConfig],
) -> Optional[Dict[str, Any]]:
    """Grade MCQ answers against template answerKey / answerKeys when available."""
    if template_config is None:
        return None
    grading_cfg = template_config.grading or {}
    answer_key = template_config.answer_key
    answer_keys = template_config.answer_keys
    if not answer_key and not answer_keys:
        return None
    if grading_cfg and grading_cfg.get("enabled") is False and not (answer_key or answer_keys):
        return None

    # Resolve set-specific answer key via paper_code_key if present
    active_key: Optional[Dict[str, str]] = answer_key
    if answer_keys and template_config.paper_code_key:
        code_val = ""
        for f in result.get("fields", []):
            if f.get("key") == template_config.paper_code_key:
                code_val = str(f.get("omr_value", "") or "").strip()
                break
        if code_val and code_val in answer_keys:
            active_key = answer_keys[code_val]
    if not active_key:
        return None

    mcq_answers = result.get("mcq_answers") or {}
    if not mcq_answers:
        return None

    marks_correct = float(grading_cfg.get("marksPerCorrect", grading_cfg.get("marks_per_correct", 1.0)) or 1.0)
    neg_enabled = bool(grading_cfg.get("negativeMarking", grading_cfg.get("negative_marking", False)))
    neg_marks = float(grading_cfg.get("negativeMarksPerWrong", grading_cfg.get("negative_marks_per_wrong", 0.25)) or 0.25)

    correct = wrong = blank = multiple = 0
    details: Dict[str, Dict[str, Any]] = {}
    for raw_q, expected in active_key.items():
        q_num = str(raw_q).lstrip("Qq")
        actual = mcq_answers.get(q_num)
        if actual is None:
            actual = mcq_answers.get(str(raw_q))
        exp = str(expected or "").strip().upper()
        act = str(actual or "").strip().upper()
        if not act or act in ("#", "?"):
            blank += 1
            st = "BLANK"
        elif act == exp:
            correct += 1
            st = "CORRECT"
        else:
            wrong += 1
            st = "WRONG"
        details[str(raw_q)] = {"expected": exp, "actual": act or None, "status": st}

    total_q = len(active_key)
    score = correct * marks_correct - (wrong * neg_marks if neg_enabled else 0.0)
    max_score = total_q * marks_correct
    pct = round((score / max_score) * 100.0, 2) if max_score > 0 else 0.0
    return {
        "total_questions": total_q,
        "correct": correct,
        "wrong": wrong,
        "blank": blank,
        "multiple": multiple,
        "score": round(score, 2),
        "max_score": round(max_score, 2),
        "percentage": pct,
        "details": details,
    }


def _apply_builtin_template_rules(
    result: Dict[str, Any],
    template_config: Optional[TemplateConfig],
) -> None:
    """Apply validation_rules embedded in a template (e.g., marks_match)."""
    if not template_config or not template_config.validation_rules:
        return
    field_vals = {f["key"]: str(f.get("omr_value", "") or "") for f in result.get("fields", [])}
    flags: List[str] = result.setdefault("validation_flags", [])
    for rule in template_config.validation_rules:
        if rule.get("rule") == "marks_match":
            f_names = rule.get("fields") or []
            keys = [_key_from_name(fn) or fn for fn in f_names]
            vals = [field_vals.get(k, "") for k in keys if k in field_vals]
            if len(vals) >= 2 and len(set(vals)) > 1:
                flags.append(f"marks_match mismatch: {' vs '.join(f'{k}={field_vals[k]}' for k in keys if k in field_vals)}")
                result["status"] = "REVIEW_NEEDED"


def process_image(image_path: str, specs: List[FieldSpec],
                  barcode_roi: Optional[Tuple[int, int, int, int]],
                  args: argparse.Namespace,
                  ocr: DigitOCR,
                  template_config: Optional[TemplateConfig] = None) -> Dict[str, Any]:
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")

    raw_debug = image.copy() if args.debug_dir else None
    warped, alignment = align_sheet(image, args.target_size, debug=raw_debug,
                                    template_config=template_config)

    color_dropout = template_config.color_dropout if template_config else "AUTO"
    binary = isolate_black_ink(warped, color_dropout=color_dropout)
    debug = warped.copy()
    flags: List[str] = []

    has_barcode = barcode_roi is not None
    if barcode_roi is not None:
        barcode = decode_barcode(warped, barcode_roi, debug)
    else:
        barcode = {"value": None, "status": "DISABLED", "reason": "No barcode region in template"}

    fields: List[Dict[str, Any]] = []
    all_mcq_answers: Dict[str, Optional[str]] = {}
    all_prefixed_answers: Dict[str, Optional[str]] = {}
    for spec in specs:
        if not spec.roi or spec.cols == 0:
            continue
        record = read_bubble_grid(binary, spec, debug, args.fill_threshold,
                                  flags, partial_threshold=args.partial_threshold,
                                  dominance=args.partial_dominance,
                                  calibration=args.calibration, warped=warped,
                                  partial_ink_min=getattr(args, "partial_ink_min",
                                                          PARTIAL_INK_MIN),
                                  multi_bubble_mode=getattr(
                                      args, "multi_bubble_mode",
                                      MULTI_BUBBLE_MODE),
                                  color_dropout=color_dropout)
        if record["status"] != "OK":
            flags.append(f"{spec.key}: OMR grid requires review")
        if "answers" in record:
            all_mcq_answers.update(record["answers"])
        if "prefixed_answers" in record:
            all_prefixed_answers.update(record["prefixed_answers"])
        fields.append(record)

    ocr_channel = warped[:, :, 2] if (color_dropout == "RED" or _has_colored_grid(warped)) else cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    ocr_results = run_ocr(ocr_channel, specs, ocr, debug)

    ocr_by_key: Dict[str, Dict[str, Any]] = {}
    for spec in specs:
        if spec.hw_roi and spec.key in ocr_results:
            ocr_by_key[spec.key] = dict(ocr_results[spec.key])

    stem_digits = "".join(ch for ch in
                          os.path.splitext(os.path.basename(image_path))[0]
                          if ch in DIGITS)
    serial_entry: Optional[Dict[str, Any]] = None
    for spec in specs:
        if spec.hw_roi and ("serial" in spec.key.lower() or "serial" in spec.name.lower()):
            entry = ocr_by_key.get(spec.key, {"value": "", "status": "NO_OCR"})
            if len(stem_digits) == 6 and entry.get("value") != stem_digits:
                entry["ocr_value"] = entry.get("value", "")
                entry["ocr_confidence"] = entry.get("confidence", 0.0)
                entry["value"] = stem_digits
                entry["status"] = "FILENAME_FALLBACK"
                entry["note"] = (f"OCR read '{entry['ocr_value']}' "
                                 f"(conf={entry['ocr_confidence']}); "
                                 "used 6-digit image filename")
            if serial_entry is None:
                serial_entry = entry

    if serial_entry is None:
        serial_entry = ocr_by_key.get("printed_serial", {"value": "", "status": "NO_OCR"})

    template_columns = [spec.key for spec in specs]
    field_labels = {spec.key: spec.name for spec in specs}
    confs = [float(f.get("confidence", 1.0)) for f in fields]
    overall_conf = round(float(np.mean(confs)), 3) if confs else 1.0

    result: Dict[str, Any] = {
        "image": os.path.abspath(image_path),
        "status": "REVIEW_NEEDED" if flags else "OK",
        "confidence": overall_conf,
        "alignment": alignment,
        "barcode": barcode,
        "has_barcode": has_barcode,
        "has_mcq": bool(all_mcq_answers),
        "template_columns": template_columns,
        "field_labels": field_labels,
        "printed_serial": serial_entry,
        "ocr_by_key": ocr_by_key,
        "fields": fields,
        "validation_flags": flags,
    }
    if all_mcq_answers:
        result["mcq_answers"] = all_mcq_answers
        result["prefixed_mcq_answers"] = all_prefixed_answers

    grading = _evaluate_grading(result, template_config)
    result["has_grading"] = grading is not None
    if grading is not None:
        result["grading"] = grading

    _apply_builtin_template_rules(result, template_config)

    if args.debug_dir or args.calibration:
        os.makedirs(args.debug_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(image_path))[0]
        if raw_debug is not None and args.calibration:
            cv2.imwrite(os.path.join(args.debug_dir, f"{base}_raw_anchors.jpg"), raw_debug)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_debug.jpg"), debug)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_warped.jpg"), warped)
        cv2.imwrite(os.path.join(args.debug_dir, f"{base}_black_ink.jpg"), binary)
    return result


def _question_order(question: Any) -> Tuple[int, str]:
    s = str(question).lstrip("Qq")
    try:
        return (0, f"{int(s):06d}")
    except (TypeError, ValueError):
        return (1, str(question))


def extract_result_columns(result: Dict[str, Any]) -> Dict[str, str]:
    """
    Build a flat column_key -> string mapping from a scan result, driven
    entirely by the template fields present in the result.
    """
    values: Dict[str, str] = {}
    for f in result.get("fields", []):
        values[f["key"]] = str(f.get("omr_value", "") or "")

    for k, entry in result.get("ocr_by_key", {}).items():
        val = str(entry.get("value", "") or "")
        values[k] = val
        if "serial" in k.lower() and "serial" not in values:
            values["serial"] = val

    if "serial" not in values:
        ps = result.get("printed_serial", {}) or {}
        if ps.get("value"):
            values["serial"] = str(ps.get("value", "") or "")

    if result.get("has_barcode", True):
        bc = result.get("barcode") or {}
        if bc.get("status") != "DISABLED":
            values["barcode"] = str(bc.get("value") or "UNREADABLE_BARCODE")

    answers = result.get("mcq_answers") or {}
    if answers:
        values["answers"] = " ".join(
            f"{q}:{answers[q]}"
            for q in sorted(answers, key=_question_order)
            if answers.get(q) not in (None, "")
        )
        for q, ans in answers.items():
            values[str(q)] = "" if ans is None else str(ans)
            values[f"Q{q}"] = "" if ans is None else str(ans)
    for pq, ans in (result.get("prefixed_mcq_answers") or {}).items():
        values[str(pq)] = "" if ans is None else str(ans)

    grading = result.get("grading")
    if isinstance(grading, dict):
        values["score"] = f"{grading.get('score', 0)}/{grading.get('max_score', 0)}"
        values["correct"] = str(grading.get("correct", 0))
        values["wrong"] = str(grading.get("wrong", 0))
        values["blank"] = str(grading.get("blank", 0))
        values["percentage"] = f"{grading.get('percentage', 0)}%"

    values["confidence"] = f"{float(result.get('confidence', 1.0)) * 100:.0f}%"
    values["file"] = os.path.basename(result.get("image", "") or "")
    values["status"] = str(result.get("status", "") or "")
    values["flags"] = "; ".join(result.get("validation_flags", []) or [])
    return values


def summary_line(result: Dict[str, Any], include_flags: bool = True) -> str:
    """Compact pipe-delimited row built dynamically from the template's fields."""
    col_map = extract_result_columns(result)
    tpl_cols = result.get("template_columns")
    if tpl_cols is None:
        tpl_cols = [f["key"] for f in result.get("fields", [])]

    ordered_keys: List[str] = list(tpl_cols)
    if result.get("has_barcode") and "barcode" not in ordered_keys:
        ordered_keys.append("barcode")
    if result.get("has_mcq") and "answers" not in ordered_keys:
        ordered_keys.append("answers")
    if result.get("has_grading") and "score" not in ordered_keys:
        ordered_keys.append("score")
    if include_flags:
        ordered_keys.append("flags")

    return "|".join(col_map.get(k, "") for k in ordered_keys)


# ===========================================================================
# 8. VALIDATION RULES - shared by the CLI and the CustomTkinter GUI
# ===========================================================================

RULE_FIELD_CHOICES = (
    "printed_serial", "answer_book_code", "subject_code", "marks_examiner",
    "marks_checking_asst", "examiner_id", "barcode",
)
CONDITION_OPS = ("equals", "not_equals", "contains", "in", "starts_with",
                 "ends_with", ">", ">=", "<", "<=")


def load_rules(path: str) -> Dict[str, Any]:
    """Load a rules JSON file created by the GUI validation editor."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("Rules file must contain a JSON object")
    return data


def _compare(actual: Any, op: str, expected: Any) -> bool:
    """Small comparison helper used by field rules and conditions."""
    op = str(op or "equals").strip().lower()
    a, e = str(actual or ""), str(expected or "")
    if op in ("equals", "=", "==", "is"):
        return a == e
    if op in ("not_equals", "!=", "is_not"):
        return a != e
    if op in ("contains", "has"):
        return e in a
    if op in ("not_contains",):
        return e not in a
    if op == "in":
        return a in [part.strip() for part in e.split(",")]
    if op == "starts_with":
        return a.startswith(e)
    if op == "ends_with":
        return a.endswith(e)
    if op == "empty":
        return not a
    if op == "not_empty":
        return bool(a)
    try:
        ai, ei = float(a), float(e)
    except (TypeError, ValueError):
        return False
    if op in (">", "gt"):
        return ai > ei
    if op in (">=", "gte"):
        return ai >= ei
    if op in ("<", "lt"):
        return ai < ei
    if op in ("<=", "lte"):
        return ai <= ei
    return False


def apply_rules(result: Dict[str, Any], rules: Dict[str, Any]) -> Dict[str, Any]:
    """Apply GUI-defined field rules, conditions and row flags to one result."""
    flags: List[str] = list(result.get("validation_flags") or [])

    values: Dict[str, str] = {
        f["key"]: str(f.get("omr_value", "") or "")
        for f in result.get("fields", [])
    }
    for key, entry in result.get("ocr_by_key", {}).items():
        values[key] = str(entry.get("value", "") or "")
    barcode = (result.get("barcode", {}) or {}).get("value")
    values["barcode"] = str(barcode or "")
    serial = result.get("printed_serial", {}) or {}

    for rule in rules.get("field_rules", []) or []:
        if not rule.get("enabled", True):
            continue
        key = str(rule.get("field", "") or "")
        if not key:
            continue
        val = values.get(key, "")
        label = str(rule.get("label", "") or key)
        if rule.get("required") and not val:
            flags.append(f"{label}: required value is empty")
            continue
        if not val:
            continue
        expected = str(rule.get("expected", "") or "")
        if expected and not _compare(val, "equals", expected):
            flags.append(f"{label}: expected {expected}, got {val}")
        allowed = str(rule.get("allowed", "") or "").strip()
        if allowed:
            bad = [ch for ch in val if ch not in allowed and ch != "?"]
            if bad:
                flags.append(f"{label}: digit(s) {''.join(bad)} outside allowed "
                             f"set '{allowed}' (got {val})")
        try:
            min_len = int(rule.get("min_length") or 0)
            max_len = int(rule.get("max_length") or 0)
        except (TypeError, ValueError):
            min_len = max_len = 0
        digits_only = val.replace("?", "")
        if min_len and len(digits_only) < min_len:
            flags.append(f"{label}: needs at least {min_len} digits (got {val})")
        if max_len and len(digits_only) > max_len:
            flags.append(f"{label}: allows at most {max_len} digits (got {val})")
        if val.isdigit():
            try:
                lo, hi = rule.get("min_value"), rule.get("max_value")
                if lo not in (None, "") and int(val) < int(lo):
                    flags.append(f"{label}: below minimum {lo} (got {val})")
                if hi not in (None, "") and int(val) > int(hi):
                    flags.append(f"{label}: above maximum {hi} (got {val})")
            except (TypeError, ValueError):
                pass

    for cond in rules.get("conditions", []) or []:
        if not cond.get("enabled", True):
            continue
        if_field = str(cond.get("if_field", "") or "")
        if not if_field:
            continue
        if_value = str(cond.get("if_value", "") or "")
        if not _compare(values.get(if_field, ""), cond.get("if_op", "equals"), if_value):
            continue
        then_field = str(cond.get("then_field", "") or "")
        then_op = cond.get("then_op", "equals")
        then_value = str(cond.get("then_value", "") or "")
        if not then_field:
            continue
        if not _compare(values.get(then_field, ""), then_op, then_value):
            message = str(cond.get("message", "") or "").strip()
            if not message:
                message = (f"{if_field}={values.get(if_field, '')} requires "
                           f"{then_field} {then_op} {then_value} "
                           f"(got {values.get(then_field, '')})")
            flags.append(message)

    row_flags = rules.get("row_flags", {}) or {}
    if row_flags.get("barcode_unreadable") and not barcode:
        flags.append("barcode: unreadable")
    if row_flags.get("serial_fallback") and serial.get("status") == "FILENAME_FALLBACK":
        flags.append("serial: OCR disagreed; used filename fallback")
    if row_flags.get("serial_low_confidence"):
        try:
            limit = float(row_flags.get("serial_min_confidence", 0.8))
            conf = float(serial.get("ocr_confidence", serial.get("confidence", 1.0)))
            if conf < limit:
                flags.append(f"serial: OCR confidence {conf:.2f} below {limit:.2f}")
        except (TypeError, ValueError):
            pass

    seen: Set[str] = set()
    unique: List[str] = []
    for flag in flags:
        if flag not in seen:
            seen.add(flag)
            unique.append(flag)
    result["validation_flags"] = unique
    result["status"] = "REVIEW_NEEDED" if unique else "OK"
    return result


def _find_serial_value(result: Dict[str, Any]) -> str:
    """Look up a serial-like value from OCR fields or printed_serial."""
    for key, entry in result.get("ocr_by_key", {}).items():
        if "serial" in key.lower():
            val = str(entry.get("value", "") or "")
            if val:
                return val
    serial = result.get("printed_serial", {}) or {}
    return str(serial.get("value", "") or "")


def apply_cross_result_rules(results: List[Dict[str, Any]],
                             rules: Dict[str, Any]) -> None:
    """Rules that need the whole batch (currently duplicate-serial detection)."""
    if not (rules.get("row_flags", {}) or {}).get("duplicate_serial"):
        return
    counts: Dict[str, int] = {}
    for result in results:
        serial = _find_serial_value(result)
        if serial:
            counts[serial] = counts.get(serial, 0) + 1
    for result in results:
        serial = _find_serial_value(result)
        if serial and counts.get(serial, 0) > 1:
            flag = f"serial: {serial} appears on {counts[serial]} sheets"
            flags = result.setdefault("validation_flags", [])
            if flag not in flags:
                flags.append(flag)
            result["status"] = "REVIEW_NEEDED"


def scan_folder(target: str, *, template: Optional[str] = None,
                rules: Optional[str] = None,
                target_size: Optional[Tuple[int, int]] = None,
                fill_threshold: float = FILL_THRESHOLD,
                partial_threshold: float = PARTIAL_THRESHOLD,
                partial_dominance: float = PARTIAL_DOMINANCE,
                partial_ink_min: float = PARTIAL_INK_MIN,
                ocr_backend: str = "easyocr", ocr_gpu: bool = False,
                debug_dir: str = "", calibration: bool = False,
                progress: Optional[Any] = None,
                on_result: Optional[Any] = None
                ) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Programmatic entry point used by the GUI (and the CLI)."""
    images = collect_images(target)
    if not images:
        return [], [f"No images found at: {target}"]

    template_config: Optional[TemplateConfig] = None
    if template:
        template_config = load_template_config(template, target_size=target_size)
        specs = template_config.fields
        barcode_roi = template_config.barcode_roi
        eff_target_size = template_config.canvas_size
        multi_mode = template_config.multi_bubble_mode
    else:
        specs = DEFAULT_FIELDS
        barcode_roi = DEFAULT_BARCODE_ROI
        eff_target_size = tuple(target_size) if target_size else TARGET_SIZE
        multi_mode = MULTI_BUBBLE_MODE

    args = argparse.Namespace(
        target_size=eff_target_size, fill_threshold=fill_threshold,
        partial_threshold=partial_threshold, partial_dominance=partial_dominance,
        partial_ink_min=partial_ink_min,
        multi_bubble_mode=multi_mode,
        debug_dir=debug_dir, calibration=calibration, no_debug=not debug_dir)

    rule_set: Optional[Dict[str, Any]] = None
    if rules:
        rule_set = load_rules(rules)

    ocr = DigitOCR(ocr_backend, use_gpu=ocr_gpu)
    results: List[Dict[str, Any]] = []
    errors: List[str] = []
    for index, path in enumerate(images, 1):
        if progress:
            progress(index, len(images), os.path.basename(path))
        try:
            result = process_image(path, specs, barcode_roi, args, ocr,
                                   template_config=template_config)
            if rule_set:
                apply_rules(result, rule_set)
            results.append(result)
            if on_result:
                on_result(index, len(images), result)
        except Exception as exc:
            errors.append(f"{os.path.basename(path)}: {exc}")
    if rule_set and results:
        apply_cross_result_rules(results, rule_set)
    return results, errors


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="OMR sheet reader -> TXT (+ optional JSON) + debug image")
    p.add_argument("target", nargs="?", default="14277",
                   help="Image file or folder of images (default: 14277)")
    p.add_argument("--json-output", default=None,
                   help="Optional JSON result path (JSON is not written by default)")
    p.add_argument("--txt-output", default="omr_results.txt", help="TXT summary path")
    p.add_argument("--template", default=None,
                   help="Optional ROI template JSON (uses template canvas size unless --target-size is given)")
    p.add_argument("--rules", default=None,
                   help="Optional validation rules JSON created by the GUI")
    p.add_argument("--target-size", nargs=2, type=int, default=None,
                   metavar=("W", "H"), help="Normalized canvas size (default: template canvas or 1000 2400)")
    p.add_argument("--fill-threshold", type=float, default=FILL_THRESHOLD,
                   help=f"Main fill-ratio threshold (default: {FILL_THRESHOLD})")
    p.add_argument("--partial-threshold", type=float, default=PARTIAL_THRESHOLD,
                   help="Binary fill ratio for faint marks (default: "
                        f"{PARTIAL_THRESHOLD})")
    p.add_argument("--partial-dominance", type=float, default=PARTIAL_DOMINANCE,
                   help="Factor by which a mark must beat the runner-up "
                        f"(default: {PARTIAL_DOMINANCE})")
    p.add_argument("--partial-ink-min", type=float, default=PARTIAL_INK_MIN,
                   help="Minimum red-channel darkness for a partial pencil mark "
                        f"(default: {PARTIAL_INK_MIN})")
    p.add_argument("--ocr-backend", choices=("easyocr", "paddleocr", "none"),
                   default="easyocr", help="OCR backend (default: easyocr)")
    p.add_argument("--ocr-gpu", action="store_true", help="Use GPU for easyocr")
    p.add_argument("--debug-dir", default="omr_debug", help="Debug image folder")
    p.add_argument("--no-debug", action="store_true", help="Disable debug images")
    p.add_argument("--calibration", action="store_true",
                   help="Draw row numbers and raw fiducial/timing-bar markers")
    p.add_argument("--quiet", action="store_true",
                   help="Do not print the full JSON object to stdout")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.no_debug:
        args.debug_dir = ""
    if args.calibration and not args.debug_dir:
        args.debug_dir = "omr_debug"

    if args.template:
        print(f"[INFO] Using template: {args.template}")
    if args.rules:
        print(f"[INFO] Using validation rules: {args.rules}")

    def _progress(index: int, total: int, name: str) -> None:
        print(f"[INFO] Scanning {index}/{total}: {name}")

    results, errors = scan_folder(
        args.target, template=args.template, rules=args.rules,
        target_size=tuple(args.target_size) if args.target_size else None,
        fill_threshold=args.fill_threshold,
        partial_threshold=args.partial_threshold,
        partial_dominance=args.partial_dominance,
        partial_ink_min=args.partial_ink_min,
        ocr_backend=args.ocr_backend, ocr_gpu=args.ocr_gpu,
        debug_dir=args.debug_dir, calibration=args.calibration,
        progress=_progress if not args.quiet else None)
    for error in errors:
        print(f"[ERROR] {error}", file=sys.stderr)

    if not results:
        return 1

    for result in results:
        print(f"[INFO] {os.path.basename(result['image'])} -> {result['status']} | "
              f"{summary_line(result)}")

    payload: Any = results[0] if len(results) == 1 else results
    if args.json_output:
        with open(args.json_output, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)
    with open(args.txt_output, "w", encoding="utf-8") as fh:
        for result in results:
            fh.write(summary_line(result, include_flags=False) + "\n")

    ok_count = sum(1 for r in results if r["status"] == "OK")
    print(f"[SUMMARY] {ok_count}/{len(results)} OK, "
          f"{len(results) - ok_count} REVIEW_NEEDED, {len(errors)} error(s)")
    suffix = f" | JSON: {args.json_output}" if args.json_output else ""
    print(f"[SUCCESS] TXT: {args.txt_output}{suffix} ({len(results)} sheet(s))")
    if not args.quiet:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())