"""
KEYWORD / FOLDER-NAME ANNOTATOR  v3 — maximum accuracy
=======================================================

Usage:
    python auto_annotate.py <Products folder> [--output DIR] [--in-place [--overwrite]]

Folder structure:
    Products/
        Hillbilly Hooch/   ← folder name = keyword
            image1.jpg
            image2.jpg

The script finds the FOLDER NAME on each image using OCR and writes a
YOLO annotation bounding box around that text.

Match strategy (applied in order, stops at first success):
  1. Full phrase — exact/fuzzy match of the complete keyword
  2. Sliding window — combine 2-N adjacent OCR boxes and match
  3. Multi-word spatial — match each keyword word individually, then
     combine their boxes (handles stacked / split text)
  4. Partial keyword — match the best single significant word
  5. Token-set — any subset of keyword words found in one OCR result
  6. Preprocessing fallbacks — CLAHE, invert, sharpen, upscale,
     gamma, bilateral, per-channel; repeat strategies 1-5 on each
"""

import argparse
import csv
import re
import itertools
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from rapidfuzz import fuzz

sys.path.insert(0, str(Path(__file__).resolve().parent))
from beviq.core import safety  # noqa: E402
from beviq.core.image_io import read_image, write_image  # noqa: E402
from beviq.core.settings import workspace_dir  # noqa: E402


# ============================================================
# CONFIG
# ============================================================

# Input/output folders come from the command line, e.g.
#   python auto_annotate.py "D:\Products"                 -> labels in a separate output folder
#   python auto_annotate.py "D:\Products" --in-place      -> beside images, existing labels kept

OCR_LANGUAGES = ["en"]
USE_GPU = False

# Primary pass thresholds
MATCH_THRESHOLD          = 70   # full phrase / multi-word
MATCH_THRESHOLD_PARTIAL  = 65   # single-word / token-set fallback

# OCR confidence filters
OCR_CONFIDENCE          = 0.15  # primary pass
OCR_CONFIDENCE_FALLBACK = 0.08  # preprocessing fallback passes

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Multi-word spatial matching
MAX_VERTICAL_DISTANCE_RATIO   = 6.0   # allow words on separate lines
MAX_HORIZONTAL_DISTANCE_RATIO = 5.0

# Sliding-window: max OCR boxes to combine at once
MAX_WINDOW_SIZE = 5

# Partial keyword: minimum chars a word must have to be used alone
MIN_PARTIAL_WORD_LEN = 4

# Max keyword-word candidates to keep per word during multi-word search
MAX_CANDIDATES_PER_WORD = 8

# Speed limits (CPU): shrink big photos for OCR; cap fallback time per image.
MAX_OCR_SIDE = 1600
FALLBACK_TIME_BUDGET = 60  # seconds


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize(text: str) -> str:
    """Lowercase, strip punctuation/accents, collapse whitespace."""
    text = str(text).lower()
    # smart quotes / dashes
    text = (text
            .replace("\u2019", "'").replace("\u2018", "'")
            .replace("\u2013", "-").replace("\u2014", "-"))
    # remove everything that isn't a-z, 0-9
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def sig_words(keyword: str) -> list:
    """Return significant (long enough) words from a keyword."""
    return [w for w in normalize(keyword).split() if len(w) >= MIN_PARTIAL_WORD_LEN]


# ============================================================
# FUZZY SCORING  — uses all four rapidfuzz scorers
# ============================================================

def score(a: str, b: str) -> float:
    """Best fuzzy score (all scorers) — used for partial/subset strategies."""
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if not long_enough(a, b):
        # A fragment such as 'E', 'ra' or 'ona' is not the brand name, even though
        # partial_ratio scores it 100 and plain ratio up to 67 against 'corona'.
        return 0.0
    return max(
        fuzz.ratio(a, b),
        fuzz.partial_ratio(a, b),
        fuzz.token_sort_ratio(a, b),
        fuzz.token_set_ratio(a, b),
    )


def long_enough(a: str, b: str) -> bool:
    """The shorter text must have >= 3 characters and >= 60% of the longer one's."""
    short, longer = sorted((a.replace(" ", ""), b.replace(" ", "")), key=len)
    return len(short) >= max(3, (len(longer) * 3 + 4) // 5)


def strict_score(a: str, b: str) -> float:
    """
    Strict fuzzy score (no partial-ratio/token-set bonus).
    Used in strategy 1 so a short OCR fragment like 'OOCH' cannot claim
    a 100 % match for the keyword 'Hillbilly Hooch' via substring boost.
    """
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    return max(fuzz.ratio(a, b), fuzz.token_sort_ratio(a, b))


# ============================================================
# OCR BOX HELPERS
# ============================================================

def poly_to_xyxy(polygon) -> tuple:
    xs = [int(p[0]) for p in polygon]
    ys = [int(p[1]) for p in polygon]
    return min(xs), min(ys), max(xs), max(ys)


def union_boxes(boxes: list) -> tuple:
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def box_cy(box) -> float:
    return (box[1] + box[3]) / 2.0


def box_cx(box) -> float:
    return (box[0] + box[2]) / 2.0


def box_h(box) -> float:
    return max(1, box[3] - box[1])


def box_w(box) -> float:
    return max(1, box[2] - box[0])


def clamp_box(box, w, h):
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, w - 1))
    y1 = max(0, min(y1, h - 1))
    x2 = max(0, min(x2, w - 1))
    y2 = max(0, min(y2, h - 1))
    return x1, y1, x2, y2


# ============================================================
# IMAGE PREPROCESSING VARIANTS
# ============================================================

def preprocess_variants(img):
    """
    Yield (label, image) tuples for fallback OCR passes.
    Targets: low contrast, dark labels, blurry, small text,
             light text on dark, individual colour channels.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]

    # 1. CLAHE — faded / low-contrast labels
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    yield "clahe", cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

    # 2. Inverted — white/light text on dark background
    yield "invert", cv2.cvtColor(cv2.bitwise_not(gray), cv2.COLOR_GRAY2BGR)

    # 3. Sharpened
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    yield "sharp", cv2.filter2D(img, -1, kernel)

    # 4. Bilateral filter — noise removal, edge preservation (helps script fonts)
    yield "bilateral", cv2.bilateralFilter(img, 9, 75, 75)

    # 5. Gamma 1.8 — brighten dark areas
    lut = np.array([min(255, int((i / 255.0) ** (1/1.8) * 255)) for i in range(256)],
                   dtype=np.uint8)
    yield "gamma", cv2.LUT(img, lut)

    # 6. Gamma 0.5 — darken (helps over-exposed labels)
    lut2 = np.array([min(255, int((i / 255.0) ** 2.0 * 255)) for i in range(256)],
                    dtype=np.uint8)
    yield "dark", cv2.LUT(img, lut2)

    # 7. Red channel alone (some labels have coloured text that pops in one channel)
    yield "red_ch",   cv2.cvtColor(img[:,:,2], cv2.COLOR_GRAY2BGR)
    yield "green_ch", cv2.cvtColor(img[:,:,1], cv2.COLOR_GRAY2BGR)
    yield "blue_ch",  cv2.cvtColor(img[:,:,0], cv2.COLOR_GRAY2BGR)

    # 8. Upscale 2× — small thumbnails
    if max(h, w) < 900:
        up = cv2.resize(img, (w*2, h*2), interpolation=cv2.INTER_CUBIC)
        yield "upscale2x", up

    # 9. Upscale 3× — very small thumbnails
    if max(h, w) < 400:
        up3 = cv2.resize(img, (w*3, h*3), interpolation=cv2.INTER_CUBIC)
        yield "upscale3x", up3

    # 10. Otsu threshold — high contrast B&W
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    yield "otsu", cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)

    # 11. Otsu inverted
    yield "otsu_inv", cv2.cvtColor(cv2.bitwise_not(otsu), cv2.COLOR_GRAY2BGR)


# ============================================================
# RUN OCR
# ============================================================

def run_ocr(reader, img_bgr, conf_threshold, paragraph=False):
    """
    Run EasyOCR on a BGR ndarray.
    Returns list of {box, text, confidence}.
    """
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    raw = reader.readtext(rgb, detail=1, paragraph=paragraph)
    items = []
    for item in raw:
        if len(item) != 3:
            continue
        polygon, text, conf = item
        if float(conf) < conf_threshold:
            continue
        items.append({
            "box":        poly_to_xyxy(polygon),
            "text":       text,
            "confidence": float(conf),
        })
    return items


def scale_boxes(items, sx, sy):
    """Scale box coordinates by (sx, sy)."""
    for it in items:
        x1, y1, x2, y2 = it["box"]
        it["box"] = (int(x1*sx), int(y1*sy), int(x2*sx), int(y2*sy))


# ============================================================
# STRATEGY 1 — full phrase match
# ============================================================

def strategy_full_phrase(items, keyword, threshold):
    """
    Check each OCR result as a whole phrase against the keyword using
    strict_score (ratio + token_sort only — no partial/token-set bonus).

    This prevents a short OCR fragment like 'OOCH' from scoring 100 for
    'Hillbilly Hooch' via partial_ratio substring magic.  Short fragments
    are rescued by the sliding-window and token-set strategies instead.
    """
    kw   = normalize(keyword)
    best = None

    for it in items:
        s = strict_score(kw, it["text"])
        if s >= threshold:
            if best is None or s > best["score"]:
                best = {"box": it["box"], "score": s, "matched_text": it["text"]}

    return [best] if best else []


# ============================================================
# STRATEGY 2 — sliding window over adjacent OCR boxes
# ============================================================

def strategy_sliding_window(items, keyword, image_w, threshold):
    """
    Combine N consecutive OCR boxes (sorted left-to-right, top-to-bottom)
    and check if the combined text matches the keyword.
    Handles cases where the brand is split across many small OCR hits.
    """
    if len(items) < 2:
        return []

    kw_words = normalize(keyword).split()
    window_size = min(MAX_WINDOW_SIZE, max(2, len(kw_words) + 1))

    # Sort by reading order (top→bottom, left→right)
    sorted_items = sorted(items, key=lambda it: (box_cy(it["box"]) // 30, box_cx(it["box"])))

    best = None

    for n in range(2, window_size + 1):
        for start in range(len(sorted_items) - n + 1):
            window = sorted_items[start:start + n]

            # Skip if boxes span too much of the image width (probably unrelated)
            combined = union_boxes([it["box"] for it in window])
            if box_w(combined) > image_w * 0.95:
                continue

            combined_text = " ".join(it["text"] for it in window)
            s = strict_score(normalize(keyword), combined_text)

            if s >= threshold:
                if best is None or s > best["score"]:
                    best = {
                        "box":          combined,
                        "score":        s,
                        "matched_text": combined_text,
                    }

    return [best] if best else []


# ============================================================
# STRATEGY 3 — multi-word spatial match
# ============================================================

def strategy_multiword(items, keyword, image_w, image_h, threshold):
    """
    Find the best OCR candidate for each keyword word individually,
    then verify that all chosen boxes are spatially consistent
    (same line or stacked lines — not scattered across the image).
    """
    kw_words = normalize(keyword).split()
    if len(kw_words) < 2:
        return []

    # For every keyword word, collect up to MAX_CANDIDATES_PER_WORD matches.
    # Use a lower per-word threshold (58) so garbled OCR like "HILIBIIIY"
    # can still match "hillbilly" (~65%) and contribute to the union box.
    WORD_THRESHOLD = min(threshold, 58)
    word_candidates = []
    for kword in kw_words:
        matches = []
        for idx, it in enumerate(items):
            s = score(kword, it["text"])
            if s >= WORD_THRESHOLD:
                matches.append({"idx": idx, "box": it["box"],
                                "text": it["text"], "score": s})
        matches.sort(key=lambda x: x["score"], reverse=True)
        if not matches:
            return []
        word_candidates.append(matches[:MAX_CANDIDATES_PER_WORD])

    best = None

    def recurse(wi, selected):
        nonlocal best
        if wi == len(kw_words):
            boxes    = [s["box"] for s in selected]
            avg_sc   = sum(s["score"] for s in selected) / len(selected)
            combined = union_boxes(boxes)
            # Penalise if the combined box covers > 40 % of image
            area_ratio = ((combined[2]-combined[0]) * (combined[3]-combined[1])
                          / max(1, image_w * image_h))
            final_sc = avg_sc - (15 if area_ratio > 0.40 else 0)
            if best is None or final_sc > best["score"]:
                best = {
                    "box":          combined,
                    "score":        final_sc,
                    "matched_text": " ".join(s["text"] for s in selected),
                }
            return

        for cand in word_candidates[wi]:
            # Avoid reusing the same OCR box
            if any(cand["idx"] == s["idx"] for s in selected):
                continue

            if selected:
                prev  = selected[-1]["box"]
                curr  = cand["box"]
                h_ref = max(box_h(prev), box_h(curr))
                v_dist = abs(box_cy(curr) - box_cy(prev))
                h_dist = abs(box_cx(curr) - box_cx(prev))
                if v_dist > h_ref * MAX_VERTICAL_DISTANCE_RATIO:
                    continue
                if h_dist > image_w * MAX_HORIZONTAL_DISTANCE_RATIO:
                    continue

            recurse(wi + 1, selected + [cand])

    recurse(0, [])
    return [best] if best else []


# ============================================================
# STRATEGY 4 — partial / single-word fallback
# ============================================================

def strategy_partial(items, keyword, threshold):
    """
    Try every significant single word from the keyword.
    Also try every pair of significant words.
    Returns the match with the highest score.
    """
    words = sig_words(keyword)
    if not words:
        return []

    best = None

    # --- single words ---
    for kword in words:
        for it in items:
            s = score(kword, it["text"])
            if s >= threshold:
                if best is None or s > best["score"]:
                    best = {"box": it["box"], "score": s,
                            "matched_text": it["text"]}

    # --- pairs of significant words (consecutive in keyword) ---
    for i in range(len(words) - 1):
        pair = words[i] + " " + words[i+1]
        for it in items:
            s = score(pair, it["text"])
            if s >= threshold:
                if best is None or s > best["score"]:
                    best = {"box": it["box"], "score": s,
                            "matched_text": it["text"]}

    return [best] if best else []


# ============================================================
# STRATEGY 5 — token-set subset match
# ============================================================

def strategy_token_set(items, keyword, threshold):
    """
    Check if any OCR result is a subset of keyword words (or vice-versa)
    using rapidfuzz token_set_ratio.
    Useful when the label shows a portion of a long brand name.
    """
    kw = normalize(keyword)
    best = None
    for it in items:
        text = normalize(it["text"])
        if not text or not any(long_enough(word, kw_word)
                               for word in text.split() for kw_word in kw.split()):
            continue
        s = fuzz.token_set_ratio(kw, text)
        if s >= threshold:
            if best is None or s > best["score"]:
                best = {"box": it["box"], "score": s,
                        "matched_text": it["text"]}
    return [best] if best else []


# ============================================================
# MASTER FIND FUNCTION
# ============================================================

def find_keyword(items, keyword, image_w, image_h,
                 threshold=MATCH_THRESHOLD,
                 partial_threshold=MATCH_THRESHOLD_PARTIAL):
    """
    Run all 5 strategies in order; return on first success.
    """
    if not items or not normalize(keyword):
        return []

    # Strategy 1 — full phrase
    result = strategy_full_phrase(items, keyword, threshold)
    if result:
        return result

    # Strategy 2 — sliding window
    result = strategy_sliding_window(items, keyword, image_w, threshold)
    if result:
        return result

    # Strategy 3 — multi-word spatial (only for multi-word keywords)
    if len(normalize(keyword).split()) > 1:
        result = strategy_multiword(items, keyword, image_w, image_h, threshold)
        if result:
            return result

    # Strategy 4 — partial word fallback
    result = strategy_partial(items, keyword, partial_threshold)
    if result:
        return result

    # Strategy 5 — token-set subset
    result = strategy_token_set(items, keyword, partial_threshold)
    if result:
        return result

    return []


# ============================================================
# DRAW VISUAL ANNOTATION
# ============================================================

def draw_box(image, box, label, score_val):
    x1, y1, x2, y2 = box
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 4)

    text  = f"{label} {score_val:.0f}%"
    font  = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.75
    thick = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thick)
    label_y = max(th + 10, y1)

    cv2.rectangle(image,
                  (x1, label_y - th - 10),
                  (x1 + tw + 10, label_y + baseline),
                  (0, 0, 255), -1)
    cv2.putText(image, text, (x1 + 5, label_y - 5),
                font, scale, (255, 255, 255), thick, cv2.LINE_AA)


# ============================================================
# MAIN
# ============================================================

def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="OCR keyword annotator: finds each brand-folder name on its images "
                    "and writes YOLO labels. Original images and labels are never "
                    "changed unless --in-place is given.")
    parser.add_argument("input", help="Root folder containing one sub-folder per brand")
    parser.add_argument("--output", help="Output folder (default: <workspace>/auto_annotate/"
                                         "<input name>_<timestamp>)")
    parser.add_argument("--in-place", action="store_true",
                        help="Write labels next to the images. Existing labels are kept "
                             "unless --overwrite is also given.")
    parser.add_argument("--overwrite", action="store_true",
                        help="With --in-place: replace existing labels (each is backed up first)")
    parser.add_argument("--write-empty", action="store_true",
                        help="Also write empty label files for images where nothing was found")
    parser.add_argument("--gpu", action="store_true", help="Run EasyOCR on the GPU")
    parser.add_argument("--no-visuals", action="store_true", help="Skip annotated preview images")
    return parser.parse_args(argv)


def _class_list(input_root, class_folders):
    """Use the dataset's classes.txt when present so class IDs never shift."""
    classes_file = input_root / "classes.txt"
    if classes_file.is_file():
        names = [line.strip() for line in
                 classes_file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        return names, True
    return [f.name for f in class_folders], False


def ocr_image(reader, img, keyword):
    """Primary OCR pass plus preprocessing fallbacks. Returns (matches, variant).

    Large photos are shrunk to MAX_OCR_SIDE for OCR (boxes are scaled back), and
    the fallback passes stop after FALLBACK_TIME_BUDGET seconds, so one hard
    image cannot take many minutes on a CPU.
    """
    full_h, full_w = img.shape[:2]
    shrink = min(1.0, MAX_OCR_SIDE / float(max(full_h, full_w)))
    work = (cv2.resize(img, None, fx=shrink, fy=shrink, interpolation=cv2.INTER_AREA)
            if shrink < 1.0 else img)
    h, w = work.shape[:2]

    def to_full(matches):
        if shrink < 1.0:
            scale_boxes(matches, 1.0 / shrink, 1.0 / shrink)
        return matches

    items = run_ocr(reader, work, OCR_CONFIDENCE, paragraph=False)
    seen_texts = {it["text"] for it in items}
    for it in run_ocr(reader, work, OCR_CONFIDENCE, paragraph=True):
        if it["text"] not in seen_texts:
            items.append(it)
            seen_texts.add(it["text"])
    matches = find_keyword(items, keyword, w, h)
    if matches:
        return to_full(matches), "original"
    deadline = time.monotonic() + FALLBACK_TIME_BUDGET
    for variant_label, variant_img in preprocess_variants(work):
        if time.monotonic() > deadline:
            return [], "time limit"
        vh, vw = variant_img.shape[:2]
        v_items = run_ocr(reader, variant_img, OCR_CONFIDENCE_FALLBACK, paragraph=False)
        seen_v = {it["text"] for it in v_items}
        for it in run_ocr(reader, variant_img, OCR_CONFIDENCE_FALLBACK, paragraph=True):
            if it["text"] not in seen_v:
                v_items.append(it)
                seen_v.add(it["text"])
        if vw != w or vh != h:
            scale_boxes(v_items, w / vw, h / vh)
        v_matches = find_keyword(v_items, keyword, w, h,
                                 threshold=MATCH_THRESHOLD - 5,
                                 partial_threshold=MATCH_THRESHOLD_PARTIAL - 5)
        if v_matches:
            return to_full(v_matches), variant_label
    return [], "original"


def main(argv=None):
    args = parse_args(argv)
    input_root = Path(args.input)
    if not input_root.is_dir():
        raise FileNotFoundError(f"Input folder not found:\n{input_root}")
    if args.overwrite and not args.in_place:
        raise SystemExit("--overwrite only applies together with --in-place")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_root = Path(args.output) if args.output else (
        workspace_dir() / "auto_annotate" / f"{input_root.name}_{stamp}")
    output_root.mkdir(parents=True, exist_ok=True)
    visual_root = output_root / "visuals"
    session = safety.SafetySession("ocr auto annotate")

    import easyocr  # imported here so the helpers above work without EasyOCR
    print("\nLoading EasyOCR …")
    reader = easyocr.Reader(OCR_LANGUAGES, gpu=args.gpu)
    print("EasyOCR ready.\n")

    class_folders = sorted([p for p in input_root.iterdir() if p.is_dir()],
                           key=lambda p: p.name.lower())
    if not class_folders:
        raise RuntimeError("No class folders found.")
    class_names, from_dataset = _class_list(input_root, class_folders)
    class_to_id = {name: idx for idx, name in enumerate(class_names)}
    classes_text = "\n".join(class_names) + "\n"
    session.write_text(output_root / "classes.txt", classes_text)
    if args.in_place and not from_dataset:
        session.write_text(input_root / "classes.txt", classes_text)

    total_images = annotated = not_found = failed = preserved = skipped_class = 0
    report_rows = []

    for class_folder in class_folders:
        keyword = class_folder.name
        if keyword not in class_to_id:
            skipped_class += 1
            print(f"SKIP folder '{keyword}': not listed in {input_root / 'classes.txt'}")
            report_rows.append({"image": str(class_folder), "keyword": keyword,
                                "status": "FOLDER NOT IN classes.txt", "boxes": 0, "variant": ""})
            continue
        class_id = class_to_id[keyword]
        print("=" * 75)
        print(f"FOLDER / KEYWORD : {keyword}  (class {class_id})")
        print("=" * 75)

        images = sorted([p for p in class_folder.rglob("*")
                         if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
                        key=lambda p: str(p).lower())
        for image_path in images:
            total_images += 1
            relative = image_path.relative_to(input_root)
            txt_path = (image_path.with_suffix(".txt") if args.in_place
                        else output_root / "labels" / relative.with_suffix(".txt"))
            print(f"\n  [{total_images}] {relative}")
            row = {"image": str(image_path), "keyword": keyword, "status": "",
                   "boxes": 0, "variant": "", "label": str(txt_path)}
            if args.in_place and txt_path.exists() and not args.overwrite:
                preserved += 1
                row["status"] = "EXISTING LABEL PRESERVED"
                report_rows.append(row)
                print("  existing label kept")
                continue
            try:
                img = read_image(image_path)
                if img is None:
                    raise ValueError("cannot read image")
                h, w = img.shape[:2]
                matches, used_variant = ocr_image(reader, img, keyword)
                annotation_lines = []
                visual_img = img.copy()
                for match in matches:
                    x1, y1, x2, y2 = clamp_box(match["box"], w, h)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    bw, bh = x2 - x1, y2 - y1
                    annotation_lines.append(
                        f"{class_id} {(x1 + bw / 2) / w:.6f} {(y1 + bh / 2) / h:.6f} "
                        f"{bw / w:.6f} {bh / h:.6f}")
                    draw_box(visual_img, (x1, y1, x2, y2), keyword, match["score"])
                    print(f"  FOUND  '{match['matched_text']}'  "
                          f"score={match['score']:.0f}  via={used_variant}")

                if annotation_lines:
                    annotated += 1
                    session.write_text(txt_path, "\n".join(annotation_lines) + "\n")
                else:
                    not_found += 1
                    print("  NOT FOUND")
                    if args.write_empty:
                        session.write_text(txt_path, "")

                status_text = "FOUND" if annotation_lines else "NOT FOUND"
                if not args.no_visuals:
                    canvas = cv2.copyMakeBorder(visual_img, 55, 0, 0, 0,
                                                cv2.BORDER_CONSTANT, value=(30, 30, 30))
                    cv2.putText(canvas, f"KEYWORD: {keyword} | {status_text}", (12, 37),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                                (0, 255, 0) if annotation_lines else (0, 0, 255), 2, cv2.LINE_AA)
                    write_image(visual_root / relative.parent /
                                f"{image_path.stem}_annotated.jpg", canvas)
                row.update(status=status_text, boxes=len(annotation_lines), variant=used_variant)
            except Exception as e:
                failed += 1
                print(f"  ERROR: {e}")
                row["status"] = f"ERROR: {e}"
            report_rows.append(row)

    session.finish()
    report_csv = output_root / "report.csv"
    with open(report_csv, "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["image", "keyword", "status",
                                                    "boxes", "variant", "label"])
        writer.writeheader()
        writer.writerows(report_rows)

    print("\n" + "=" * 75)
    print("DONE")
    print("=" * 75)
    print(f"Images processed   : {total_images}")
    print(f"Annotated          : {annotated}")
    print(f"Not found          : {not_found}")
    print(f"Failed             : {failed}")
    print(f"Existing kept      : {preserved}")
    print(f"Folders not listed : {skipped_class}")
    print(f"\nOutput     : {output_root}")
    print(f"Report     : {report_csv}")
    print(f"Undo       : {session.manifest_path}")


if __name__ == "__main__":
    main()
