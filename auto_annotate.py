"""
KEYWORD / FOLDER-NAME ANNOTATOR  v3 — maximum accuracy
=======================================================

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

import re
import itertools
from pathlib import Path

import cv2
import easyocr
import numpy as np
from rapidfuzz import fuzz


# ============================================================
# CONFIG
# ============================================================

INPUT_ROOT = r"D:\New folder\20 -Augest - 26"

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
    return max(
        fuzz.ratio(a, b),
        fuzz.partial_ratio(a, b),
        fuzz.token_sort_ratio(a, b),
        fuzz.token_set_ratio(a, b),
    )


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
        s = fuzz.token_set_ratio(kw, normalize(it["text"]))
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

def main():
    input_root = Path(INPUT_ROOT)
    if not input_root.exists():
        raise FileNotFoundError(f"Input folder not found:\n{input_root}")

    visual_root = Path(str(input_root) + "_KEYWORD_VISUAL")
    visual_root.mkdir(parents=True, exist_ok=True)

    print("\nLoading EasyOCR …")
    reader = easyocr.Reader(OCR_LANGUAGES, gpu=USE_GPU)
    print("EasyOCR ready.\n")

    # ---- discover class folders ----
    class_folders = sorted(
        [p for p in input_root.iterdir() if p.is_dir()],
        key=lambda p: p.name.lower(),
    )
    if not class_folders:
        raise RuntimeError("No class folders found.")

    class_names  = [f.name for f in class_folders]
    class_to_id  = {name: idx for idx, name in enumerate(class_names)}

    # ---- classes.txt ----
    classes_file = input_root / "classes.txt"
    with open(classes_file, "w", encoding="utf-8") as f:
        f.write("\n".join(class_names) + "\n")

    # ---- counters ----
    total_images = annotated = not_found = failed = 0
    report_rows  = []

    # ================================================================
    # PROCESS EVERY CLASS FOLDER
    # ================================================================
    for class_folder in class_folders:
        keyword  = class_folder.name
        class_id = class_to_id[keyword]

        print("=" * 75)
        print(f"FOLDER / KEYWORD : {keyword}  (class {class_id})")
        print("=" * 75)

        vis_class_dir = visual_root / keyword
        vis_class_dir.mkdir(parents=True, exist_ok=True)

        images = sorted(
            [p for p in class_folder.rglob("*")
             if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: str(p).lower(),
        )

        for image_path in images:
            total_images += 1
            print(f"\n  [{total_images}] {image_path.name}")

            try:
                img = cv2.imread(str(image_path))
                if img is None:
                    print("  ERROR: cannot read image")
                    failed += 1
                    continue

                h, w = img.shape[:2]

                # ---- primary OCR pass ----
                items = run_ocr(reader, img, OCR_CONFIDENCE, paragraph=False)

                # also run with paragraph=True and merge results
                items_para = run_ocr(reader, img, OCR_CONFIDENCE, paragraph=True)
                # deduplicate by text
                seen_texts = {it["text"] for it in items}
                for it in items_para:
                    if it["text"] not in seen_texts:
                        items.append(it)
                        seen_texts.add(it["text"])

                matches = find_keyword(items, keyword, w, h)
                used_variant = "original"

                # ---- preprocessing fallback passes ----
                if not matches:
                    for variant_label, variant_img in preprocess_variants(img):
                        vh, vw = variant_img.shape[:2]

                        v_items = run_ocr(reader, variant_img,
                                          OCR_CONFIDENCE_FALLBACK, paragraph=False)
                        # also paragraph pass on variant
                        v_para = run_ocr(reader, variant_img,
                                         OCR_CONFIDENCE_FALLBACK, paragraph=True)
                        seen_v = {it["text"] for it in v_items}
                        for it in v_para:
                            if it["text"] not in seen_v:
                                v_items.append(it)
                                seen_v.add(it["text"])

                        # scale boxes back to original dimensions if resized
                        if vw != w or vh != h:
                            scale_boxes(v_items, w / vw, h / vh)

                        v_matches = find_keyword(v_items, keyword, w, h,
                                                 threshold=MATCH_THRESHOLD - 5,
                                                 partial_threshold=MATCH_THRESHOLD_PARTIAL - 5)
                        if v_matches:
                            matches    = v_matches
                            used_variant = variant_label
                            break

                # ---- build annotation ----
                txt_path         = image_path.parent / f"{image_path.stem}.txt"
                annotation_lines = []
                visual_img       = img.copy()

                if matches:
                    for match in matches:
                        x1, y1, x2, y2 = clamp_box(match["box"], w, h)
                        if x2 <= x1 or y2 <= y1:
                            continue

                        bw = x2 - x1
                        bh = y2 - y1
                        cx = (x1 + bw / 2) / w
                        cy = (y1 + bh / 2) / h
                        bw /= w
                        bh /= h

                        annotation_lines.append(
                            f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
                        )
                        draw_box(visual_img, (x1, y1, x2, y2),
                                 keyword, match["score"])

                        print(f"  FOUND  '{match['matched_text']}'  "
                              f"score={match['score']:.0f}  via={used_variant}")

                    if annotation_lines:
                        annotated += 1
                else:
                    not_found += 1
                    print("  NOT FOUND")

                # ---- write .txt beside original image ----
                with open(txt_path, "w", encoding="utf-8") as f:
                    if annotation_lines:
                        f.write("\n".join(annotation_lines))

                # ---- save visual ----
                vis_path     = vis_class_dir / f"{image_path.stem}_annotated.jpg"
                header_h     = 55
                canvas       = cv2.copyMakeBorder(visual_img, header_h, 0, 0, 0,
                                                  cv2.BORDER_CONSTANT, value=(30,30,30))
                status_text  = ("FOUND" if annotation_lines else "NOT FOUND")
                header_label = f"KEYWORD: {keyword} | {status_text}"
                cv2.putText(canvas, header_label, (12, 37),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            (0,255,0) if annotation_lines else (0,0,255),
                            2, cv2.LINE_AA)
                cv2.imwrite(str(vis_path), canvas,
                            [cv2.IMWRITE_JPEG_QUALITY, 95])

                report_rows.append((str(image_path), keyword,
                                    status_text, len(annotation_lines), used_variant))

            except Exception as e:
                failed += 1
                print(f"  ERROR: {e}")
                report_rows.append((str(image_path), keyword, "ERROR", 0, ""))

    # ================================================================
    # REPORT
    # ================================================================
    report_file = input_root / "keyword_annotation_report.txt"
    with open(report_file, "w", encoding="utf-8") as f:
        f.write("KEYWORD ANNOTATION REPORT v3\n")
        f.write("=" * 75 + "\n\n")
        f.write(f"Classes          : {len(class_names)}\n")
        f.write(f"Images processed : {total_images}\n")
        f.write(f"Annotated        : {annotated}\n")
        f.write(f"Not found        : {not_found}\n")
        f.write(f"Failed           : {failed}\n\n")
        f.write("DETAILS\n" + "-" * 75 + "\n")
        for row in report_rows:
            f.write(f"{row[0]} | {row[1]} | {row[2]} | boxes={row[3]} | via={row[4]}\n")
        f.write(f"\nVisual folder:\n{visual_root}\n")

    print("\n" + "=" * 75)
    print("DONE")
    print("=" * 75)
    print(f"Images processed : {total_images}")
    print(f"Annotated        : {annotated}")
    print(f"Not found        : {not_found}")
    print(f"Failed           : {failed}")
    print(f"\nVisuals    : {visual_root}")
    print(f"classes.txt: {classes_file}")
    print(f"Report     : {report_file}")


if __name__ == "__main__":
    main()
