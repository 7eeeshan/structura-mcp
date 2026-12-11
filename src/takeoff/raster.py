"""Measure scanned (image-only) drawings with free, self-hosted tools.

OpenCV finds the walls and the rooms between them; Tesseract reads the room names, written
areas, tags and the scale. No paid AI service is involved. This works best on clean scans of
plans drawn with solid or filled walls; each room carries a confidence so a person can check
the doubtful ones.
"""

from __future__ import annotations

import csv
import io
import re
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

import pymupdf

PT_PER_IN = 72.0
GEOMETRY_PIXELS = 5000  # long side of the image used for walls and rooms
OCR_PIXELS = 7000  # long side of the image Tesseract reads
OCR_TIMEOUT_S = 120


def available() -> bool:
    """Scanned reading needs OpenCV and the Tesseract program."""
    if shutil.which("tesseract") is None:
        return False
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class Word:
    text: str
    conf: float
    x0: float  # page points
    y0: float
    x1: float
    y1: float


@dataclass
class TextLine:
    text: str
    conf: float  # mean word confidence, 0-100
    centre: tuple[float, float]  # page points
    words: list[Word]


def _render(page: pymupdf.Page, long_px: int, max_dpi: float, angle: float = 0.0) -> tuple[Any, float]:
    """Grey image of the page and its dpi, turned by ``angle`` degrees to undo a skewed scan."""
    import cv2
    import numpy as np

    long_in = max(page.rect.width, page.rect.height) / PT_PER_IN
    dpi = int(min(max_dpi, long_px / long_in))
    pix = page.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    if pix.stride != pix.width:
        img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width]
    img = img.copy()
    if abs(angle) >= 0.05:
        h, w = img.shape
        turn = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(img, turn, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    return img, dpi


def _clean(img: Any, dpi: float) -> Any:
    """Black-and-white version of a scan with scanner specks removed (thin lines kept)."""
    import cv2
    import numpy as np

    img = cv2.GaussianBlur(img, (3, 3), 0)
    _, ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))  # mend lines broken by the scan
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    speck = max(2, int(dpi / 25.4 * 0.5))  # under 0.5 mm across on paper
    small = (stats[:, cv2.CC_STAT_WIDTH] < speck) & (stats[:, cv2.CC_STAT_HEIGHT] < speck)
    small[0] = False
    ink[small[labels]] = 0
    return ink


def skew_angle(page: pymupdf.Page) -> float:
    """How far a scan is turned, in degrees, from its long straight lines (walls, borders)."""
    import cv2
    import numpy as np

    img, dpi = _render(page, 2500, 100)
    ink = _clean(img, dpi)
    found = cv2.HoughLinesP(ink, 1, np.pi / 1800, threshold=150, minLineLength=max(img.shape) // 12, maxLineGap=4)
    if found is None:
        return 0.0
    angles, weights = [], []
    for x0, y0, x1, y1 in found.reshape(-1, 4):
        a = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        a = (a + 45) % 90 - 45  # horizontal and vertical lines alike
        if abs(a) <= 10:
            angles.append(a)
            weights.append(float(np.hypot(x1 - x0, y1 - y0)))
    if not angles:
        return 0.0
    order = np.argsort(angles)
    cum = np.cumsum(np.array(weights)[order])
    return round(float(np.array(angles)[order][np.searchsorted(cum, cum[-1] / 2)]), 2)


def _without_long_lines(img: Any, dpi: float) -> Any:
    """White out long straight lines (walls, table borders) so Tesseract sees the text alone."""
    import cv2

    _, ink = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    run = max(15, int(dpi * 0.25))  # a quarter inch of straight ink is a line, not a letter
    lines = cv2.bitwise_or(
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1))),
        cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run))),
    )
    lines = cv2.dilate(lines, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    out = img.copy()
    out[lines > 0] = 255
    return out


def ocr(page: pymupdf.Page, angle: float = 0.0) -> list[TextLine]:
    """Words and lines on the page via Tesseract, in page points (of the straightened scan)."""
    import cv2

    img, dpi = _render(page, OCR_PIXELS, 300, angle)
    ink = _clean(img, dpi)
    img = _without_long_lines(255 - ink, dpi)
    ok, png = cv2.imencode(".png", img)
    if not ok:
        return []
    proc = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "11", "-l", "eng", "tsv"],
        input=png.tobytes(), capture_output=True, timeout=OCR_TIMEOUT_S, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace")[:300])
    k = PT_PER_IN / dpi
    lines: dict[tuple[str, str, str], list[Word]] = {}
    reader = csv.DictReader(io.StringIO(proc.stdout.decode(errors="replace")), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        text = (row.get("text") or "").strip()
        try:
            conf = float(row.get("conf") or -1)
        except ValueError:
            continue
        if not text or conf < 0:
            continue
        x, y, w, h = (int(row[c]) for c in ("left", "top", "width", "height"))
        lines.setdefault((row["block_num"], row["par_num"], row["line_num"]), []).append(
            Word(text, conf, x * k, y * k, (x + w) * k, (y + h) * k))
    out = []
    for words in lines.values():
        words.sort(key=lambda w: w.x0)
        text = " ".join(w.text for w in words)
        conf = sum(w.conf for w in words) / len(words)
        cx = (min(w.x0 for w in words) + max(w.x1 for w in words)) / 2
        cy = (min(w.y0 for w in words) + max(w.y1 for w in words)) / 2
        out.append(TextLine(text, conf, (cx, cy), words))
    return out


def _ink(page: pymupdf.Page, words: list[Word], angle: float = 0.0) -> tuple[Any, float]:
    """The straightened page as a 0/255 ink mask with the read text blanked out."""
    import cv2

    img, dpi = _render(page, GEOMETRY_PIXELS, 200, angle)
    ink = _clean(img, dpi)
    px = dpi / PT_PER_IN
    for w in words:
        if len(w.text) >= 2 or w.text.isalnum():
            cv2.rectangle(ink, (int(w.x0 * px) - 1, int(w.y0 * px) - 1), (int(w.x1 * px) + 1, int(w.y1 * px) + 1), 0, -1)
    return ink, dpi


def _walls(ink: Any, px_per_m: float | None, px_per_mm_paper: float) -> tuple[Any, float]:
    """Thick strokes (walls) without thin lines (door swings, furniture, dimensions, hatching).

    Double-line walls are joined first, so walls drawn as two thin lines also count. Returns the
    wall mask and the typical wall thickness in pixels.
    """
    import cv2
    import numpy as np

    join = int(round((0.3 * px_per_m) if px_per_m else 3 * px_per_mm_paper)) | 1
    joined = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (join, join)))
    keep = max(3, int(round((0.08 * px_per_m) if px_per_m else 0.8 * px_per_mm_paper))) | 1
    walls = cv2.morphologyEx(joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (keep, keep)))
    dist = cv2.distanceTransform(walls, cv2.DIST_L2, 5)
    peaks = dist[(dist > 0) & (dist >= cv2.dilate(dist, np.ones((3, 3), np.uint8)) - 1e-6)]
    if not peaks.size:
        return walls, 0.0
    half = float(np.median(peaks))
    # Close-set thin lines (shelving, hatching, stairs) join into fat blobs; walls stay wall-thick.
    # Short scraps (bits of furniture, a lone column) are left out too: they'd cut rooms into pockets.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(walls, connectivity=8)
    if n > 1:
        fattest = np.zeros(n, np.float32)
        on = walls > 0
        np.maximum.at(fattest, labels[on], dist[on])
        scrap = int((0.6 * px_per_m) if px_per_m else 6 * px_per_mm_paper)
        fat = (fattest > max(3.0 * half, half + 4)) | (
            np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]) < scrap)
        fat[0] = False
        if fat.any():
            walls = walls.copy()
            walls[fat[labels]] = 0
    return walls, 2 * half


def _area_reading(text: str) -> str:
    """Undo common OCR slips in written areas: '20:00-m2' -> '20.00 m2'."""
    text = re.sub(r"(\d)[:;](\d{1,2})\b", r"\1.\2", text)
    text = re.sub(r"(\d)\s*[-~_—]+\s*(?=m)", r"\1 ", text)
    text = re.sub(r"\b(\d{1,5}) (\d{2}) (?=m)", r"\1.\2 ", text)  # a lost decimal point
    return re.sub(r"\bm[zZ]\b|\bmÂ²", "m2", text)


@dataclass
class ScanResult:
    rooms: list[dict[str, Any]]
    lengths: list[dict[str, Any]]
    tags: list[dict[str, Any]]
    notes: list[str]


def measure(page: pymupdf.Page, lines: list[TextLine], m_per_pt: float | None, imperial: bool,
            is_room_name: Any, is_title_text: Any, area_text: Any, tag_re: Any, angle: float = 0.0) -> ScanResult:
    """Rooms, wall length and tags from a scanned page. ``m_per_pt`` is None when there is no scale."""
    from collections import Counter

    import cv2
    import numpy as np

    words = [w for ln in lines for w in ln.words]
    ink, dpi = _ink(page, words, angle)
    pt_per_px = PT_PER_IN / dpi
    px_per_mm_paper = dpi / 25.4
    px_per_m = (1 / (m_per_pt * pt_per_px)) if m_per_pt else None
    notes: list[str] = []

    walls, thickness = _walls(ink, px_per_m, px_per_mm_paper)
    if walls.mean() / 255 < 0.002:
        notes.append("Few solid walls were found, so all drawn lines were used as walls; door swings may "
                     "split rooms.")
        walls, thickness = ink, 0.0

    # Close door openings up to about 1.1 m so each room is its own space.
    g = int(round((0.55 * px_per_m) if px_per_m else 5 * px_per_mm_paper))
    closed = cv2.dilate(walls, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * g + 1, 2 * g + 1)))
    free = cv2.bitwise_not(closed)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(free, connectivity=4)
    h, w = labels.shape
    page_px = h * w
    regrow = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * g + 3, 2 * g + 3))
    not_wall = cv2.bitwise_not(walls)
    # Outlines go back onto the page as it is, so undo the straightening for them.
    back = cv2.invertAffineTransform(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0))

    def label_at(pt: tuple[float, float]) -> int:
        x, y = int(pt[0] / pt_per_px), int(pt[1] / pt_per_px)
        r = 0
        while r <= 3 * g:  # a name sitting on a closed-up area: look around it
            y0, y1, x0, x1 = max(0, y - r), min(h, y + r + 1), max(0, x - r), min(w, x + r + 1)
            found = labels[y0:y1, x0:x1]
            found = found[found > 0]
            if found.size:
                return int(np.bincount(found).argmax())
            r = r * 2 + 2
        return 0

    rooms: dict[int, dict[str, Any]] = {}
    for ln in sorted(lines, key=lambda ln: ln.centre[1]):
        text = ln.text.strip()
        tokens = text.split()
        if sum(bool(tag_re.match(t.strip("()[],.;"))) or len(t) <= 2 for t in tokens) * 2 > len(tokens) \
                and text.upper() not in ("WC", "W.C", "W.C."):
            continue  # a row of tags like "D1 D2", not a name
        if not is_room_name(text) or is_title_text(text) or ln.conf < 45:
            continue
        lab = label_at(ln.centre)
        if lab == 0:
            continue
        x, y, bw, bh, area = stats[lab]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h or area > 0.6 * page_px:
            continue  # outside the building or the sheet margin
        if lab in rooms:
            rooms[lab].setdefault("_also", []).append(text)
            continue
        rooms[lab] = {"name": text, "_conf": ln.conf}

    out = []
    k = m_per_pt * pt_per_px if m_per_pt else 25.4 / dpi  # metres (or paper mm) per pixel
    for lab, room in rooms.items():
        region = (labels == lab).astype(np.uint8) * 255
        region = cv2.bitwise_and(cv2.dilate(region, regrow), not_wall)
        area_px = int(cv2.countNonZero(region))
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        perim_px = sum(cv2.arcLength(c, True) for c in contours)
        if contours:
            biggest = max(contours, key=cv2.contourArea)
            simple = cv2.approxPolyDP(biggest, max(2.0, 0.004 * cv2.arcLength(biggest, True)), True)
            pts = cv2.transform(simple.reshape(-1, 1, 2).astype(np.float64), back).reshape(-1, 2)
            room["outline_pt"] = [[round(float(x) * pt_per_px, 1), round(float(y) * pt_per_px, 1)] for x, y in pts]
        if m_per_pt:
            room["area_m2"] = round(area_px * k * k, 2)
            room["perimeter_m"] = round(perim_px * k, 2)
            if imperial:
                room["area_ft2"] = round(room["area_m2"] / 0.09290304, 1)
                room["perimeter_ft"] = round(room["perimeter_m"] / 0.3048, 1)
        else:
            room["area_mm2"] = round(area_px * k * k, 1)
            room["perimeter_mm"] = round(perim_px * k, 1)
        confidence = 0.8 if m_per_pt else 0.6
        if room["_conf"] < 75:
            confidence -= 0.15
        if room.get("_also"):
            confidence -= 0.2
            room["note"] = "This space also holds " + ", ".join(room["_also"]) + "; they may be one open area."
        room["_lab"] = lab
        room["_confidence"] = confidence
        out.append(room)

    for ln in lines:
        found = area_text.search(_area_reading(ln.text))
        if not (found and m_per_pt):
            continue
        lab = label_at(ln.centre)
        room = next((r for r in out if r["_lab"] == lab), None)
        if room is None:
            continue
        stated = float(found.group(1).replace(",", "."))
        if stated <= 0:
            continue
        room["stated_area_m2"] = stated
        room["area_matches_stated"] = abs(stated - room["area_m2"]) <= max(0.5, 0.05 * stated)
        room["_confidence"] = 0.95 if room["area_matches_stated"] else room["_confidence"] - 0.25

    for room in out:
        room["confidence"] = round(max(0.1, min(0.99, room.pop("_confidence"))), 2)
        room["source"] = "scan"
        for key in ("_conf", "_also", "_lab"):
            room.pop(key, None)

    lengths: list[dict[str, Any]] = []
    if thickness > 0 and walls is not ink:
        wall_px = cv2.countNonZero(walls)
        run_px = wall_px / thickness
        entry: dict[str, Any] = {"group": "walls (read from scan)", "pieces": None}
        if m_per_pt:
            entry["length_m"] = round(run_px * k, 1)
            entry["thickness_m"] = round(thickness * k, 2)
            if imperial:
                entry["length_ft"] = round(entry["length_m"] / 0.3048, 1)
        else:
            entry["length_mm"] = round(run_px * k, 1)
        entry["confidence"] = 0.6
        entry["note"] = "Estimated from the wall ink and its typical thickness; check before pricing."
        lengths.append(entry)

    counts: Counter[str] = Counter()
    for wd in words:
        token = wd.text.strip("()[],.;")
        if wd.conf >= 60 and tag_re.match(token):
            counts[token] += 1
    tags = [{"tag": t, "count": c, "source": "scan"}
            for t, c in sorted(counts.items(), key=lambda kv: (kv[0][0], len(kv[0]), kv[0]))]
    return ScanResult(sorted(out, key=lambda r: r["name"]), lengths, tags, notes)
