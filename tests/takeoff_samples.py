"""Vector drawing PDFs with known quantities, for the takeoff tests."""

from __future__ import annotations

import pymupdf

MM = 72 / 25.4  # points per paper millimetre


def plan_1_100(scale_text: str = "SCALE 1:100", width_mm: float = 420, height_mm: float = 297,
               rotate: int = 0) -> bytes:
    """A3 ground floor plan at 1:100 (1 m = 10 mm on paper = 28.35 pt)."""
    doc = pymupdf.open()
    page = doc.new_page(width=width_mm * MM, height=height_mm * MM)
    m = 10 * MM * (420 / width_mm) if "@ A3" in scale_text else 10 * MM  # points per real metre
    wall = doc.add_ocg("A-WALL")
    floor = doc.add_ocg("A-FLOR")
    elec = doc.add_ocg("E-LITE")
    ox, oy = 30 * MM, 30 * MM

    def P(x: float, y: float) -> pymupdf.Point:  # real metres -> page point
        return pymupdf.Point(ox + x * m, oy + y * m)

    # Rooms as closed outlines with names inside.
    page.draw_rect(pymupdf.Rect(P(0, 0), P(5, 4)), color=(0, 0, 0), width=0.25)  # OFFICE 5 x 4 = 20 m2
    page.insert_text(P(1.5, 2), "OFFICE", fontsize=9)
    page.insert_text(P(1.5, 2.6), "20.00 m2", fontsize=7)
    page.draw_rect(pymupdf.Rect(P(5, 0), P(8, 4)), color=(0, 0, 0), width=0.25)  # STORE 3 x 4 = 12 m2
    page.insert_text(P(5.8, 2), "STORE", fontsize=9)
    page.insert_text(P(5.8, 2.6), "15.00 m2", fontsize=7)  # wrong on purpose
    hall = [P(0, 4), P(8, 4), P(8, 7), P(3, 7), P(3, 9), P(0, 9)]  # L-shape: 8x3 + 3x2 = 30 m2
    page.draw_polyline(hall + [hall[0]], color=(0, 0, 0), width=0.25, closePath=True)
    page.insert_text(P(1, 6), "MAIN HALL", fontsize=9)

    # Walls on their own layer: 2 x 8 m + 2 x 9 m = 34 m.
    for a, b in ((P(0, 0), P(8, 0)), (P(0, 9), P(8, 9)), (P(0, 0), P(0, 9)), (P(8, 0), P(8, 9))):
        page.draw_line(a, b, color=(1, 0, 0), width=0.7, oc=wall)

    # A filled tiled area: 6 x 2 = 12 m2.
    page.draw_rect(pymupdf.Rect(P(10, 0), P(16, 2)), color=None, fill=(1, 0.8, 0.6), oc=floor)

    # Hatching (lone lines) must not count as symbols.
    for i in range(30):
        page.draw_line(P(10 + i * 0.2, 3), P(10.5 + i * 0.2, 3.5), color=(0.5, 0.5, 0.5), width=0.1)

    # 6 ceiling lights: one path each (circle + cross).
    for x in (1, 2.5, 4, 6, 7, 1.5):
        y = 1 if x != 1.5 else 5.5
        sh = page.new_shape()
        sh.draw_circle(P(x, y), 2.5)
        sh.draw_line(pymupdf.Point(P(x, y).x - 2.5, P(x, y).y), pymupdf.Point(P(x, y).x + 2.5, P(x, y).y))
        sh.draw_line(pymupdf.Point(P(x, y).x, P(x, y).y - 2.5), pymupdf.Point(P(x, y).x, P(x, y).y + 2.5))
        sh.finish(color=(0, 0, 1), width=0.3, oc=elec)
        sh.commit()
    # 4 sockets: two separate paths each (a box, then a triangle inside).
    for x in (0.5, 3, 5.5, 7.5):
        c = P(x, 3.5)
        page.draw_rect(pymupdf.Rect(c.x - 3, c.y - 2, c.x + 3, c.y + 2), color=(0, 0.6, 0), width=0.3)
        page.draw_polyline([pymupdf.Point(c.x - 2, c.y + 1), pymupdf.Point(c.x, c.y - 1),
                            pymupdf.Point(c.x + 2, c.y + 1)], color=(0, 0.6, 0), width=0.3, closePath=True)

    # Door tags.
    for i, tag in enumerate(["D1", "D1", "D1", "D2", "D2", "W01"]):
        page.insert_text(P(0.3 + i * 1.2, 8.3), tag, fontsize=6)

    # Title block with cells and labels that are not rooms.
    tb = pymupdf.Rect(page.rect.width - 190 * MM, page.rect.height - 45 * MM,
                      page.rect.width - 10 * MM, page.rect.height - 10 * MM)
    page.draw_rect(tb, color=(0, 0, 0), width=0.5)
    for i, label in enumerate(["PROJECT", "Warehouse Extension, Sohar", "DRAWING TITLE", "Ground floor plan",
                               scale_text, "DATE 08/12/2026 10:30:00"]):
        row = pymupdf.Rect(tb.x0, tb.y0 + i * 5.8 * MM, tb.x1, tb.y0 + (i + 1) * 5.8 * MM)
        page.draw_rect(row, color=(0, 0, 0), width=0.2)
        page.insert_text((row.x0 + 3, row.y1 - 4), label, fontsize=7)
    # Sheet border.
    page.draw_rect(pymupdf.Rect(10 * MM, 10 * MM, page.rect.width - 10 * MM, page.rect.height - 10 * MM),
                   color=(0, 0, 0), width=0.7)
    if rotate:
        page.set_rotation(rotate)
    data = doc.tobytes()
    doc.close()
    return data


def scanned_drawing() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=420 * MM, height=297 * MM)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 30), False)
    pix.clear_with(200)
    page.insert_image(page.rect, pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data
