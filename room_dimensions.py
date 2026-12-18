"""Build a room-dimension schedule directly from OCR / PDF text.

Residential and commercial floor plans usually print each room as a name with
its size beside or underneath it, e.g.::

    Garage            Master
    6.1 x 6.0         Bedroom
                      3.5 x 6.1

This module pairs those names and sizes geometrically. It deliberately does
not depend on room-polygon segmentation, which is unreliable on scanned,
annotated or photographed plans, so dimensions are still recovered when room
outlines cannot be detected.

Every extracted room records how it was derived (printed vs inferred unit,
OCR corrections applied) and a ``needs_review`` flag, so downstream users can
tell confirmed readings from best-effort ones.
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any, Iterable

from floorplan_text import parse_dimension_pair

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------

ROOM_VOCABULARY = (
    "bed", "bedroom", "master", "guest", "bath", "bathroom", "ensuite", "ens",
    "wc", "toilet", "powder", "kitchen", "kit", "living", "lounge", "family",
    "dining", "meals", "hall", "hallway", "corridor", "passage", "entry",
    "foyer", "study", "office", "rumpus", "games", "media", "theatre",
    "retreat", "sitting", "activity", "robe", "rob", "bir", "wir", "linen", "laundry",
    "ldry", "l'dry", "utility", "garage", "carport", "store", "storage",
    "pantry", "cellar", "deck", "verandah", "veranda", "porch", "patio",
    "alfresco", "balcony", "terrace", "sunroom", "library", "nursery",
    "gym", "workshop", "meeting", "boardroom", "board", "conference",
    "reception", "breakout", "classroom", "consulting", "treatment",
    "waiting", "lobby", "showroom", "warehouse", "staff", "tea", "kitchenette",
    "server", "comms", "plant", "print", "copy", "room", "open", "plan",
    "area", "landing", "stairs", "void", "mud", "scullery", "butler",
    "granny", "flat", "unit", "apartment", "lounge/dining", "family/meals",
)
_VOCAB_SET = set(ROOM_VOCABULARY)
# Words OCR often truncates or misreads that should still map to a room word.
_FUZZY_TARGETS = [word for word in ROOM_VOCABULARY if len(word) >= 4]

# Text that is drawing furniture, not a room name.
_STOPWORDS = {
    "n", "s", "e", "w", "ne", "nw", "se", "sw", "north", "south", "east", "west",
    "scale", "not to scale", "nts", "date", "drawn", "checked", "revision",
    "rev", "sheet", "page", "client", "job", "project", "address", "notes",
    "note", "ff", "fr", "dp", "aj", "p", "f", "l", "r", "up", "dn", "down",
    "ref", "hwu", "hws", "dw", "wm", "tub", "shr", "sh", "vanity", "bin",
}
_NON_ROOM_RE = re.compile(
    r"\b(?:scale|drawing|dwg|revision|signature|builder|client|copyright|"
    r"pertinent|purchas|responsib|discla|elevation|section|issue|approved)",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Dimension parsing
# ---------------------------------------------------------------------------

_TIMES = r"[x×X*]"
_NUM = r"\d{1,5}(?:[.,]\d{1,3})?"
_UNIT = r"(?:mm|cm|m)(?![a-z0-9²])"
_PAIR_RE = re.compile(
    rf"(?<![\w.])(?P<a>{_NUM})\s*(?P<ua>{_UNIT})?\s*{_TIMES}\s*"
    rf"(?P<b>{_NUM})\s*(?P<ub>{_UNIT})?(?![\w.])",
    re.IGNORECASE,
)
_FEET_HINT_RE = re.compile(r"\d\s*['’′]")

_UNIT_FACTORS = {"mm": 0.001, "cm": 0.01, "m": 1.0}

# Plausible interior room side, in metres.
MIN_SIDE_M = 0.6
MAX_SIDE_M = 40.0
UNUSUAL_SIDE_M = 12.0
# A size token with more surrounding text than this is a note, not a label.
MAX_LABEL_TEXT = 30


def _clean_ocr_numbers(text: str) -> str:
    """Repair common OCR confusions inside numeric tokens."""
    text = " ".join(str(text).split())
    text = text.replace("×", "×")
    # O/o/D read for zero and l/I/| for one, but only between digits/decimals.
    text = re.sub(r"(?<=[\d.])[Oo](?=[\d.\s×xX*]|$)", "0", text)
    text = re.sub(r"(?<=[\s×xX*])[Oo](?=[.\d])", "0", text)
    text = re.sub(r"(?<=\d)[lI|](?=[\d.])", "1", text)
    text = re.sub(r"(?<=[\s×xX*])[lI|](?=[.\d])", "1", text)
    # Decimal comma -> point ("3,6 x 4,2").
    text = re.sub(r"(?<=\d),(?=\d{1,2}(?!\d))", ".", text)
    # Space as thousands separator ("2 400" -> "2400").
    text = re.sub(r"(?<![\d.,])(\d{1,2}) (\d{3})(?!\d)", r"\1\2", text)
    return text


def _insert_missing_decimal(raw: str, other_has_decimal: bool) -> tuple[float, bool]:
    """Turn OCR-dropped decimals like ``33`` (for 3.3) back into metres."""
    value = float(raw.replace(",", "."))
    if (
        other_has_decimal
        and "." not in raw
        and "," not in raw
        and len(raw) == 2
        and value > MAX_SIDE_M * 0.5
    ):
        return value / 10.0, True
    return value, False


def parse_room_dimension(text: str) -> dict[str, Any] | None:
    """Parse a printed room size such as ``3.6 x 4.2``, ``3600x4200`` or ``12'6" x 10'``.

    Returns ``None`` when the text holds no ``A x B`` pair. Units that are not
    printed are inferred from magnitude and reported as ``unit_source='inferred'``.
    """
    original = str(text).strip()
    if not original:
        return None

    # Feet/inches are handled by the shared parser, which converts exactly.
    if _FEET_HINT_RE.search(original):
        parsed = parse_dimension_pair(original)
        if parsed and parsed.get("unit") == "ft/in":
            return _finish(original, parsed["values"], "ft/in", "printed", [], match_span=None)

    cleaned = _clean_ocr_numbers(original)
    match = _PAIR_RE.search(cleaned)
    if not match:
        return None

    corrections: list[str] = []
    if cleaned != " ".join(original.split()).replace("×", "×"):
        corrections.append("ocr_character_fix")

    raw_a, raw_b = match.group("a"), match.group("b")
    unit_a = (match.group("ua") or "").lower()
    unit_b = (match.group("ub") or "").lower()
    unit = unit_a or unit_b

    if unit:
        factor_a = _UNIT_FACTORS[unit_a or unit]
        factor_b = _UNIT_FACTORS[unit_b or unit]
        values = [float(raw_a.replace(",", ".")) * factor_a, float(raw_b.replace(",", ".")) * factor_b]
        return _finish(original, values, unit, "printed", corrections, match.span())

    a_dec = "." in raw_a or "," in raw_a
    b_dec = "." in raw_b or "," in raw_b
    value_a, fixed_a = _insert_missing_decimal(raw_a, b_dec)
    value_b, fixed_b = _insert_missing_decimal(raw_b, a_dec)
    if fixed_a or fixed_b:
        corrections.append("decimal_point_restored")

    if max(value_a, value_b) <= MAX_SIDE_M:
        values, unit = [value_a, value_b], "m"
    elif min(value_a, value_b) <= MAX_SIDE_M and 300 <= max(value_a, value_b) <= 40000 and (
        not (b_dec if value_b > value_a else a_dec)
    ):
        # "4.800 x 2400": metres (or dot-thousands mm) beside an mm integer.
        big_is_b = value_b > value_a
        values = [value_a, value_b / 1000.0] if big_is_b else [value_a / 1000.0, value_b]
        unit = "m"
        corrections.append("mixed_mm_converted")
    elif not a_dec and not b_dec and 300 <= min(value_a, value_b) and max(value_a, value_b) <= 40000:
        values, unit = [value_a / 1000.0, value_b / 1000.0], "mm"
    else:
        values, unit = [value_a, value_b], "unknown"
    return _finish(original, values, unit, "inferred", corrections, match.span())


def _finish(
    text: str,
    values: list[float],
    unit: str,
    unit_source: str,
    corrections: list[str],
    match_span: tuple[int, int] | None,
) -> dict[str, Any]:
    reasons: list[str] = []
    length_m = width_m = area_m2 = None
    if unit != "unknown":
        length_m = round(max(values), 3)
        width_m = round(min(values), 3)
        if width_m < MIN_SIDE_M or length_m > MAX_SIDE_M:
            reasons.append("implausible_size")
        else:
            area_m2 = round(length_m * width_m, 3)
            if length_m <= 2.5 and re.search(r"\d[.,]\d{3}|\d{4}|(?<![\d.])\d{3}(?![\d.])", text):
                # Door/window schedules: "820 x 2340", "1.640 x 2.400".
                reasons.append("possible_door_or_window")
            if length_m > UNUSUAL_SIDE_M:
                # Possible on commercial floors, but on residential plans
                # usually a dropped decimal ("5 x 33" for 5 x 3.3).
                reasons.append("unusually_large")
    else:
        reasons.append("unknown_unit")
    if unit_source == "inferred":
        reasons.append("unit_inferred")
    if corrections:
        reasons.append("ocr_corrected")
    return {
        "dimension_text": text,
        "values": [round(v, 4) for v in values],
        "unit": unit,
        "unit_source": unit_source,
        "length_m": length_m,
        "width_m": width_m,
        "area_m2": area_m2,
        "corrections": corrections,
        "issues": reasons,
        "_span": match_span,
    }


# ---------------------------------------------------------------------------
# Room-name recognition
# ---------------------------------------------------------------------------


def _normalise_word(word: str) -> str:
    return re.sub(r"[^a-z/']", "", word.lower())


def canonical_room_name(text: str) -> tuple[str | None, float]:
    """Return a cleaned room name and a 0-1 vocabulary score, or ``(None, 0)``."""
    text = " ".join(str(text).split()).strip(" -:;,.")
    if not text:
        return None, 0.0
    letters = sum(ch.isalpha() for ch in text)
    digits = sum(ch.isdigit() for ch in text)
    if letters < 2 or digits > letters or len(text) > 28 or len(text.split()) > 4:
        return None, 0.0
    if text.casefold() in _STOPWORDS or _NON_ROOM_RE.search(text):
        return None, 0.0

    words = text.split()
    fixed_words = []
    hits = 0.0
    for word in words:
        norm = _normalise_word(word)
        if not norm:
            fixed_words.append(word)
            continue
        if norm in _VOCAB_SET or norm.rstrip("s") in _VOCAB_SET:
            hits += 1
            fixed_words.append(word)
            continue
        close = difflib.get_close_matches(norm, _FUZZY_TARGETS, n=1, cutoff=0.7)
        if close and len(norm) >= 4:
            hits += 0.8
            target = close[0]
            fixed_words.append(target.upper() if word.isupper() else target.capitalize())
        else:
            fixed_words.append(word)
    name = " ".join(fixed_words)
    score = hits / max(len(words), 1)
    return name, round(min(score, 1.0), 3)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def _points(bbox: Any) -> list[tuple[float, float]] | None:
    if bbox is None:
        return None
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox):
        x0, y0, x1, y1 = map(float, bbox)
        return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    try:
        return [(float(p[0]), float(p[1])) for p in bbox]
    except (TypeError, ValueError, IndexError):
        return None


def _to_reading_frame(x: float, y: float, rotation: int, size: tuple[int, int]) -> tuple[float, float]:
    """Map page pixels into the frame where the text reads upright.

    Mirrors ``np.rot90(image, k=rotation // 90)`` used by the OCR wrapper.
    """
    width, height = size
    k = (rotation // 90) % 4
    if k == 1:
        return y, width - x
    if k == 2:
        return width - x, height - y
    if k == 3:
        return height - y, x
    return x, y


class _Token:
    __slots__ = ("text", "conf", "page_box", "x0", "y0", "x1", "y1", "item")

    def __init__(self, item: dict, rotation: int, size: tuple[int, int]):
        pts = _points(item.get("bbox")) or [(0, 0)]
        self.item = item
        self.text = " ".join(str(item.get("text", "")).split())
        conf = item.get("confidence")
        self.conf = float(conf) if isinstance(conf, (int, float)) else 0.8
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        self.page_box = [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
        mapped = [_to_reading_frame(x, y, rotation, size) for x, y in pts]
        self.x0 = min(p[0] for p in mapped)
        self.x1 = max(p[0] for p in mapped)
        self.y0 = min(p[1] for p in mapped)
        self.y1 = max(p[1] for p in mapped)

    @property
    def h(self) -> float:
        return max(self.y1 - self.y0, 1.0)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _dedupe(tokens: list[_Token]) -> list[_Token]:
    """Drop repeated reads of the same text from multiple OCR passes."""
    kept: list[_Token] = []
    for token in sorted(tokens, key=lambda t: -t.conf):
        if any(_iou(token.page_box, other.page_box) > 0.3 for other in kept):
            continue
        kept.append(token)
    return kept


def _pair_cost(name: _Token, dim: _Token) -> float | None:
    """Lower is better; ``None`` when the two tokens cannot belong together."""
    line_h = max(name.h, dim.h)
    horizontal_slack = max(name.x1 - name.x0, dim.x1 - dim.x0) * 0.75 + line_h
    dx = abs(name.cx - dim.cx)

    # Name stacked above the size (the dominant convention).
    gap_below = dim.y0 - name.y1
    if dx <= horizontal_slack and -0.5 * line_h <= gap_below <= 2.5 * line_h:
        return max(gap_below, 0) + dx * 0.5
    # Size printed above the name.
    gap_above = name.y0 - dim.y1
    if dx <= horizontal_slack and -0.5 * line_h <= gap_above <= 1.5 * line_h:
        return line_h + max(gap_above, 0) + dx * 0.5
    # Same line: "Bed 2   3.0 x 3.2".
    if abs(name.cy - dim.cy) <= 0.6 * line_h:
        gap_right = dim.x0 - name.x1
        if -0.3 * line_h <= gap_right <= 4 * line_h:
            return 1.5 * line_h + max(gap_right, 0)
    return None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


_FORM_FIELD_RE = re.compile(
    r"^(?:trims|doors|subfloor|floorshield|dunlop\s*underlay|underlay|measured\s*by|"
    r"date|furniture|existing\s*covering|smooth\s*edge|architectural|standard|"
    r"concrete|wood|type|size|total|yes|no|name\s*and\s*address|stairs)$",
    re.IGNORECASE,
)


def _drop_form_header(items: list[dict]) -> list[dict]:
    """Remove the printed header block of measure-sheet forms.

    Site measure sheets print fields such as "Stairs", "Doors" and "Trims";
    without this they show up as rooms on every sheet.
    """
    generic = {"stairs", "yes", "no", "type", "size", "total", "date", "standard", "wood", "concrete"}
    field_boxes = []
    distinctive = set()
    for item in items:
        text = " ".join(str(item.get("text", "")).split())
        if not _FORM_FIELD_RE.match(text) or text.lower() in generic:
            continue
        points = _points(item.get("bbox"))
        if points:
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            field_boxes.append((min(xs), min(ys), max(xs), max(ys)))
            distinctive.add(text.lower())
    # Require several distinct form fields so a real "Stairs" room survives.
    if len(distinctive) < 3:
        return items
    x0 = min(b[0] for b in field_boxes)
    y0 = min(b[1] for b in field_boxes)
    x1 = max(b[2] for b in field_boxes)
    y1 = max(b[3] for b in field_boxes)
    pad = 0.04 * max(x1 - x0, y1 - y0)
    zone = (x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    kept = []
    for item in items:
        points = _points(item.get("bbox"))
        if points:
            cx = sum(p[0] for p in points) / len(points)
            cy = sum(p[1] for p in points) / len(points)
            if zone[0] <= cx <= zone[2] and zone[1] <= cy <= zone[3]:
                continue
        kept.append(item)
    return kept


def _group_rotation(item: dict) -> int:
    for key in ("ocr_rotation", "selected_page_rotation"):
        value = item.get(key)
        if value in (0, 90, 180, 270):
            return int(value)
    return 0


def extract_room_dimensions(
    text_items: Iterable[dict],
    image_size: tuple[int, int],
    include_unsized_rooms: bool = True,
    image: Any = None,
) -> list[dict[str, Any]]:
    """Return one record per room found in the text, with printed dimensions.

    ``text_items`` are OCR / PDF-text items (``text``, ``bbox`` in page pixels,
    optional ``confidence`` and ``ocr_rotation``). ``image_size`` is the page
    ``(width, height)`` in the same pixel space. Passing the page ``image``
    lets hand-drawn sketches use the drawn walls to decide which written
    lengths belong to which room.
    """
    text_items = _drop_form_header(list(text_items))
    groups: dict[int, list[dict]] = {}
    for item in text_items:
        if str(item.get("text", "")).strip():
            groups.setdefault(_group_rotation(item), []).append(item)
    masks = wall_masks(image) if image is not None else None

    rooms: list[dict[str, Any]] = []
    leftover_names: list[tuple[_Token, str, float, int]] = []
    all_tokens: list[_Token] = []
    for rotation, items in groups.items():
        tokens = _dedupe([_Token(item, rotation, image_size) for item in items])
        all_tokens.extend(tokens)
        group_rooms, unpaired = _extract_from_tokens(tokens, rotation)
        rooms.extend(group_rooms)
        leftover_names.extend((token, name, score, rotation) for token, name, score in unpaired)

    # Hand-drawn site-measure sketches write each wall length along its wall
    # ("3.87" under the room, "3.67" up the side) instead of "A x B". Wall
    # lengths may be written in any direction, so search the whole page.
    walls = _wall_measurements(_dedupe(all_tokens))
    page_extent = max((max(t.page_box[2], t.page_box[3]) for t in all_tokens), default=0.0)
    used_wall_ids: set[int] = set()
    for name_token, name, score, rotation in sorted(leftover_names, key=lambda n: -n[2]):
        sketch = None
        room_box = None
        if score >= 0.5:
            room_box = room_box_from_walls(masks, name_token.page_box) if masks else None
            sketch = _pair_wall_measurements(name_token, walls, page_extent, used_wall_ids, room_box)
        if sketch is not None:
            parsed, wall_tokens = sketch
            record = _room_record(name, name_token.text, score, name_token, None, parsed, rotation)
            record["dimension_bbox"] = _union_box(wall_tokens)
            record["room_bbox"] = room_box
            text_conf = min([record["confidence"]] + [t.conf for t in wall_tokens])
            agreement = parsed.get("shape_agreement")
            if agreement == "matches":
                # Two written lengths that match the drawn room's proportions
                # are strong evidence the pairing is right.
                record["confidence"] = round(text_conf * 0.95, 3)
                blocking = [r for r in record["review_reasons"]
                            if r not in ("unit_inferred", "paired_from_wall_measurements")]
                record["needs_review"] = bool(blocking) or record["confidence"] < 0.75
            else:
                record["confidence"] = round(text_conf * (0.5 if agreement == "disagrees" else 0.8), 3)
                record["needs_review"] = True
            rooms.append(record)
        elif include_unsized_rooms and score >= 0.75:
            rooms.append(_room_record(name, name_token.text, score, name_token, None, None, rotation))

    # Rooms read in different rotation groups may duplicate each other.
    unique: list[dict[str, Any]] = []
    # Compare by the name's position (sketch rooms may share a wall length);
    # unnamed rows fall back to the size's position.
    def identity_box(room):
        return room.get("name_bbox") or room.get("dimension_bbox")

    for room in sorted(rooms, key=lambda r: -r["confidence"]):
        box = identity_box(room)
        if box and any(
            identity_box(other) and _iou(box, identity_box(other)) > 0.3 for other in unique
        ):
            continue
        # Two name lines inside the same drawn room ("Theater" / "Room") are
        # one room: merge the names instead of listing it twice.
        same_room = next(
            (other for other in unique
             if room.get("room_bbox") and other.get("room_bbox")
             and _iou(room["room_bbox"], other["room_bbox"]) > 0.8),
            None,
        )
        if same_room is not None:
            first, second = sorted((same_room, room), key=lambda r: (r["name_bbox"] or [0, 0])[1])
            same_room["name"] = f"{first['name']} {second['name']}"
            same_room["name_raw"] = f"{first['name_raw']} / {second['name_raw']}"
            continue
        unique.append(room)

    # Reading order: top-to-bottom, left-to-right on the page.
    unique.sort(key=lambda r: ((r.get("name_bbox") or r.get("dimension_bbox") or [0, 0])[1] // 40,
                               (r.get("name_bbox") or r.get("dimension_bbox") or [0, 0])[0]))
    for index, room in enumerate(unique, 1):
        room["id"] = index
    return unique


def _extract_from_tokens(
    tokens: list[_Token], rotation: int
) -> tuple[list[dict[str, Any]], list[tuple[_Token, str, float]]]:
    """Pair names with ``A x B`` sizes; return rooms and the unpaired names."""
    dims: list[tuple[_Token, dict]] = []
    names: list[tuple[_Token, str, float]] = []
    inline: list[dict[str, Any]] = []

    for token in tokens:
        parsed = parse_room_dimension(token.text)
        if parsed:
            span = parsed.pop("_span")
            leftover = token.text
            if span:
                cleaned = _clean_ocr_numbers(token.text)
                leftover = (cleaned[:span[0]] + " " + cleaned[span[1]:]).strip()
            if len(leftover) > MAX_LABEL_TEXT:
                continue  # a sentence in the notes, e.g. "MIN. 1200mm X 900mm"
            name, score = canonical_room_name(leftover) if leftover else (None, 0.0)
            if name and score > 0:
                inline.append(_room_record(name, token.text, score, token, token, parsed, rotation))
            else:
                dims.append((token, parsed))
            continue
        name, score = canonical_room_name(token.text)
        if name:
            names.append((token, name, score))

    # Greedy global assignment, cheapest pairs first.
    candidates = []
    for d_index, (dim_token, _) in enumerate(dims):
        for n_index, (name_token, _, score) in enumerate(names):
            cost = _pair_cost(name_token, dim_token)
            if cost is None:
                continue
            if score == 0:
                # Unknown words only pair when they sit tight against the size.
                if cost > 1.2 * max(name_token.h, dim_token.h):
                    continue
                cost += name_token.h
            candidates.append((cost, d_index, n_index))
    candidates.sort()

    used_dims: set[int] = set()
    used_names: set[int] = set()
    rooms = list(inline)
    for cost, d_index, n_index in candidates:
        if d_index in used_dims or n_index in used_names:
            continue
        used_dims.add(d_index)
        used_names.add(n_index)
        name_token, name, score = names[n_index]
        dim_token, parsed = dims[d_index]

        # Multi-line names ("Master" over "Bedroom"): absorb aligned name
        # lines directly above the paired one.
        parts, raw_parts, top = [name], [name_token.text], name_token
        while True:
            above = None
            for other_index, (other, other_name, other_score) in enumerate(names):
                if other_index in used_names or other_score < 0.5:
                    continue
                gap = top.y0 - other.y1
                if -0.3 * top.h <= gap <= 0.8 * top.h and abs(other.cx - top.cx) <= max(top.x1 - top.x0, other.x1 - other.x0):
                    above = (other_index, other, other_name)
                    break
            if above is None or len(parts) >= 3:
                break
            used_names.add(above[0])
            parts.insert(0, above[2])
            raw_parts.insert(0, above[1].text)
            top = above[1]
        full_name = " ".join(parts)
        _, full_score = canonical_room_name(full_name)
        rooms.append(_room_record(
            full_name, " / ".join(raw_parts), max(score, full_score), top, dim_token, parsed, rotation,
            name_tokens=[top, name_token],
        ))

    for d_index, (dim_token, parsed) in enumerate(dims):
        if d_index not in used_dims:
            rooms.append(_room_record(None, None, 0.0, None, dim_token, parsed, rotation))

    unpaired = [entry for index, entry in enumerate(names) if index not in used_names]
    return rooms, unpaired


def wall_masks(image: Any, max_dimension: int = 1600) -> tuple[Any, Any, float] | None:
    """Masks of long horizontal and vertical pen/print lines (walls).

    Text strokes are short, so opening with long line kernels keeps walls and
    drops lettering. The light printed grid on measure sheets is excluded by
    the darkness threshold. Returns ``(horizontal, vertical, scale)``.
    """
    try:
        import cv2
        import numpy as np
    except ImportError:
        return None
    gray = np.asarray(image.convert("L")) if hasattr(image, "convert") else np.asarray(image)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    if scale < 1.0:
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Clamp: clean black-on-white images give an Otsu value near 0.
    ink = (gray <= min(max(otsu, 100), 200)).astype(np.uint8)
    length = max(25, int(0.025 * max(gray.shape)))
    # Thicken across the line direction first so wobbly hand-drawn walls
    # survive the long opening kernel.
    horizontal = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((7, 1), np.uint8)), cv2.MORPH_OPEN, np.ones((1, length), np.uint8)
    )
    vertical = cv2.morphologyEx(
        cv2.dilate(ink, np.ones((1, 7), np.uint8)), cv2.MORPH_OPEN, np.ones((length, 1), np.uint8)
    )
    return horizontal.astype(bool), vertical.astype(bool), scale


def room_box_from_walls(
    masks: tuple[Any, Any, float] | None, name_box: tuple[float, float, float, float] | list[float]
) -> list[float] | None:
    """Estimate the room around a label by casting rays to the nearest walls.

    Several parallel rays per direction are used and the median distance is
    taken, so a single ray escaping through a doorway does not matter.
    Returns ``[x0, y0, x1, y1]`` in page pixels, or ``None``.
    """
    if masks is None:
        return None
    import numpy as np

    horizontal, vertical, scale = masks
    mh, mw = horizontal.shape
    x0, y0, x1, y1 = (float(v) * scale for v in name_box)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    max_reach = 0.6 * max(mh, mw)

    def cast(mask, start, offsets, axis, step):
        hits = []
        for offset in offsets:
            o = int(round(offset))
            position = int(round(start))
            travelled = 0
            while 0 <= position < (mh if axis == 0 else mw) and travelled < max_reach:
                inside = 0 <= o < (mw if axis == 0 else mh)
                if inside and (mask[position, o] if axis == 0 else mask[o, position]):
                    hits.append(abs(position - start))
                    break
                position += step
                travelled += 1
        if len(hits) < max(3, len(offsets) // 2):
            return None
        return float(np.median(hits))

    span_x = np.linspace(x0, x1, 7)
    span_y = np.linspace(y0, y1, 7) if (y1 - y0) > 6 else np.linspace(cy - 3, cy + 3, 7)
    up = cast(horizontal, y0, span_x, 0, -1)
    down = cast(horizontal, y1, span_x, 0, 1)
    left = cast(vertical, x0, span_y, 1, -1)
    right = cast(vertical, x1, span_y, 1, 1)
    if None in (up, down, left, right):
        return None
    box = [(x0 - left) / scale, (y0 - up) / scale, (x1 + right) / scale, (y1 + down) / scale]
    if box[2] - box[0] < 2 * (x1 - x0) / scale * 0.5 or box[3] - box[1] <= 0:
        return None
    # A "room" spanning most of the sheet is the page border or title block.
    if (left + right + x1 - x0) > 0.6 * mw or (up + down + y1 - y0) > 0.6 * mh:
        return None
    return [round(v, 1) for v in box]


_WALL_RE = re.compile(r"^[-~=:]?\s*(\d{1,2})\s*[.,·\-]\s*(\d{1,2})\s*(m)?$", re.IGNORECASE)


def _wall_measurements(tokens: list[_Token]) -> list[tuple[_Token, float, str, bool]]:
    """Single decimal lengths (e.g. ``3.87``, ``3-87``) with their writing direction."""
    walls = []
    for token in tokens:
        match = _WALL_RE.match(token.text.strip())
        if not match:
            continue
        value = float(f"{match.group(1)}.{match.group(2)}")
        if not MIN_SIDE_M <= value <= 25.0:
            continue
        hyphen_fixed = "." not in token.text and "," not in token.text
        box_w = token.page_box[2] - token.page_box[0]
        box_h = token.page_box[3] - token.page_box[1]
        if box_h > box_w * 1.3:
            direction = "vertical"
        elif box_w > box_h * 1.3:
            direction = "horizontal"
        else:
            direction = "unknown"  # usable only by the nearby-numbers fallback
        walls.append((token, value, direction, hyphen_fixed))
    return walls


def _pair_wall_measurements(
    name: _Token,
    walls: list[tuple[_Token, float, str, bool]],
    page_extent: float,
    used_wall_ids: set[int] | None = None,
    room_box: list[float] | None = None,
) -> tuple[dict, list[_Token]] | None:
    """Combine wall lengths near a room name into length x width.

    Prefers one horizontally and one vertically written length (the usual
    sketch convention). Otherwise falls back to the two closest lengths when
    both sit right beside the name ("Bed 2  3.48  5.97"). When the drawn
    ``room_box`` is known, only lengths inside it (or on its walls) qualify,
    and the pair is checked against the box's proportions.
    """
    used_wall_ids = used_wall_ids if used_wall_ids is not None else set()
    radius = max(page_extent * 0.12, name.h * 6)
    near_radius = max(page_extent * 0.05, name.h * 4)
    ncx = (name.page_box[0] + name.page_box[2]) / 2
    ncy = (name.page_box[1] + name.page_box[3]) / 2
    if room_box is not None:
        bw, bh = room_box[2] - room_box[0], room_box[3] - room_box[1]
        margin = 0.1 * min(bw, bh) + min(name.page_box[2] - name.page_box[0], name.page_box[3] - name.page_box[1])
        allowed = (room_box[0] - margin, room_box[1] - margin, room_box[2] + margin, room_box[3] + margin)
        radius = near_radius = float("inf")
    best: dict[str, tuple[float, _Token, float, bool]] = {}
    nearby: list[tuple[float, _Token, float, bool]] = []
    by_direction: dict[str, list[tuple[float, _Token, float, bool]]] = {"horizontal": [], "vertical": []}
    for token, value, direction, fixed in walls:
        cx = (token.page_box[0] + token.page_box[2]) / 2
        cy = (token.page_box[1] + token.page_box[3]) / 2
        if room_box is not None and not (allowed[0] <= cx <= allowed[2] and allowed[1] <= cy <= allowed[3]):
            continue
        distance = ((cx - ncx) ** 2 + (cy - ncy) ** 2) ** 0.5
        if distance > radius:
            continue
        if direction not in best or distance < best[direction][0]:
            best[direction] = (distance, token, value, fixed)
        if direction in by_direction:
            by_direction[direction].append((distance, token, value, fixed))
        if distance <= near_radius and id(token) not in used_wall_ids:
            nearby.append((distance, token, value, fixed))

    issue = "paired_from_wall_measurements"
    shape_agreement = None
    if "horizontal" in best and "vertical" in best:
        chosen = [best["horizontal"], best["vertical"]]
        if room_box is not None and bw > 0 and bh > 0:
            # Horizontally written lengths measure the box's width. Among the
            # lengths inside this room, pick the pair that best fits the drawn
            # proportions (distance only breaks near-ties).
            drawn_ratio = bw / bh
            scale = max(bw, bh)

            def fit(h_entry, v_entry):
                mismatch = abs(math.log((h_entry[2] / v_entry[2]) / drawn_ratio))
                return mismatch + 0.15 * (h_entry[0] + v_entry[0]) / scale

            h_best, v_best = min(
                ((h, v) for h in by_direction["horizontal"] for v in by_direction["vertical"]),
                key=lambda pair: fit(*pair),
            )
            chosen = [h_best, v_best]
            difference = abs(math.log((h_best[2] / v_best[2]) / drawn_ratio))

            def centre(token):
                return ((token.page_box[0] + token.page_box[2]) / 2, (token.page_box[1] + token.page_box[3]) / 2)

            # Sketchers write a length along the wall it measures: a
            # horizontal length beside the top/bottom wall, a vertical one
            # beside the left/right wall.
            hx, hy = centre(h_best[1])
            vx, vy = centre(v_best[1])
            near_h_wall = min(abs(hy - room_box[1]), abs(hy - room_box[3])) <= 0.25 * bh
            near_v_wall = min(abs(vx - room_box[0]), abs(vx - room_box[2])) <= 0.25 * bw
            if difference <= math.log(1.2) and near_h_wall and near_v_wall:
                shape_agreement = "matches"
            elif difference > math.log(1.8):
                shape_agreement = "disagrees"
    else:
        nearby.sort(key=lambda entry: entry[0])
        if len(nearby) < 2:
            return None
        chosen = nearby[:2]
        issue = "paired_from_nearby_numbers"
        used_wall_ids.update(id(entry[1]) for entry in chosen)

    (_, a_token, a_value, a_fixed), (_, b_token, b_value, b_fixed) = chosen
    corrections = ["decimal_point_restored"] if (a_fixed or b_fixed) else []
    text = f"{a_token.text} (wall) x {b_token.text} (wall)"
    parsed = _finish(text, [a_value, b_value], "m", "inferred", corrections, None)
    parsed.pop("_span")
    parsed["issues"].append(issue)
    if shape_agreement == "disagrees":
        parsed["issues"].append("size_disagrees_with_drawing")
    parsed["shape_agreement"] = shape_agreement
    return parsed, [a_token, b_token]


def _union_box(tokens: list[_Token]) -> list[float]:
    return [
        min(t.page_box[0] for t in tokens),
        min(t.page_box[1] for t in tokens),
        max(t.page_box[2] for t in tokens),
        max(t.page_box[3] for t in tokens),
    ]


def _room_record(
    name: str | None,
    name_raw: str | None,
    name_score: float,
    name_token: _Token | None,
    dim_token: _Token | None,
    parsed: dict | None,
    rotation: int,
    name_tokens: list[_Token] | None = None,
) -> dict[str, Any]:
    issues = list(parsed["issues"]) if parsed else ["no_printed_dimension"]
    if name is None:
        issues.append("no_room_name")
    elif name_score < 0.5:
        issues.append("unrecognised_room_name")
    confidences = [t.conf for t in (name_token, dim_token) if t is not None]
    confidence = min(confidences) if confidences else 0.0
    if name is None or parsed is None:
        confidence *= 0.6
    elif name_score < 0.5:
        confidence *= 0.8
    if parsed and "implausible_size" in parsed["issues"]:
        confidence *= 0.4
    if parsed and parsed["corrections"]:
        confidence *= 0.9
    # Inferring metres for "3.6 x 4.2" is the normal case on these plans and
    # does not by itself require review; everything else does.
    blocking = [issue for issue in issues if issue != "unit_inferred"]
    name_box_tokens = [t for t in (name_tokens or [name_token]) if t is not None]
    return {
        "id": None,
        "name": name,
        "name_raw": name_raw,
        "dimension_text": parsed["dimension_text"] if parsed else None,
        "length_m": parsed["length_m"] if parsed else None,
        "width_m": parsed["width_m"] if parsed else None,
        "area_m2": parsed["area_m2"] if parsed else None,
        "unit": parsed["unit"] if parsed else None,
        "unit_source": parsed["unit_source"] if parsed else None,
        "corrections": parsed["corrections"] if parsed else [],
        "confidence": round(confidence, 3),
        "needs_review": bool(blocking) or confidence < 0.75,
        "review_reasons": issues,
        "name_bbox": _union_box(name_box_tokens) if name_box_tokens else None,
        "dimension_bbox": dim_token.page_box if dim_token else None,
        "room_bbox": None,
        "text_rotation": rotation,
    }


def summarise_rooms(rooms: list[dict[str, Any]]) -> dict[str, Any]:
    """Totals for rooms with a usable printed size."""
    sized = [room for room in rooms if room.get("area_m2") is not None]
    return {
        "room_count": len(rooms),
        "sized_room_count": len(sized),
        "review_count": sum(1 for room in rooms if room.get("needs_review")),
        "total_area_m2": round(sum(room["area_m2"] for room in sized), 2),
    }
