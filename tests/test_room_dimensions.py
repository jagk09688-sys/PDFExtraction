import io

from PIL import Image

import app as floorplan_app
from room_dimensions import (
    canonical_room_name,
    extract_room_dimensions,
    parse_room_dimension,
    summarise_rooms,
)


def _item(text, x0, y0, x1, y1, rotation=0, confidence=0.99):
    return {
        "text": text,
        "bbox": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
        "confidence": confidence,
        "ocr_rotation": rotation,
    }


def test_parse_unitless_metres_millimetres_and_explicit_units():
    metres = parse_room_dimension("3.0×3.5")
    assert (metres["length_m"], metres["width_m"], metres["area_m2"]) == (3.5, 3.0, 10.5)
    assert metres["unit"] == "m" and metres["unit_source"] == "inferred"

    millimetres = parse_room_dimension("3600 x 4200")
    assert (millimetres["length_m"], millimetres["width_m"]) == (4.2, 3.6)
    assert millimetres["unit"] == "mm"

    printed = parse_room_dimension("360 x 420 cm")
    assert (printed["length_m"], printed["width_m"]) == (4.2, 3.6)
    assert printed["unit_source"] == "printed"

    feet = parse_room_dimension("12'-6\" x 10'-0\"")
    assert feet["unit"] == "ft/in"
    assert abs(feet["length_m"] - 3.81) < 0.01

    assert parse_room_dimension("Garage") is None
    assert parse_room_dimension("139m2") is None


def test_parse_repairs_common_ocr_errors_and_flags_them():
    dropped_decimal = parse_room_dimension("4.3×33")
    assert (dropped_decimal["length_m"], dropped_decimal["width_m"]) == (4.3, 3.3)
    assert "decimal_point_restored" in dropped_decimal["corrections"]

    letter_zero = parse_room_dimension("3.O x 4.2")
    assert (dropped_decimal is not None) and letter_zero["width_m"] == 3.0
    assert "ocr_character_fix" in letter_zero["corrections"]

    implausible = parse_room_dimension("5×0.0")
    assert implausible["area_m2"] is None
    assert "implausible_size" in implausible["issues"]


def test_parse_mixed_formats_and_flags_unlikely_sizes():
    mixed = parse_room_dimension("4.800×2 400")
    assert (mixed["length_m"], mixed["width_m"]) == (4.8, 2.4)

    door = parse_room_dimension("820×2340")
    assert "possible_door_or_window" in door["issues"]
    assert "possible_door_or_window" not in parse_room_dimension("2.90 x 2.90")["issues"]

    dropped = parse_room_dimension("5×33")
    assert "unusually_large" in dropped["issues"]


def test_notes_and_junk_lines_do_not_become_rooms():
    items = [
        _item("SANITARY COMPARTMENTS DEEMED TO HAVE A MIN. 1200mm X 900mm", 0, 0, 900, 30),
        _item("_EBSTFLQOREXJEBNALWALL", 100, 300, 300, 330),
        _item("GARAGE", 150, 335, 250, 365),
        _item("6 x 5.5m", 150, 370, 250, 400),
    ]
    rooms = extract_room_dimensions(items, (1000, 1000))
    sized = [room for room in rooms if room["length_m"] is not None]
    assert len(sized) == 1
    assert sized[0]["name"] == "GARAGE"


def test_canonical_room_name_fixes_ocr_typos_and_rejects_noise():
    assert canonical_room_name("Bedieom")[0] == "Bedroom"
    assert canonical_room_name("Lounge")[1] == 1.0
    assert canonical_room_name("Not to Scale")[0] is None
    assert canonical_room_name("N")[0] is None


def test_pairs_names_with_sizes_below_and_merges_two_line_names():
    items = [
        _item("Garage", 100, 100, 200, 130),
        _item("6.1×6.0", 100, 135, 200, 165),
        _item("Master", 400, 100, 500, 130),
        _item("Bedroom", 395, 135, 505, 165),
        _item("3.5x6.1", 400, 170, 500, 200),
        _item("Kitchen", 700, 100, 800, 130),
        _item("2.3 x 4.6", 1000, 600, 1100, 630),
    ]
    rooms = extract_room_dimensions(items, (1200, 800))
    by_name = {room["name"]: room for room in rooms}

    assert by_name["Garage"]["length_m"] == 6.1
    assert by_name["Garage"]["needs_review"] is False
    assert by_name["Master Bedroom"]["area_m2"] == 21.35
    assert by_name["Kitchen"]["length_m"] is None
    assert "no_printed_dimension" in by_name["Kitchen"]["review_reasons"]
    unlabelled = by_name[None]
    assert unlabelled["width_m"] == 2.3 and unlabelled["needs_review"] is True

    summary = summarise_rooms(rooms)
    assert summary["sized_room_count"] == 3
    assert summary["total_area_m2"] == round(36.6 + 21.35 + 10.58, 2)


def test_pairs_text_on_upside_down_scans():
    # A plan scanned upside down: the name is *below* the size on the page,
    # but above it once the page is turned the right way up.
    width, height = 1000, 1000
    items = [
        _item("Lounge", 800, 835, 900, 865, rotation=180),
        _item("6.1 x 4.8", 800, 800, 900, 830, rotation=180),
        _item("Study", 300, 300, 380, 330, rotation=180),
        _item("3.0x2.3", 300, 265, 380, 295, rotation=180),
    ]
    rooms = extract_room_dimensions(items, (width, height))
    by_name = {room["name"]: room for room in rooms}
    assert by_name["Lounge"]["dimension_text"] == "6.1 x 4.8"
    assert by_name["Study"]["area_m2"] == 6.9
    assert all(room["text_rotation"] == 180 for room in rooms)


def test_hand_drawn_sketch_combines_wall_measurements():
    # Site-measure sketch: width written under the room, height up the wall.
    items = [
        _item("Bed", 1100, 2630, 1310, 2670),
        _item("3-87", 1118, 2894, 1281, 2967),       # horizontal text
        _item("3.67", 882, 2705, 954, 2854),         # vertical text (tall box)
        _item("5.3", 1800, 1230, 1945, 1300),        # legend far away
    ]
    rooms = extract_room_dimensions(items, (2400, 3300))
    bed = next(room for room in rooms if room["name"] == "Bed")
    assert (bed["length_m"], bed["width_m"]) == (3.87, 3.67)
    assert bed["needs_review"] is True
    assert "paired_from_wall_measurements" in bed["review_reasons"]


def _sketch_image():
    """Two drawn rooms side by side, like a site-measure sketch."""
    from PIL import ImageDraw

    image = Image.new("RGB", (1600, 1000), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle([100, 100, 700, 500], outline="black", width=6)     # 6 x 4 room
    draw.rectangle([700, 100, 1000, 700], outline="black", width=6)    # 3 x 6 room
    return image


def test_sketch_uses_drawn_walls_to_pick_the_right_lengths():
    items = [
        _item("Lounge", 350, 280, 470, 320),
        _item("6.00", 360, 120, 460, 160),     # top wall of the lounge
        _item("4.00", 640, 250, 680, 360),     # right wall of the lounge (vertical text)
        _item("Bed", 820, 380, 900, 420),
        _item("3.00", 800, 640, 900, 680),     # bottom wall of the bedroom
        _item("6.10", 940, 300, 980, 410),     # right wall of the bedroom
    ]
    rooms = extract_room_dimensions(items, (1600, 1000), image=_sketch_image())
    by_name = {room["name"]: room for room in rooms}

    assert (by_name["Lounge"]["length_m"], by_name["Lounge"]["width_m"]) == (6.0, 4.0)
    assert (by_name["Bed"]["length_m"], by_name["Bed"]["width_m"]) == (6.1, 3.0)
    # Lengths that match the drawn proportions are trusted.
    assert by_name["Lounge"]["needs_review"] is False
    assert by_name["Lounge"]["room_bbox"] is not None


def test_sketch_flags_lengths_that_contradict_the_drawing():
    items = [
        _item("Lounge", 350, 280, 470, 320),
        _item("2.00", 360, 120, 460, 160),     # says 2 m wide; drawing is 1.5x taller-than-wide inverse
        _item("6.00", 640, 250, 680, 360),
    ]
    lounge = extract_room_dimensions(items, (1600, 1000), image=_sketch_image())[0]
    assert "size_disagrees_with_drawing" in lounge["review_reasons"]
    assert lounge["needs_review"] is True


def test_measure_sheet_header_fields_are_not_rooms():
    header = [
        _item(text, 20, 100 + i * 120, 120, 140 + i * 120)
        for i, text in enumerate(["Trims", "Doors", "Stairs", "Dunlop Underlay", "FloorShield", "Measured By"])
    ]
    items = header + [_item("Bed 2", 600, 400, 700, 440), _item("3.0 x 3.2", 600, 445, 700, 480)]
    rooms = extract_room_dimensions(items, (1200, 1200))
    assert [room["name"] for room in rooms] == ["Bed 2"]


def test_same_line_name_and_size():
    rooms = extract_room_dimensions([_item("Bed 2 3.0 x 3.2", 10, 10, 200, 40)], (400, 100))
    assert rooms[0]["name"] == "Bed 2"
    assert rooms[0]["length_m"] == 3.2


def test_api_room_dimensions_accepts_image_uploads(monkeypatch):
    def fake_text(image, pdf_bytes=None, page_number=0):
        assert pdf_bytes is None
        return [
            _item("Lounge", 100, 100, 200, 130),
            _item("6.1 x 4.8", 100, 135, 200, 165),
        ]

    monkeypatch.setattr(floorplan_app, "collect_page_text", fake_text)
    buffer = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buffer, format="PNG")
    client = floorplan_app.app.test_client()

    response = client.post(
        "/api/room_dimensions",
        data={"pdf": (io.BytesIO(buffer.getvalue()), "plan.png")},
        content_type="multipart/form-data",
    )

    assert response.status_code == 200
    payload = response.get_json()
    assert payload["summary"]["sized_room_count"] == 1
    room = payload["pages"][0]["rooms"][0]
    assert room["name"] == "Lounge"
    assert (room["length_m"], room["width_m"]) == (6.1, 4.8)


def test_api_rejects_unsupported_files():
    client = floorplan_app.app.test_client()
    response = client.post(
        "/api/room_dimensions",
        data={"pdf": (io.BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400


def test_fill_printed_sizes_from_schedule_matches_label_inside_polygon():
    rooms = [{"polygon": [[0, 0], [300, 0], [300, 300], [0, 300]], "room_name": ""}]
    schedule = [{
        "name": "Study", "dimension_text": "3.0x2.3", "length_m": 3.0, "width_m": 2.3,
        "dimension_bbox": [100, 100, 160, 120],
    }]
    floorplan_app.fill_printed_sizes_from_schedule(rooms, schedule)
    assert rooms[0]["printed_dimensions"][0]["length_m"] == 3.0
    assert rooms[0]["room_name"] == "Study"
