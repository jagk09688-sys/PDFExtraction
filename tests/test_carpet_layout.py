import random

import pytest

from carpet_layout import (
    is_usually_carpeted, plan_carpet, rooms_from_schedule, split_options, split_room, verify_plan,
)

# Job 21406 (37 Robert St, Bulleen), verified against the drawings by hand.
DWELLING_1 = [
    ("Master", 4.0, 4.0), ("Master's WIR", 2.1, 1.51), ("Bed 1", 4.02, 3.965), ("Bed 1's WIR", 3.36, 1.765),
    ("Bed 2 + robe", 4.2, 3.1), ("Bed 3 + robe", 4.2, 3.1), ("Retreat", 3.52, 2.73),
    ("Hallway A", 4.025, 1.225), ("Hallway B", 4.65, 1.08),
]
DWELLING_2 = [
    ("Master", 4.0, 4.0), ("Master's WIR", 2.09, 1.61), ("Bed 1", 4.0, 4.64), ("Bed 1's WIR", 2.275, 1.5),
    ("Bed 2 + robe", 4.4, 3.1), ("Bed 3 + robe", 4.4, 3.1), ("Retreat", 3.885, 3.21),
    ("Hallway A", 1.48, 1.345), ("Hallway B", 1.04, 0.79), ("Landing", 2.24, 1.135),
]


def rooms(rows):
    return [{"name": n, "length_m": a, "width_m": b} for n, a, b in rows]


def covered_area(plan):
    return sum(p["across_m"] * p["along_m"] for d in plan["drops"] for p in d["pieces"])


def test_job_21406_matches_hand_plan():
    plan = plan_carpet(rooms(DWELLING_1), 3.66)
    assert plan["net_lm"] == pytest.approx(27.02, abs=0.01)
    assert plan["total_lm"] == pytest.approx(27.82, abs=0.01)
    assert plan["floor_area_m2"] == pytest.approx(86.64, abs=0.01)
    assert verify_plan(plan) == []

    plan2 = plan_carpet(rooms(DWELLING_2), 3.66)
    assert plan2["total_lm"] <= 26.61 + 1e-6  # hand plan was 26.57; never much worse
    assert verify_plan(plan2) == []


@pytest.mark.parametrize("roll", [3.66, 4.0])
def test_plans_are_valid_and_cover_every_room(roll):
    for rows in (DWELLING_1, DWELLING_2):
        plan = plan_carpet(rooms(rows), roll)
        assert verify_plan(plan) == []
        assert covered_area(plan) == pytest.approx(plan["floor_area_m2"], abs=0.02)
        assert plan["net_lm"] <= plan["room_by_room_lm"] + 1e-6


def test_wider_roll_uses_fewer_metres_here():
    narrow = plan_carpet(rooms(DWELLING_1), 3.66)
    wide = plan_carpet(rooms(DWELLING_1), 4.0)
    assert wide["net_lm"] < narrow["net_lm"]


def test_random_rooms_never_overlap_and_are_fully_covered():
    rng = random.Random(7)
    for _ in range(300):
        roll = rng.choice([3.66, 4.0])
        rows = [(f"R{i}", round(rng.uniform(0.6, 9.0), 3), round(rng.uniform(0.6, 7.5), 3))
                for i in range(rng.randint(1, 12))]
        plan = plan_carpet(rooms(rows), roll, trim_m=0.1)
        assert verify_plan(plan) == [], rows
        area = sum(a * b for _, a, b in rows)
        # Infill slivers under 1 cm are not cut (carpet is stretched to the wall).
        assert covered_area(plan) == pytest.approx(area, abs=0.01 * 9 * len(rows)), rows
        assert covered_area(plan) <= area + 1e-3
        assert plan["total_lm"] == pytest.approx(plan["net_lm"] + 0.1 * plan["drop_count"], abs=0.011)
        # Can never beat the floor area spread over the roll width.
        assert plan["net_lm"] * roll >= area - 1e-6


def test_split_room_cases():
    pieces, how = split_room("Bed", 3.0, 3.5, 3.66)
    assert len(pieces) == 1 and pieces[0].rotatable and how == "one piece"
    pieces, _ = split_room("Hall", 6.0, 1.2, 3.66)
    assert [(p.across, p.along) for p in pieces] == [(1.2, 6.0)]
    pieces, how = split_room("Living", 5.0, 4.0, 3.66)
    assert len(pieces) == 2 and pieces[0].across == 3.66
    assert pieces[0].along == pieces[1].along  # infill runs the same way as the room
    assert pieces[1].across == pytest.approx(5.0 + 4.0 - pieces[0].along - 3.66)
    assert "infill" in how
    options = split_options("Living", 5.0, 4.0, 3.66)
    assert len(options) == 2
    assert sorted(o[0][1].across for o in options) == pytest.approx([0.34, 1.34])
    pieces, _ = split_room("Exact", 7.32, 5.0, 3.66)
    assert [p.across for p in pieces] == [3.66, 3.66]


def test_bad_and_excluded_rows_are_ignored():
    plan = plan_carpet([
        {"name": "Ok", "length_m": 3, "width_m": 3},
        {"name": "Off", "length_m": 3, "width_m": 3, "include": False},
        {"name": "Blank", "length_m": None, "width_m": 3},
        {"name": "Text", "length_m": "abc", "width_m": 3},
        {"name": "Zero", "length_m": 0, "width_m": 3},
    ], 3.66, trim_m=0)
    assert plan["room_count"] == 1 and plan["total_lm"] == 3.0
    assert plan_carpet([], 3.66)["total_lm"] == 0
    with pytest.raises(ValueError):
        plan_carpet(rooms(DWELLING_1), 0)


def test_rooms_from_schedule_defaults():
    rows = rooms_from_schedule([
        {"name": "Bed 1", "length_m": 4.0, "width_m": 3.6},
        {"name": "Ensuite", "length_m": 2.4, "width_m": 1.8},
        {"name": "Retreat", "length_m": None, "width_m": None},
        {"name": "Bed 1", "length_m": 4.0, "width_m": 3.6},  # duplicate reading
    ])
    assert [r["name"] for r in rows] == ["Bed 1", "Ensuite", "Retreat"]
    assert [r["include"] for r in rows] == [True, False, False]
    assert is_usually_carpeted("Master") and not is_usually_carpeted("L'DRY")


def test_carpet_plan_api_and_pages():
    from app import app
    client = app.test_client()
    resp = client.post("/api/carpet_plan", json={"rooms": rooms(DWELLING_1), "roll_width_m": 3.66})
    assert resp.status_code == 200
    assert resp.get_json()["net_lm"] == pytest.approx(27.02, abs=0.01)
    resp = client.post("/api/carpet_plan", json={"rooms": rooms(DWELLING_1), "roll_width_m": 4})
    assert resp.status_code == 200 and resp.get_json()["roll_width_m"] == 4.0
    assert client.post("/api/carpet_plan", json={"rooms": "x"}).status_code == 400
    assert client.post("/api/carpet_plan", json={"rooms": [], "roll_width_m": 0}).status_code == 400
    page = client.get("/calculator")
    assert page.status_code == 200 and b"Carpet calculator" in page.data and b"4.00 m" in page.data
    assert b"/calculator" in client.get("/").data
