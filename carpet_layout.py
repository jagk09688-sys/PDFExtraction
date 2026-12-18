"""Broadloom carpet planning: linear metres of roll needed for a set of rooms.

Rooms are rectangles (length x width in metres). The planner:

1. Splits each room into pieces cut along the roll. A room that fits across the
   roll is one piece. A wider room gets full-width drops plus one narrow infill
   strip running the same way (so the pile direction matches inside the room).
2. Packs every piece into a single strip of the chosen roll width using a
   guillotine "shelf" layout: each drop is a shelf as long as its tallest piece,
   and the space beside and below shorter pieces is filled with other pieces
   (robes, hallways, infill strips) before a new drop is started.
3. Reports net linear metres, linear metres including an end trim per drop,
   roll area, waste %, and a room-by-room figure (every room cut separately)
   for comparison.

Only whole-room pieces may be turned 90 degrees; full-width drops and infill
strips keep their room's direction.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

STANDARD_ROLL_WIDTHS = (3.66, 4.0)
DEFAULT_TRIM_M = 0.10  # 50 mm at each end of every drop
EPS = 1e-9


@dataclass
class Piece:
    room: str
    label: str
    across: float  # size across the roll width
    along: float   # size along the roll (uses linear metres)
    rotatable: bool

    def orientations(self):
        yield self.across, self.along, False
        if self.rotatable and abs(self.across - self.along) > EPS:
            yield self.along, self.across, True


@dataclass
class Placement:
    room: str
    label: str
    across: float
    along: float
    x: float  # offset across the roll from the drop's edge
    y: float  # offset along the drop from its start


@dataclass
class Drop:
    run: float
    placements: list = field(default_factory=list)


def _clean_rooms(rooms):
    cleaned = []
    for index, room in enumerate(rooms, 1):
        if room.get('include') is False:
            continue
        try:
            length = float(room.get('length_m'))
            width = float(room.get('width_m'))
        except (TypeError, ValueError):
            continue
        if not (length > 0 and width > 0) or math.isnan(length) or math.isnan(width):
            continue
        name = str(room.get('name') or f'Room {index}').strip() or f'Room {index}'
        cleaned.append({'name': name, 'length_m': length, 'width_m': width})
    return cleaned


def split_options(name: str, length: float, width: float, roll: float):
    """Ways to lay one room: a list of (pieces, description).

    A room that fits across the roll has one option. A room wider than the roll
    both ways can run either direction: full drops plus one infill strip that
    runs the same way, so the planner tries both.
    """
    long_side, short_side = max(length, width), min(length, width)
    if long_side <= roll + EPS:
        return [([Piece(name, name, long_side, short_side, True)], 'one piece')]
    if short_side <= roll + EPS:
        return [([Piece(name, name, short_side, long_side, False)], 'one piece')]
    options = []
    for across, along in ((length, width), (width, length)):
        full = int(math.floor((across + EPS) / roll))
        rest = across - full * roll
        if rest < 0.01:  # under 1 cm: the carpet is stretched to the wall
            rest = 0.0
        pieces = [Piece(name, f'{name} (drop {i + 1})', roll, along, False) for i in range(full)]
        if rest:
            pieces.append(Piece(name, f'{name} (infill)', rest, along, False))
        description = (f'{full} full drop{"s" if full > 1 else ""} {along:.2f} m long'
                       + (f' + {rest:.2f} m infill' if rest else ''))
        options.append((pieces, description))
    if abs(length - width) < EPS:
        options = options[:1]
    return options


def split_room(name: str, length: float, width: float, roll: float):
    """Cheapest single way to lay a room on its own (fewest metres of full drops)."""
    options = split_options(name, length, width, roll)
    return min(options, key=lambda o: (sum(p.along for p in o[0]), sum(p.across * p.along for p in o[0])))


def _fill(region_x, region_y, width, height, pieces, drop):
    """Fill a width x height region (guillotine), placing pieces in columns."""
    x = 0.0
    while True:
        choice = None
        for index, piece in enumerate(pieces):
            for across, along, _ in piece.orientations():
                if across <= width - x + EPS and along <= height + EPS:
                    # Prefer the longest piece, then the widest: fills the region best.
                    key = (along, across)
                    if choice is None or key > choice[0]:
                        choice = (key, index, across, along)
        if choice is None:
            return
        _, index, across, along = choice
        piece = pieces.pop(index)
        drop.placements.append(Placement(piece.room, piece.label, across, along, region_x + x, region_y))
        # Space below this piece in its column.
        if height - along > 0.05:
            _fill(region_x + x, region_y + along, across, height - along, pieces, drop)
        x += across


def _starting_orientation(piece, roll, prefer_long_runs):
    """Orientation used when a piece starts a new drop."""
    options = [o for o in piece.orientations() if o[0] <= roll + EPS]
    options.sort(key=lambda o: o[1], reverse=prefer_long_runs)
    return options[0][0], options[0][1]


def _pack(pieces, roll, prefer_long_runs):
    """Lay pieces into drops. Each drop starts with the longest piece left; the
    space beside it is then filled column by column (guillotine cuts)."""
    pieces = list(pieces)
    drops = []
    while pieces:
        # Full-width drops first, then the longest run.
        pieces.sort(
            key=lambda p: (p.across >= roll - EPS, _starting_orientation(p, roll, prefer_long_runs)[1]),
            reverse=True,
        )
        first = pieces.pop(0)
        across, along = _starting_orientation(first, roll, prefer_long_runs)
        drop = Drop(run=along)
        drop.placements.append(Placement(first.room, first.label, across, along, 0.0, 0.0))
        _fill(across, 0.0, roll - across, along, pieces, drop)
        drops.append(drop)
    return drops


def plan_carpet(rooms, roll_width: float = 3.66, trim_m: float = DEFAULT_TRIM_M):
    """Plan broadloom cuts for ``rooms`` (dicts with name, length_m, width_m, include)."""
    roll = float(roll_width)
    if not roll > 0:
        raise ValueError('Roll width must be greater than zero.')
    trim = max(0.0, float(trim_m or 0.0))
    cleaned = _clean_rooms(rooms)

    room_rows, room_options = [], []
    naive_total = 0.0
    for room in cleaned:
        options = split_options(room['name'], room['length_m'], room['width_m'], roll)
        room_options.append(options)
        single, _ = split_room(room['name'], room['length_m'], room['width_m'], roll)
        # Room-by-room: every piece cut as its own drop, no offcut reuse.
        if len(single) == 1 and single[0].rotatable:
            naive = min(single[0].across, single[0].along)
        else:
            naive = sum(piece.along for piece in single)
        naive_total += naive
        room_rows.append({
            'name': room['name'],
            'length_m': round(room['length_m'], 3),
            'width_m': round(room['width_m'], 3),
            'area_m2': round(room['length_m'] * room['width_m'], 2),
            'laid_as': None,
            'room_by_room_lm': round(naive, 3),
        })

    # Try each direction for rooms wider than the roll (all combinations for up
    # to 8 such rooms, otherwise each room's cheapest way), with two packing
    # strategies, and keep the layout needing the fewest metres incl. trim.
    choice_rooms = [i for i, opts in enumerate(room_options) if len(opts) > 1]
    if len(choice_rooms) <= 8:
        combos = list(itertools.product(*[range(len(room_options[i])) for i in choice_rooms]))
    else:
        combos = [tuple(0 for _ in choice_rooms)]
    best = None
    for combo in combos:
        picks = [0] * len(room_options)
        for i, option_index in zip(choice_rooms, combo):
            picks[i] = option_index
        pieces = [piece for options, pick in zip(room_options, picks) for piece in options[pick][0]]
        for prefer_long in (False, True):
            drops = _pack(pieces, roll, prefer_long)
            net = sum(d.run for d in drops)
            total = net + trim * len(drops)
            if best is None or total < best[0] - EPS:
                best = (total, net, drops, picks)
    if best is None:
        net_lm, drops, picks = 0.0, [], []
    else:
        _, net_lm, drops, picks = best
    for row, options, pick in zip(room_rows, room_options, picks):
        row['laid_as'] = options[pick][1]

    floor_area = sum(r['area_m2'] for r in room_rows)
    roll_area = net_lm * roll
    drops_out = []
    for number, drop in enumerate(drops, 1):
        drops_out.append({
            'drop': number,
            'run_m': round(drop.run, 3),
            'run_with_trim_m': round(drop.run + trim, 3),
            'pieces': [
                {'room': p.room, 'label': p.label, 'across_m': round(p.across, 3), 'along_m': round(p.along, 3),
                 'offset_across_m': round(p.x, 3), 'offset_along_m': round(p.y, 3)}
                for p in drop.placements
            ],
        })
    return {
        'roll_width_m': roll,
        'trim_per_drop_m': trim,
        'room_count': len(room_rows),
        'floor_area_m2': round(floor_area, 2),
        'drop_count': len(drops),
        'net_lm': round(net_lm, 2),
        'total_lm': round(net_lm + trim * len(drops), 2),
        'roll_area_m2': round(roll_area, 2),
        'waste_pct': round((roll_area / floor_area - 1) * 100, 1) if floor_area else 0.0,
        'room_by_room_lm': round(naive_total, 2),
        'rooms': room_rows,
        'drops': drops_out,
    }


def verify_plan(plan) -> list[str]:
    """Return problems found in a plan (pieces overlapping or outside their drop)."""
    problems = []
    roll = plan['roll_width_m']
    for drop in plan['drops']:
        boxes = []
        for piece in drop['pieces']:
            x0, y0 = piece['offset_across_m'], piece['offset_along_m']
            x1, y1 = x0 + piece['across_m'], y0 + piece['along_m']
            if x1 > roll + 1e-3 or y1 > drop['run_m'] + 1e-3:
                problems.append(f"drop {drop['drop']}: {piece['label']} does not fit")
            for other in boxes:
                if x0 < other[2] - 1e-3 and other[0] < x1 - 1e-3 and y0 < other[3] - 1e-3 and other[1] < y1 - 1e-3:
                    problems.append(f"drop {drop['drop']}: {piece['label']} overlaps {other[4]}")
            boxes.append((x0, y0, x1, y1, piece['label']))
    return problems


# Rooms that are normally tiled, timber or outdoors. They are still listed so
# the user can tick them, but they start unticked.
HARD_FLOOR_WORDS = (
    'bath', 'ens', 'wc', 'toilet', 'powder', 'pwdr', 'laundry', "l'dry", 'ldry', 'kitchen', 'kit',
    'pantry', 'ptry', 'garage', 'carport', 'porch', 'deck', 'alfresco', 'balcony', 'patio', 'verandah',
    'veranda', 'terrace', 'shower', 'store', 'plant', 'void', 'stair', 'lift', 'warehouse', 'workshop',
)


def is_usually_carpeted(name: str) -> bool:
    lowered = (name or '').lower()
    return not any(word in lowered for word in HARD_FLOOR_WORDS)


def rooms_from_schedule(schedule) -> list[dict]:
    """Calculator rows from extracted rooms: sized rooms first, then names to fill in."""
    rows, seen = [], set()
    for room in schedule or []:
        name = (room.get('name') or '').strip()
        length, width = room.get('length_m'), room.get('width_m')
        sized = bool(length and width)
        key = (name.lower(), length, width)
        if key in seen or (not name and not sized):
            continue
        seen.add(key)
        rows.append({
            'name': name or 'Unlabelled room',
            'length_m': length if sized else None,
            'width_m': width if sized else None,
            'include': sized and is_usually_carpeted(name),
            'carpet_like': is_usually_carpeted(name),
            'needs_review': bool(room.get('needs_review')),
        })
    rows.sort(key=lambda row: row['length_m'] is None)
    return rows
