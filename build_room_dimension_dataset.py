"""Build one JSON file of room-dimension labels for the whole commercial dataset.

For every rendered page in ``commercial_dataset/projects/*/pages`` this runs
the same OCR + room-schedule extraction the web app uses, and writes:

* page metadata (image path, size, detected text rotation, train/val split),
* ``rooms``: room name, printed text, length/width/area in metres, bounding
  boxes for the name and the size, confidence and review flags,
* ``ocr_tokens``: every OCR text box, for training layout / token models,
* ``verified_totals``: per-project carpet and hard-flooring totals from
  ``DatasetExcelPdfLm.xlsx`` (human-entered ground truth, project level).

Room rows are automatic labels (``label_source = "auto_ocr"``). Rows with
``needs_review = false`` are high-confidence; correct the rest (or set
``verified = true`` after checking) before treating them as ground truth.

OCR output is cached per page in ``<project>/ocr_cache/`` so re-runs are fast.

Usage::

    python build_room_dimension_dataset.py
    python build_room_dimension_dataset.py --projects PLAN-45808-03-JUN-2026-14-39-51
    python build_room_dimension_dataset.py --refresh-ocr --output my_dataset.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import warnings
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

Image.MAX_IMAGE_PIXELS = None
warnings.filterwarnings("ignore", category=Image.DecompressionBombWarning)

from room_dimensions import extract_room_dimensions, summarise_rooms

# v2: OCR keeps confident readings from secondary text rotations.
OCR_CACHE_VERSION = 2
DATASET_VERSION = 1


def _split_for(project_id: str, val_percent: int) -> str:
    """Deterministic project-level split so pages never leak across splits."""
    bucket = int(hashlib.sha1(project_id.encode("utf-8")).hexdigest(), 16) % 100
    return "val" if bucket < val_percent else "train"


def load_verified_totals(xlsx_path: Path) -> dict[str, list[dict]]:
    """Read project totals from the estimator spreadsheet without openpyxl."""
    if not xlsx_path.is_file():
        return {}
    with zipfile.ZipFile(xlsx_path) as archive:
        names = archive.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            xml = archive.read("xl/sharedStrings.xml").decode("utf-8")
            for si in re.findall(r"<si>(.*?)</si>", xml, re.S):
                shared.append("".join(re.findall(r"<t[^>]*>([^<]*)</t>", si)))
        sheet = archive.read("xl/worksheets/sheet1.xml").decode("utf-8")

    rows: dict[int, dict[str, str]] = {}
    for ref, attrs, body in re.findall(r'<c r="([A-Z]+\d+)"([^>]*?)(?:/>|>(.*?)</c>)', sheet, re.S):
        value_match = re.search(r"<v>([^<]*)</v>", body or "")
        if not value_match:
            continue
        value = value_match.group(1)
        if 't="s"' in attrs:
            value = shared[int(value)]
        column = re.match(r"[A-Z]+", ref).group(0)
        row = int(ref[len(column):])
        rows.setdefault(row, {})[column] = value.strip()

    header = rows.get(1, {})
    totals: dict[str, list[dict]] = {}
    for row_number in sorted(rows):
        if row_number == 1:
            continue
        row = rows[row_number]
        project = row.get("A")
        if not project:
            continue
        record = {"spreadsheet_row": row_number}
        for column, key in (("B", "total_carpet_lm"), ("C", "hardflooring")):
            raw = row.get(column)
            try:
                record[key] = float(raw) if raw not in (None, "") else None
            except ValueError:
                record[key] = raw
        record["columns"] = {column: header.get(column, column) for column in ("A", "B", "C")}
        totals.setdefault(project.upper(), []).append(record)
    return totals


def _ocr_page(image: Image.Image, pdf_bytes: bytes | None, page_index: int, focus: bool) -> list[dict]:
    from app import collect_page_text  # heavy import, only when OCR is needed
    from ocr_room_labels import extract_room_text

    if focus:
        return collect_page_text(image, pdf_bytes, page_index)
    return extract_room_text(image)


def _cached_text_items(
    project_dir: Path, page_path: Path, image: Image.Image, pdf_bytes: bytes | None,
    page_index: int, focus: bool, refresh: bool,
) -> tuple[list[dict], bool]:
    cache_path = project_dir / "ocr_cache" / f"{page_path.stem}.json"
    if cache_path.is_file() and not refresh:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("version") == OCR_CACHE_VERSION and cached.get("focus") == focus:
            return cached["items"], True
    items = _ocr_page(image, pdf_bytes, page_index, focus)
    cache_path.parent.mkdir(exist_ok=True)
    cache_path.write_text(json.dumps({
        "version": OCR_CACHE_VERSION,
        "focus": focus,
        "image_size": list(image.size),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "items": items,
    }), encoding="utf-8")
    return items, False


def _token(item: dict) -> dict:
    points = item.get("bbox") or []
    try:
        xs = [float(p[0]) for p in points]
        ys = [float(p[1]) for p in points]
        box = [round(min(xs), 1), round(min(ys), 1), round(max(xs), 1), round(max(ys), 1)]
    except (TypeError, ValueError, IndexError):
        box = None
    confidence = item.get("confidence")
    return {
        "text": item.get("text", ""),
        "bbox": box,
        "confidence": round(float(confidence), 4) if isinstance(confidence, (int, float)) else None,
        "rotation": item.get("ocr_rotation", 0),
        "source": item.get("source", "ocr"),
    }


def build(args: argparse.Namespace) -> dict:
    dataset_root = Path(args.dataset_root)
    project_root = dataset_root / "projects"
    projects = sorted(path for path in project_root.iterdir() if path.is_dir())
    if args.projects:
        wanted = {name.upper() for name in args.projects}
        projects = [path for path in projects if path.name.upper() in wanted]
    totals = load_verified_totals(dataset_root / "DatasetExcelPdfLm.xlsx")

    pages_out = []
    project_out = []
    started = time.time()
    page_total = sum(len(list((p / "pages").glob("page_*.png"))) for p in projects)
    done = 0
    for project in projects:
        metadata_path = project / "metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        pdf_path = project / "original.pdf"
        pdf_bytes = pdf_path.read_bytes() if pdf_path.is_file() else None
        split = _split_for(project.name, args.val_percent)
        project_rooms = []
        page_paths = sorted((project / "pages").glob("page_*.png"))
        for page_path in page_paths:
            page_index = int(page_path.stem.split("_")[-1]) - 1
            with Image.open(page_path) as raw:
                image = raw.convert("RGB")
            try:
                items, from_cache = _cached_text_items(
                    project, page_path, image, pdf_bytes, page_index,
                    focus=not args.no_focus, refresh=args.refresh_ocr,
                )
            except Exception as error:  # keep going; record the failure
                print(f"  ! OCR failed for {project.name}/{page_path.name}: {error}", flush=True)
                items, from_cache = [], False
            rooms = extract_room_dimensions(items, image.size, image=image)
            for room in rooms:
                room["label_source"] = "auto_ocr"
                room["verified"] = False
            project_rooms.extend(rooms)
            rotation = next(
                (it.get("selected_page_rotation") for it in items if it.get("selected_page_rotation") is not None),
                0,
            )
            pages_out.append({
                "id": f"{project.name}/{page_path.stem}",
                "project_id": project.name,
                "page_number": page_index + 1,
                "split": split,
                "image": page_path.relative_to(Path.cwd()).as_posix() if page_path.is_relative_to(Path.cwd()) else str(page_path),
                "image_width": image.width,
                "image_height": image.height,
                "source_pdf": metadata.get("source_pdf"),
                "render_dpi": (metadata.get("pages") or {}).get("render_dpi"),
                "text_rotation": rotation,
                "summary": summarise_rooms(rooms),
                "rooms": rooms,
                "ocr_tokens": [_token(item) for item in items] if not args.no_tokens else None,
            })
            done += 1
            summary = summarise_rooms(rooms)
            elapsed = time.time() - started
            print(
                f"[{done}/{page_total}] {project.name}/{page_path.stem}: "
                f"rooms={summary['room_count']} sized={summary['sized_room_count']} "
                f"review={summary['review_count']} {'(cached)' if from_cache else ''} "
                f"elapsed={elapsed/60:.1f}min",
                flush=True,
            )
        project_out.append({
            "project_id": project.name,
            "split": split,
            "source_pdf": metadata.get("source_pdf"),
            "page_count": len(page_paths),
            "summary": summarise_rooms(project_rooms),
            "verified_totals": totals.get(project.name.upper(), []),
        })

    all_rooms = [room for page in pages_out for room in page["rooms"]]
    overall = summarise_rooms(all_rooms)
    overall.update({
        "project_count": len(project_out),
        "page_count": len(pages_out),
        "pages_with_sized_rooms": sum(1 for p in pages_out if p["summary"]["sized_room_count"]),
        "high_confidence_room_count": sum(1 for r in all_rooms if not r["needs_review"]),
        "projects_with_verified_totals": sum(1 for p in project_out if p["verified_totals"]),
        "train_pages": sum(1 for p in pages_out if p["split"] == "train"),
        "val_pages": sum(1 for p in pages_out if p["split"] == "val"),
    })
    return {
        "dataset": "room_dimensions",
        "version": DATASET_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "description": (
            "Room names and printed room sizes extracted from floor-plan pages. "
            "Coordinates are pixels in the rendered page image. Lengths are metres; "
            "length_m is always the longer side."
        ),
        "label_policy": {
            "label_source": "auto_ocr rows are machine-extracted; set verified=true after human review.",
            "needs_review": "false means high-confidence (clear name, plausible size, no OCR repair).",
            "unit_source": "printed = unit shown on plan; inferred = metres (or mm for 300-40000 integers) from magnitude.",
            "split": "project-level, deterministic (sha1 of project id).",
            "verified_totals": "project-level totals entered by estimators in DatasetExcelPdfLm.xlsx.",
        },
        "room_fields": [
            "id", "name", "name_raw", "dimension_text", "length_m", "width_m", "area_m2",
            "unit", "unit_source", "corrections", "confidence", "needs_review",
            "review_reasons", "name_bbox", "dimension_bbox", "room_bbox", "text_rotation",
            "label_source", "verified",
        ],
        "summary": overall,
        "projects": project_out,
        "pages": pages_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build a room-dimension JSON dataset.")
    parser.add_argument("--dataset-root", default="commercial_dataset")
    parser.add_argument("--output", default="commercial_dataset/room_dimension_dataset.json")
    parser.add_argument("--projects", nargs="*", help="Only these project IDs")
    parser.add_argument("--val-percent", type=int, default=20)
    parser.add_argument("--refresh-ocr", action="store_true", help="Ignore cached OCR")
    parser.add_argument("--no-focus", action="store_true",
                        help="Skip the second, drawing-focused OCR pass (about 2x faster, less accurate)")
    parser.add_argument("--no-tokens", action="store_true", help="Omit raw OCR tokens from the output")
    args = parser.parse_args()

    dataset = build(args)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(dataset["summary"], indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    sys.exit(main())
