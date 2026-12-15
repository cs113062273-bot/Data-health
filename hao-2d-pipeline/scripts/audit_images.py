"""Inventory screenshot exports without inventing CT geometry or model results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from io import BytesIO
from pathlib import Path
from zoneinfo import ZoneInfo

import pymupdf
from PIL import Image, ImageDraw, ImageFont, ImageOps


def natural_key(value):
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", str(value))]


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("output/image_audit"))
    args = parser.parse_args()
    root, out = args.input.resolve(), args.output.resolve()
    if not root.is_dir():
        parser.error("Input directory does not exist")
    if root == out or root in out.parents:
        parser.error("Keep output outside the input directory")
    paths = sorted((p for p in root.rglob("*") if p.is_file()), key=natural_key)
    out.mkdir(parents=True, exist_ok=True)
    (out / "png").mkdir(exist_ok=True)
    (out / "contact_sheets").mkdir(exist_ok=True)
    rows, frames, errors = [], [], []
    groups, hashes = defaultdict(list), defaultdict(list)
    for index, path in enumerate(paths, 1):
        relative = path.relative_to(root).as_posix()
        group = re.split(r"[-_]", path.stem)[0]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        hashes[digest].append(relative)
        row = dict(source=relative, filename_group=group, extension=path.suffix.lower(),
                   bytes=path.stat().st_size, sha256=digest, pages="", image_count=0,
                   embedded_files=0, text_characters=0, status="", error="")
        images = []
        try:
            if path.suffix.lower() == ".pdf":
                with pymupdf.open(path) as doc:
                    row["pages"] = len(doc)
                    row["embedded_files"] = doc.embfile_count()
                    for page_no, page in enumerate(doc, 1):
                        row["text_characters"] += len(page.get_text())
                        embedded = page.get_images(full=True)
                        method = "page_render_96dpi"
                        # Extract only an unadorned, full-page, unrotated image.
                        if len(embedded) == 1 and not page.rotation and not page.get_text().strip() and not page.get_drawings() and not list(page.annots() or []):
                            rects = page.get_image_rects(embedded[0][0])
                            if len(rects) == 1 and all(abs(a-b) < 0.1 for a,b in zip(rects[0], page.rect)):
                                raw = doc.extract_image(embedded[0][0])["image"]
                                with Image.open(BytesIO(raw)) as native:
                                    im = native.convert("RGB")
                                method = "embedded_image_native_pixels"
                            else:
                                pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csRGB, alpha=False)
                                im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        else:
                            pix = page.get_pixmap(dpi=96, colorspace=pymupdf.csRGB, alpha=False)
                            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
                        images.append((page_no, im, method))
            elif path.suffix.lower() in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
                with Image.open(path) as source:
                    if getattr(source, "n_frames", 1) != 1:
                        raise ValueError("Multi-frame raster requires explicit handling")
                    images.append((1, source.convert("RGB"), "decoded_raster_no_resizing"))
            else:
                row["status"] = "not_a_screenshot_export"
            for page_no, im, method in images:
                token = hashlib.sha256(relative.encode("utf-8")).hexdigest()[:10]
                target = Path("png") / f"{path.stem}_{token}_p{page_no:03d}.png"
                im.save(out / target)
                frame = dict(source=relative, page=page_no, filename_group=group,
                             png=target.as_posix(), width=im.width, height=im.height,
                             method=method, model_status="not_run_at_audit_stage",
                             lesion_detected="", liver_volume_ml="", lesion_volume_ml="")
                frames.append(frame)
                groups[group].append(frame)
                im.close()
            row["image_count"] = len(images)
            if images:
                row["status"] = "screenshot_only_not_3d_CT"
        except Exception as exc:
            row["status"], row["error"] = "error", str(exc)
            errors.append(dict(source=relative, error=str(exc)))
        rows.append(row)
        if index % 100 == 0:
            print(f"Processed {index}/{len(paths)}", flush=True)

    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default(size=20)
    small = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default(size=16)
    group_rows = []
    for group, items in sorted(groups.items(), key=lambda x: natural_key(x[0])):
        columns, cell_w, cell_h = min(3, len(items)), 480, 420
        sheet = Image.new("RGB", (columns * cell_w, 92 + math.ceil(len(items)/columns)*cell_h), "#101820")
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 12), f"Filename group {group} | {len(items)} screenshots", font=font, fill="white")
        draw.text((16, 44), "Review only | Not a 3D CT volume | Segmentation not run", font=small, fill="#efc96f")
        for i, item in enumerate(items):
            x, y = i % columns * cell_w, 92 + i // columns * cell_h
            with Image.open(out/item["png"]) as im:
                tile = ImageOps.contain(im, (cell_w-16, cell_h-50))
                sheet.paste(tile, (x+(cell_w-tile.width)//2, y+(cell_h-50-tile.height)//2))
            draw.text((x+10, y+cell_h-40), f"{Path(item['source']).name}  {item['width']}x{item['height']}", font=small, fill="white")
        sheet_name = f"group_{group}.jpg"
        sheet.save(out/"contact_sheets"/sheet_name, quality=92)
        group_rows.append(dict(filename_group=group, source_files=len({i["source"] for i in items}),
                               exported_images=len(items), contact_sheet=f"contact_sheets/{sheet_name}",
                               model_status="not_run_at_audit_stage", lesion_detected=""))

    write_csv(out/"files.csv", rows, ["source", "filename_group", "extension", "bytes", "sha256", "pages", "image_count", "embedded_files", "text_characters", "status", "error"])
    write_csv(out/"images.csv", frames, ["source", "page", "filename_group", "png", "width", "height", "method", "model_status", "lesion_detected", "liver_volume_ml", "lesion_volume_ml"])
    write_csv(out/"filename_groups.csv", group_rows, ["filename_group", "source_files", "exported_images", "contact_sheet", "model_status", "lesion_detected"])
    summary = dict(created_at=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(),
                   source_directory=str(root), source_file_count=len(paths),
                   source_bytes=sum(r["bytes"] for r in rows),
                   formats=dict(Counter(r["extension"] for r in rows)),
                   pdf_page_counts=dict(Counter(r["pages"] for r in rows if r["extension"] == ".pdf")),
                   pdf_embedded_file_count=sum(r["embedded_files"] for r in rows),
                   pdf_text_characters=sum(r["text_characters"] for r in rows),
                   filename_group_count=len(groups), exported_png_count=len(frames),
                   extraction_methods=dict(Counter(f["method"] for f in frames)),
                   duplicate_source_groups=[v for v in hashes.values() if len(v)>1],
                   errors=errors, inference_run=False, lesion_positive_count=None,
                   selected_3d_models_compatible=False,
                   note="2D screenshot exports. Audit does not run segmentation; separate automatic_2d outputs record the 2D inference results.")
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k:summary[k] for k in ["source_file_count", "formats", "pdf_page_counts", "filename_group_count", "exported_png_count", "extraction_methods", "pdf_embedded_file_count", "pdf_text_characters", "errors", "inference_run"]}, ensure_ascii=True, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
