"""Prepare original texture sheets and extract sprites by semantic ID.

Pillow is only required for this authoring tool.
"""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps


ASSETS = Path(__file__).resolve().parent.parent / "assets"
GUTTER = 8


def load_manifest():
    return json.loads((ASSETS / "sprites.json").read_text(encoding="utf-8"))


def tile_rectangle(index, columns, rows, width, height):
    column = index % columns
    row = index // columns
    return (
        column * width // columns,
        row * height // rows,
        (column + 1) * width // columns,
        (row + 1) * height // rows,
    )


def validate_cell(tile, sprite_id):
    alpha = tile.getchannel("A")
    if alpha.getextrema()[1] < 128:
        raise ValueError(f"{sprite_id}: empty or too faint")
    bounds = alpha.getbbox()
    limit = tile.width - GUTTER
    if min(bounds[:2]) < GUTTER or max(bounds[2:]) > limit:
        raise ValueError(f"{sprite_id}: missing transparent gutter")


def save_image(image, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=True)


def pack(manifest, atlas, source, input_mode):
    source_image = Image.open(source)
    if input_mode == "luminance-mask":
        mask = ImageOps.grayscale(source_image).point(
            lambda value: max(0, value - 4) * 255 // 251
        )
        source_image = Image.new("RGBA", source_image.size, (255, 255, 255, 0))
        source_image.putalpha(mask)
    elif "A" not in source_image.getbands():
        raise ValueError("A transparent source atlas needs an alpha channel")

    columns = manifest["columns"]
    rows = manifest["rows"]
    size = manifest["tileSize"]
    result = Image.new("RGBA", (columns * size, rows * size))
    content_size = size - 2 * GUTTER
    for index, name in enumerate(manifest["atlases"][atlas]["sprites"]):
        box = tile_rectangle(index, columns, rows, *source_image.size)
        frame = source_image.crop(box)
        # Trim a narrow seam from the generated input before resampling.
        frame = frame.crop((3, 3, frame.width - 3, frame.height - 3))
        maximum = frame.getchannel("A").getextrema()[1]
        if maximum < 128:
            raise ValueError(f"{atlas}.{name}: source cell is empty or too faint")
        frame = frame.resize((content_size, content_size), Image.Resampling.LANCZOS)
        left, top, _, _ = tile_rectangle(index, columns, rows, *result.size)
        result.paste(frame, (left + GUTTER, top + GUTTER))
    save_image(result, ASSETS / manifest["atlases"][atlas]["image"])


def verify(manifest):
    columns = manifest["columns"]
    rows = manifest["rows"]
    size = manifest["tileSize"]
    count = 0
    for atlas, spec in manifest["atlases"].items():
        names = spec["sprites"]
        if len(names) != columns * rows or len(set(names)) != len(names):
            raise ValueError(f"{atlas}: cells require distinct sprite names")
        with Image.open(ASSETS / spec["image"]) as image:
            if image.mode != "RGBA" or image.size != (size * columns, size * rows):
                raise ValueError(f"{atlas}: unexpected atlas dimensions or format")
            for index, name in enumerate(names):
                box = tile_rectangle(index, columns, rows, *image.size)
                validate_cell(image.crop(box), f"{atlas}.{name}")
                count += 1
    print(f"Verified {count} sprites in {len(manifest['atlases'])} atlases")


def extract(manifest, sprite_id, output):
    atlas, _, name = sprite_id.partition(".")
    spec = manifest["atlases"].get(atlas)
    if spec is None or name not in spec["sprites"]:
        raise ValueError(f"Unknown sprite ID: {sprite_id}")
    with Image.open(ASSETS / spec["image"]) as image:
        index = spec["sprites"].index(name)
        box = tile_rectangle(index, manifest["columns"], manifest["rows"], *image.size)
        save_image(image.crop(box), output)


def main():
    manifest = load_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("pack")
    prepare.add_argument("atlas", choices=manifest["atlases"])
    prepare.add_argument("source", type=Path)
    prepare.add_argument("--input-mode", choices=("rgba", "luminance-mask"), default="rgba")
    cut = commands.add_parser("extract")
    cut.add_argument("sprite_id")
    cut.add_argument("output", type=Path)
    commands.add_parser("verify")
    args = parser.parse_args()
    if args.command == "pack":
        pack(manifest, args.atlas, args.source, args.input_mode)
    elif args.command == "extract":
        extract(manifest, args.sprite_id, args.output)
    else:
        verify(manifest)


if __name__ == "__main__":
    main()
