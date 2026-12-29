"""Play a round for every photo in a folder, on one machine, and count the arguments.

    docker run --rm -v ./tools:/app/tools:ro -v ./photos:/photos:ro pi-bake:dev \\
        python -m tools.photo_table /photos

Expected layout: photos/<prop>/<anything>.jpg. A prop counts as "argued over" when the
first answers differ on at least one of its photos.
"""
import sys
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from family import models
from family.debate import DEFAULT_YIELD, SPEAKING_ORDER, decide, run_round
from family.labels import Labels


PHOTO = (".jpg", ".jpeg", ".png")


def main(folder):
    labels = Labels()
    nets = {role: models.load(models.DEFAULT_MODEL[role]) for role in SPEAKING_ORDER}
    props = defaultdict(list)
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    for path in [p for p in files if p.suffix.lower() not in PHOTO]:
        print(f"skipped, not a JPEG or PNG: {path.relative_to(folder)}")
    for path in [p for p in files if p.suffix.lower() in PHOTO]:
        with Image.open(path) as file:
            image = ImageOps.exif_transpose(file)
            opinions = {role: labels.top5(net(image)) for role, net in nets.items()}
        _, decisions, result = run_round(
            opinions, lambda role, mine, others: decide(role, mine, others, DEFAULT_YIELD[role]))
        first = [opinions[r][0] for r in SPEAKING_ORDER]
        split = len({g.label for g in first}) > 1
        prop = path.parent.name if path.parent != folder else path.stem
        props[prop].append((split, result))
        moves = ",".join(d.role for d in decisions if d.action == "concede") or "-"
        print(" | ".join([f"{prop[:14]:14} {path.name[:16]:16}"] + [f"{g.label[:18]:18} {g.prob:4.0%}" for g in first]
                         + [f"gave up: {moves:14}", f"verdict: {result}"]))
    rows = [row for prop in props.values() for row in prop]
    if not rows:
        sys.exit(f"no photos in {folder}")
    print(f"\n{len(props)} props, {len(rows)} photos")
    print(f"argued over: {sum(any(s for s, _ in p) for p in props.values())} props, {sum(s for s, _ in rows)} photos")
    print(f"no verdict: {sum(v is None for _, v in rows)} photos")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
