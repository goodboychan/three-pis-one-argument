"""ImageNet label names, and household groups so that "cup" and "coffee mug" can agree."""
import json
from pathlib import Path

import numpy as np

from .debate import Guess

DATA = Path(__file__).parent / "data"


class Labels:
    def __init__(self, groups_path=DATA / "groups.json"):
        self.names = (DATA / "imagenet_labels.txt").read_text().splitlines()
        if len(self.names) != 1000:
            raise ValueError(f"expected 1000 labels, got {len(self.names)}")
        # Ungrouped classes keep their index in the key: ImageNet has two "crane"s.
        slot_names, self.slot_of = [], np.full(1000, -1)
        for group, members in json.loads(Path(groups_path).read_text()).items():
            for index, name in members.items():
                index = int(index)
                if self.names[index] != name:
                    raise ValueError(f"{group}: class {index} is {self.names[index]!r}, not {name!r}")
                if self.slot_of[index] != -1:
                    raise ValueError(f"class {index} ({name}) is in two groups")
                self.slot_of[index] = len(slot_names)
            slot_names.append(group)
        for index in np.flatnonzero(self.slot_of == -1):
            name = self.names[index].lower()
            if name in slot_names:
                name = f"{name} ({index})"
            self.slot_of[index] = len(slot_names)
            slot_names.append(name)
        self.slot_names = slot_names

    def top5(self, probs):
        """Add up the probabilities inside each group, then rank."""
        grouped = np.bincount(self.slot_of, weights=probs, minlength=len(self.slot_names))
        order = np.argsort(-grouped, kind="stable")[:5]
        return [Guess(self.slot_names[i], float(grouped[i])) for i in order]
