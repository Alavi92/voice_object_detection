"""Match short English requests to the detector's labels."""

import re

ALIASES = {
    "person": ("people", "human", "man", "woman", "men", "women", "child", "children"),
    "couch": ("sofa",),
    "cell phone": ("phone", "mobile phone", "smartphone"),
    "tv": ("television",),
    "dining table": ("table",),
    "bicycle": ("bike",),
    "motorcycle": ("motorbike",),
    "potted plant": ("plant",),
    "airplane": ("plane",),
    "sports ball": ("ball",),
    "refrigerator": ("fridge",),
}
PLURALS = {"knife": "knives", "mouse": "mice", "person": "people"}


def plural(label):
    if label in PLURALS:
        return PLURALS[label]
    if label.endswith(("ss", "ch", "sh", "x", "bus")):
        return label + "es"
    if label.endswith("s"):
        return label
    return label + "s"


def requested_labels(query, labels):
    """Prefer a full label like 'hot dog' over a shorter overlapping one."""
    words = re.findall(r"[a-z0-9]+", query.lower())
    phrases = {}
    for label in labels:
        for name in (label, *ALIASES.get(label, ())):
            for form in (name, plural(name)):
                phrases[tuple(form.split())] = label

    found = []
    longest = max(map(len, phrases), default=0)
    index = 0
    while index < len(words):
        for size in range(min(longest, len(words) - index), 0, -1):
            label = phrases.get(tuple(words[index:index + size]))
            if label:
                if label not in found:
                    found.append(label)
                index += size
                break
        else:
            index += 1
    return found
