"""Shared, dimensioned catalog for the viewer and CAD worker (mm at 177.8 mm)."""

# Half widths at pelvis, abdomen and chest, then half depth.
SHAPES = {
    "Women / Hourglass": (10.5, 6, 10.5, 4),
    "Women / Pear": (11.5, 7, 9, 4),
    "Women / Apple": (9, 10.5, 10, 5),
    "Women / Rectangle": (9, 8.5, 9, 4),
    "Women / Inverted triangle": (8, 7, 12, 4),
    "Men / Lean": (8, 7, 9.5, 3.75),
    "Men / Athletic": (9, 7.5, 12.5, 4.5),
    "Men / Broad": (10.5, 10, 14, 5.25),
}

# Preserve the exact dimensions used in previously exported projects.
LEGACY = {"Standard": (9, 7, 10, 4), "Slender": (8, 6, 8, 3.5),
          "Athletic": (9, 7, 12, 4.5), "Curvy": (11, 6, 10, 4),
          "Heavy": (11, 10, 12, 5), "Armored": (12, 10, 13, 5.5)}


def dimensions(name, armored=False):
    if name in LEGACY and not armored:
        return LEGACY[name]
    if name not in SHAPES or not isinstance(armored, bool):
        raise ValueError("Unknown torso profile or armor selection")
    base = SHAPES[name]
    if not armored:
        return base
    # Add material to both sides of each carrier. Keep the pin and waist datums fixed.
    return tuple(v + extra for v, extra in zip(base, (1, 1, 1, .8)))


def catalog():
    return {name: {"standard": dimensions(name), "armored": dimensions(name, True)}
            for name in SHAPES}
