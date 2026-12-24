"""Load the kart description and work out its weight and balance."""

import tomllib
from math import pi
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "windthrill.toml"


def load(path=DATA):
    with open(path, "rb") as f:
        return tomllib.load(f)


def part_mass(part, materials):
    """Total mass of a part entry, all copies included."""
    count = part.get("count", 1)
    if "mass" in part:
        return part["mass"] * count
    shape, wall = part["shape"], part["wall"]
    if shape == "tube":
        volume = pi * wall * (part["od"] - wall) * part["length"]
    elif shape == "rect":
        w, h = part["w"], part["h"]
        volume = (w * h - (w - 2 * wall) * (h - 2 * wall)) * part["length"]
    elif shape == "plate":
        volume = part["area"] * wall
    else:
        raise ValueError(f"unknown shape: {shape}")
    return volume * materials[part["material"]] * count


def weigh(kart):
    """Return (mass, sd, x, z) of the empty kart, adding part errors as independent."""
    masses = [(p, part_mass(p, kart["materials"])) for p in kart["part"]]
    total = sum(m for _, m in masses)
    sd = sum((m * p["sd"]) ** 2 for p, m in masses) ** 0.5
    x = sum(m * p["x"] for p, m in masses) / total
    z = sum(m * p["z"] for p, m in masses) / total
    return total, sd, x, z
