"""Read the ordered, immutable object kit catalog."""
import json
import math
import re
from pathlib import Path

from .profiles import positive


SHAPES = {
    "cube": "Cube", "cuboid": "Block", "cone": "Cone", "sphere": "Ball",
    "cylinder": "Cylinder", "triangular_prism": "Triangular prism",
    "parallelepiped": "Parallelepiped",
}


def catalog_file(root, relative, suffix):
    """Resolve an existing catalog asset with the required suffix inside the supplied root.

    Reject absolute paths, parent traversal and resolved paths outside the root.
    """
    if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Expected a relative catalog path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path.suffix != suffix or not path.is_file():
        raise ValueError(f"Missing or invalid catalog file: {relative}")
    return path


def load_object_profiles(directory):
    """Load and validate object profiles in the order specified by index.json.

    Keep the source geometry and add normalized simulation dimensions in millimeters, display color,
    thumbnail path and documented approximations.
    """
    profiles = {}
    index = json.loads(catalog_file(directory, "index.json", ".json").read_text(encoding="utf-8"))
    if not isinstance(index, dict) or index.get("schema_version") != 1 or not isinstance(index.get("profiles"), list):
        raise ValueError("Invalid object catalog index")
    for filename in index["profiles"]:
        try:
            profile = json.loads(catalog_file(directory, filename, ".json").read_text(encoding="utf-8"))
            key, shape = profile["id"], profile["shape"]
            if not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]*", key) or key in profiles:
                raise ValueError(f"Invalid or duplicate object ID {key!r}")
            color = profile["color"]
            if shape not in SHAPES or not isinstance(profile.get("name"), str) or not profile["name"]:
                raise ValueError("Invalid shape, name or color")
            if not isinstance(color["name"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", color["hex"]):
                raise ValueError("Expected an RGB hex color")
            # Preserve the source dimensions and derive a separate width, length and height for
            # simulation.
            dims = profile["dimensions_mm"]
            approximation = None
            if shape in ("sphere", "cone", "cylinder"):
                width = positive(dims["diameter"], "diameter")
                length = width
                height_key = {"cone": "height", "cylinder": "length"}.get(shape)
                height = positive(dims[height_key], height_key) if height_key else width
            elif shape == "triangular_prism":
                width = positive(dims["triangle_base"], "triangle base")
                length = positive(dims["depth"], "depth")
                height = dims["triangle_height"]
                if height is None:
                    side = positive(dims["indicated_side"], "triangle side")
                    # Use the altitude of the assumed isosceles triangle when the source height is
                    # missing.
                    height = math.sqrt(side**2 - (width / 2)**2)
                    approximation = f"Symmetric triangle with two {side:g} mm sides"
                height = positive(height, "triangle height")
            else:
                width, length, height = (positive(dims[axis], axis) for axis in ("width", "length", "height"))
                if shape == "cube" and len({width, length, height}) != 1:
                    raise ValueError("Cube sides must be equal")
                if shape == "parallelepiped":
                    approximation = "Right-angle box; shear not modeled"
            image = catalog_file(directory, profile["image"], ".svg")
            if not image.is_relative_to((directory / "images").resolve()):
                raise ValueError("Thumbnail must be inside objects_db/images")
            profiles[key] = {**profile, "rgb": color["hex"], "approximation": approximation,
                             "image_path": str(image), "simulation_size_mm": (width, length, height),
                             "simulation_mass_g": 10, "simulation_friction": .7}
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            raise ValueError(f"Object profile {filename}: {exc}") from exc
    return profiles
