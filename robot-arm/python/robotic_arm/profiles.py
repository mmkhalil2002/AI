"""Validate declarative robot geometry and derive the virtual workspace."""
import hashlib
import json
import math
import re
from pathlib import Path
from xml.etree import ElementTree as XML


REQUIRED = ("base_width", "base_depth", "shoulder_height", "upper_arm_length",
            "forearm_length", "wrist_to_grip")


def positive(value, label, *, zero=False):
    """Validate a finite positive number, optionally allowing zero, and return it unchanged."""
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (not zero and value == 0)):
        raise ValueError(f"Invalid {label}")
    return value


def load_profile(directory, model_id):
    """Read and validate a model by ID from its configured JSON directory.

    Validate required millimeter dimensions and jaw limits. Resolve an optional thumbnail only
    inside the profile directory.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", model_id):
        raise ValueError("Invalid robot model ID")
    path = (directory / f"{model_id}.json").resolve()
    if path.parent != directory.resolve():
        raise ValueError("Robot profile leaves the profile directory")
    profile = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(profile, dict) or profile.get("schema_version") != 1
            or profile.get("model_id") != model_id
            or not isinstance(profile.get("name"), str) or not profile["name"].strip()
            or type(profile.get("revision")) is not int or profile["revision"] < 1):
        raise ValueError(f"Invalid robot profile {model_id}")
    dimensions = profile.get("dimensions_mm")
    if not isinstance(dimensions, dict):
        raise ValueError(f"Missing dimensions for {model_id}")
    for key in REQUIRED:
        positive(dimensions.get(key), key)
    positive(dimensions.get("shoulder_radial_offset", 0), "shoulder radial offset", zero=True)
    gripper = profile.get("gripper")
    if not isinstance(gripper, dict):
        raise ValueError(f"Missing gripper data for {model_id}")
    maximum = positive(gripper.get("max_gap_mm"), "maximum jaw gap")
    minimum = gripper.get("min_gap_mm")
    if minimum is not None and positive(minimum, "minimum jaw gap", zero=True) >= maximum:
        raise ValueError("Minimum jaw gap must be smaller than maximum")
    reference = profile.get("image")
    if reference is not None:
        if not isinstance(reference, str) or Path(reference).anchor:
            raise ValueError("Invalid profile image")
        image = (directory / reference).resolve()
        if not image.is_relative_to(directory.resolve()):
            raise ValueError("Profile image leaves the profile directory")
        profile["image"] = str(image) if image.is_file() else None
    return profile


def list_profiles(directory):
    """Return valid model profiles in filename order, skipping unreadable or invalid entries."""
    profiles = []
    for path in sorted(directory.glob("*.json")):
        try:
            profiles.append(load_profile(directory, path.stem))
        except (OSError, ValueError):
            continue
    return profiles


def geometry_digest(profile):
    # Include mechanical fields in the digest while excluding presentation assets.
    """Return a stable SHA-256 digest of the profile fields that define geometry and calibration."""
    fields = ("model_id", "revision", "dimensions_mm", "joints", "motor_mapping", "gripper", "meshes", "verification")
    geometry = {field: profile.get(field) for field in fields}
    data = json.dumps(geometry, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def workspace(profile, step=100, margin=50, tag_size=50, tag_margin=10, *, simulator=False):
    """Return the square tabletop side and four marker-center coordinates in millimeters.

    Use the base and nominal reach to derive the default size. Apply the profile's simulator-only
    override when requested.
    """
    dims = profile["dimensions_mm"]
    base = math.hypot(dims["base_width"], dims["base_depth"]) / 2
    reach = dims.get("shoulder_radial_offset", 0) + sum(dims[key] for key in REQUIRED[-3:])
    margin = max(margin, tag_size / 2 + tag_margin)
    side = step * math.ceil(max(2 * (max(base, reach) + margin),
                                2 * (base + tag_size + tag_margin)) / step)
    if simulator and "simulator_terrain_side_mm" in profile:
        side = positive(profile["simulator_terrain_side_mm"], "simulator terrain side")
        # Leave room for a cube placed flush in a terrain corner.
        tag_margin = max(tag_margin, 25)
        if side / 2 <= max(dims["base_width"], dims["base_depth"]) / 2 + tag_size + tag_margin:
            raise ValueError("Simulator terrain is too small for the base and calibration markers")
    # Keep each marker inside the tabletop by its half width plus the edge margin.
    edge = side / 2 - tag_size / 2 - tag_margin
    return side, ((-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge))


def build_urdf(profile, template, destination, jaw_travel, *, joint_maxima=None, joint_minima=None):
    """Write the simulator URDF for a model and return its modeled jaw travel in meters.

    Scale visual parts from the template, construct collision bodies from the geometry, and apply
    optional joint limits in degrees.
    """
    robot = XML.parse(template)
    finish = XML.Element("material", name="polished_stainless")
    XML.SubElement(finish, "color", rgba=".74 .77 .80 1")
    robot.getroot().insert(0, finish)
    dims = profile["dimensions_mm"]
    width, depth, shoulder, upper, forearm, grip = (dims[key] / 1000 for key in REQUIRED)
    turret = min(.025, shoulder / 4)
    palm = min(.012, grip / 3)
    finger = grip - palm
    radial = dims.get("shoulder_radial_offset", 0) / 1000
    gap = profile["gripper"]["max_gap_mm"] / 1000
    thickness = .006
    travel = min(jaw_travel, gap / 2)
    jaw_x = gap / 2 + thickness / 2 - travel
    geometry = {
        "base": (width, depth, turret),
        "turret": (.035, .035, shoulder - turret),
        "upper": (.026, .026, upper),
        "forearm": (.024, .024, forearm),
        "wrist": (.021, .021, palm),
        "gripper": (gap + 2 * thickness, .025, .006),
        "left_jaw": (thickness, .015, finger),
        "right_jaw": (thickness, .015, finger),
    }
    # Scale the detailed render by link length. Collision bodies use their own modeled dimensions.
    visual_scales = {
        "turret": (shoulder - turret) / .094,
        "upper": upper / .235,
        "forearm": forearm / .219,
        "wrist": palm / .075,
        "gripper": min(finger / .086, gap / .070),
        "left_jaw": finger / .086,
        "right_jaw": finger / .086,
    }
    for link in robot.findall("link"):
        name = link.attrib["name"]
        x, y, z = geometry[name]
        center = z / 2
        for child in list(link):
            if child.tag != "visual" or name == "base":
                link.remove(child)
                continue
            shape = child.find("geometry")[0]
            if name in ("left_jaw", "right_jaw") and shape.tag in ("mesh", "box"):
                link.remove(child)
                continue
            scale = visual_scales[name]
            origin = child.find("origin")
            origin.set("xyz", scale_vector(origin.get("xyz"), scale))
            if shape.tag == "mesh":
                shape.set("filename", (template.parent / shape.get("filename")).resolve().as_posix())
                shape.set("scale", scale_vector(shape.get("scale", "1 1 1"), scale))
            elif shape.tag == "box":
                shape.set("size", scale_vector(shape.get("size"), scale))
            elif shape.tag == "cylinder":
                for attribute in ("radius", "length"):
                    shape.set(attribute, str(float(shape.get(attribute)) * scale))
                if name == "turret":
                    shape.set("radius", str(min(float(shape.get("radius")), .29 * min(width, depth))))
            material = child.find("material")
            if material.get("name") in ("plate", "white", "housing", "black", "steel", "grip_pad", "gold"):
                material.set("name", "polished_stainless")
        if name == "base":
            plate = .16 * z
            for height in (plate / 2, z - plate / 2):
                add_visual(link, (0, 0, height), "polished_stainless", "box", size=(x, y, plate))
            for sx in (-1, 1):
                for sy in (-1, 1):
                    corner = (sx * .38 * x, sy * .38 * y)
                    add_visual(link, (*corner, z / 2), "polished_stainless", "cylinder",
                               radius=.08 * min(x, y), length=z - 2 * plate)
                    add_visual(link, (*corner, z), "silver", "cylinder",
                               radius=.04 * min(x, y), length=.001)
        elif name == "gripper":
            add_visual(link, (0, 0, .004), "polished_stainless", "box",
                       size=(gap + 2 * thickness, .014, .006))
        elif name in ("left_jaw", "right_jaw"):
            # The visible fingers and the contact boxes share the same dimensions and origin.
            add_visual(link, (0, 0, center), "polished_stainless", "box", size=(x, y, z))
            scale = visual_scales[name]
            center_x = -.008 if name == "left_jaw" else .008
            for tooth in range(10):
                angle = tooth * math.tau / 10
                xyz = (center_x + .012 * math.cos(angle), -.014, .015 - .012 * math.sin(angle))
                add_visual(link, (v * scale for v in xyz), "polished_stainless", "box",
                           rpy=(0, angle, 0), size=tuple(v * scale for v in (.005, .007, .004)))
        mass = .3 if name == "base" else .035
        inertial = XML.SubElement(link, "inertial")
        XML.SubElement(inertial, "origin", xyz=f"0 0 {center}")
        XML.SubElement(inertial, "mass", value=str(mass))
        XML.SubElement(inertial, "inertia", ixx=str(mass * (y*y + z*z) / 12),
                       iyy=str(mass * (x*x + z*z) / 12), izz=str(mass * (x*x + y*y) / 12),
                       ixy="0", ixz="0", iyz="0")
        collision = XML.SubElement(link, "collision")
        XML.SubElement(collision, "origin", xyz=f"0 0 {center}")
        XML.SubElement(XML.SubElement(collision, "geometry"), "box", size=f"{x} {y} {z}")
    # Construct joint origins from the model dimensions after converting millimeters to meters.
    origins = {
        "M1": (0, 0, turret), "M2": (radial, 0, shoulder - turret),
        "M3": (0, 0, upper), "M4": (0, 0, forearm), "M5": (0, 0, palm),
        "M6": (-jaw_x, 0, 0), "M6_mirror": (jaw_x, 0, 0),
    }
    for joint in robot.findall("joint"):
        name = joint.attrib["name"]
        origin = joint.find("origin")
        origin.attrib = {"xyz": " ".join(map(str, origins[name]))}
        if name == "M1":
            # With the elbow bent, zero faces +X and a half-turn faces -X.
            origin.set("rpy", f"0 0 {math.pi}")
        if joint_maxima and name in joint_maxima:
            joint.find("limit").set("upper", str(math.radians(joint_maxima[name])))
        if joint_minima and name in joint_minima:
            joint.find("limit").set("lower", str(math.radians(joint_minima[name])))
        if name.startswith("M6"):
            joint.find("limit").set("upper", str(travel))
    robot.write(destination, encoding="utf-8", xml_declaration=True)
    return travel


def scale_vector(vector, scale):
    """Scale a whitespace-separated URDF vector and return the serialized vector."""
    return " ".join(str(float(component) * scale) for component in vector.split())


def add_visual(link, position, material, shape, *, rpy=(0, 0, 0), **dimensions):
    """Append one URDF visual with the supplied origin, material and primitive attributes.

    Position and dimensions follow URDF units in meters, with roll, pitch and yaw in radians.
    """
    visual = XML.SubElement(link, "visual")
    XML.SubElement(visual, "origin", xyz=" ".join(map(str, position)), rpy=" ".join(map(str, rpy)))
    geometry = XML.SubElement(visual, "geometry")
    attributes = {name: " ".join(map(str, value)) if isinstance(value, tuple) else str(value)
                  for name, value in dimensions.items()}
    XML.SubElement(geometry, shape, **attributes)
    XML.SubElement(visual, "material", name=material)
