"""PyBullet scene, camera and two-jaw grasp approximation."""
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pybullet as pb

from robotic_arm import MotionError, RobotArm
from robotic_arm.backends.pybullet import PyBulletBackend
from robotic_arm.object_profiles import SHAPES as PROFILE_SHAPES
from robotic_arm.protocol import ROOT, number
from robotic_arm.profiles import WRIST_ROLL_ZERO_DEGREES, build_urdf, load_profile, workspace
from robotic_arm.settings import load_settings

SHAPES = {
    "Cube": ((.030, .030, .030), (.04, .35, .96)),
    "Ball": ((.030, .030, .030), (1, .42, .03)),
    "Cylinder": ((.025, .025, .040), (.12, .75, .13)),
    "Block": ((.040, .020, .025), (.84, .08, .08)),
}

FLOOR_COLORS = {
    "Slate Blue": (.23, .32, .47, 1),
    "Light Gray": (.64, .66, .69, 1),
    "Charcoal": (.20, .21, .23, 1),
    "Sand": (.66, .53, .36, 1),
    "Forest Green": (.22, .41, .30, 1),
    "Terracotta": (.59, .31, .25, 1),
    "Yellow": (.90, .74, .12, 1),
}


class Simulator:
    terrain_top = 0
    terrain_thickness = .030

    def __init__(self, config, settings=None):
        from pybullet_utils.bullet_client import BulletClient
        settings = settings or replace(load_settings(), model_id="assembly_demo", tracking_enabled=False)
        profile = load_profile(settings.models_dir, settings.model_id)
        self.side_mm, self.tags_mm = workspace(profile, settings.terrain_step, settings.terrain_margin,
                                               settings.tag_size, settings.tag_margin, simulator=True)
        self.tag_size_mm = settings.tag_size
        self.legacy = settings.model_id == "assembly_demo"
        self.pb = BulletClient(connection_mode=pb.DIRECT)
        self.config = config
        simulation_config = config
        if not self.legacy:
            motors = dict(config["motors"])
            for name, travel in (("M2", 90), ("M3", 120)):
                motor = motors[name]
                motors[name] = {**motor, "min": min(-travel, motor["min"]), "max": max(travel, motor["max"])}
            simulation_config = {**config, "motors": motors}
        self.pb.setGravity(0, 0, -9.81)
        self.pb.setTimeStep(1/240)
        self.pb.setAdditionalSearchPath(str(ROOT / "models"))
        template = ROOT / "models" / "robotic_arm.urdf"
        try:
            if self.legacy:
                self.robot = self.pb.loadURDF(str(template), useFixedBase=True,
                                              flags=pb.URDF_USE_SELF_COLLISION)
            else:
                with TemporaryDirectory() as directory:
                    urdf = Path(directory) / "arm.urdf"
                    travel = build_urdf(profile, template, urdf, config["jaw_travel_m"],
                                        joint_maxima={name: motors[name]["max"] for name in ("M2", "M3")},
                                        joint_minima={name: motors[name]["min"] for name in ("M2", "M3")})
                    self.robot = self.pb.loadURDF(str(urdf), useFixedBase=True,
                                                  flags=pb.URDF_USE_SELF_COLLISION)
        except Exception:
            self.pb.disconnect()
            raise
        self.joints = {self.pb.getJointInfo(self.robot, i)[1].decode(): i
                       for i in range(self.pb.getNumJoints(self.robot))}
        backend_config = config if self.legacy else {**simulation_config, "jaw_travel_m": travel}
        backend = PyBulletBackend(self.pb, self.robot, self.joints, backend_config)
        self.arm = RobotArm("simulator", simulation_config, backend=backend, settings=settings,
                            tracking_factory=self.create_tracker)
        self.arm.select_scene_model = self.select_model
        self.last_target = None
        self.remainder = 0
        self.objects = {}
        self.object_shapes = {}
        self.selected_object = None
        self.dragged_object = None
        self.observation_bodies = {}
        self.next_object = 1
        self.grasp = None
        self.grasp_opening = None
        self.grasp_request = settings.initial_targets(config)["M6"]
        self.grasp_closing = False
        self.grasp_target = None
        half = self.side_mm / 2000
        border = max(.055, self.side_mm * .00006)
        self.floor = self.create_surface(half, self.terrain_thickness, self.terrain_top)
        self.backdrop = self.create_surface(half + border, .014, self.terrain_top - self.terrain_thickness)
        self.floor_textures = {}
        self.floor_color = "Slate Blue"
        self.floor_checkerboard = False
        self.floor_square_size = 100
        self.tracking_error = ""
        self.arm.object_scene = self
        try:
            self.arm.start_robot()
            self.pose(settings.initial_targets(config), initialize=True)
        except Exception:
            self.close()
            raise

    @property
    def tracking(self):
        return self.arm.tracker

    def create_tracker(self, settings):
        try:
            from robotic_arm.tracking import VirtualTracking

            return VirtualTracking(self, settings)
        except ImportError as exc:
            self.tracking_error = str(exc)
            return None

    def close(self):
        try:
            self.arm.stop_robot()
        finally:
            self.pb.disconnect()

    def create_surface(self, half_side, thickness, top):
        extents = [half_side, half_side, thickness / 2]
        collision = self.pb.createCollisionShape(pb.GEOM_BOX, halfExtents=extents)
        visual = self.pb.createVisualShape(pb.GEOM_BOX, halfExtents=extents, rgbaColor=FLOOR_COLORS["Slate Blue"])
        return self.pb.createMultiBody(baseCollisionShapeIndex=collision, baseVisualShapeIndex=visual,
                                       basePosition=[0, 0, top - thickness / 2])

    def select_model(self, model_id):
        if self.arm.settings.model_id == model_id:
            return
        replacement = Simulator(self.config, replace(self.arm.settings, model_id=model_id))
        try:
            for object_id, item in self.objects.items():
                position, orientation = self.pb.getBasePositionAndOrientation(item["body"])
                rotation = tuple(map(math.degrees, self.pb.getEulerFromQuaternion(orientation)))
                replacement.put(item["name"], item["size"], item["mass"], item["friction"],
                                item["color"], position, rotation, object_id)
                if "profile_id" in item:
                    replacement.objects[object_id]["profile_id"] = item["profile_id"]
            replacement.next_object = self.next_object
            replacement.set_floor_color(self.floor_color)
            replacement.set_floor_square_size(self.floor_square_size)
            replacement.set_floor_checkerboard(self.floor_checkerboard)
        except Exception:
            replacement.close()
            raise
        previous_arm = self.arm
        self.close()
        self.__dict__.update(replacement.__dict__)
        previous_arm.__dict__.clear()
        previous_arm.__dict__.update(replacement.arm.__dict__)
        self.arm = previous_arm
        self.arm.object_scene = self
        self.arm.select_scene_model = self.select_model
        self.arm.tracking_factory = self.create_tracker
        if self.tracking:
            self.tracking.scene = self

    def set_floor_color(self, name):
        for body in (self.floor, self.backdrop):
            self.pb.changeVisualShape(body, -1, rgbaColor=FLOOR_COLORS[name])
        self.floor_color = name

    def terrain_sizes(self):
        dimensions = self.arm.get_robot_dimensions()
        length = sum(dimensions[name] for name in ("upper_arm_length", "forearm_length", "wrist_to_grip"))
        return tuple(100 * math.ceil(length * factor / 100) for factor in (.5, 1, 1.5, 2))

    def resize_terrain(self, side_mm):
        if side_mm == self.side_mm:
            return
        if side_mm not in self.terrain_sizes() and side_mm != 400:
            raise ValueError("Choose a terrain size based on the arm length")
        if self.dragged_object is not None or self.grasp or self.grasp_target is not None:
            raise ValueError("Finish moving or holding the object before resizing the terrain")
        settings = self.arm.settings
        dims = self.arm.get_robot_dimensions()
        half = side_mm / 2000
        base = max(dims["base_width"], dims["base_depth"]) / 2
        margin = min(max(settings.tag_margin, 25), side_mm / 8)
        tag_size = min(settings.tag_size, side_mm / 2 - base - margin - 2)
        if tag_size <= 0:
            raise ValueError("This terrain size leaves no room for the base and camera markers")
        edge = side_mm / 2 - tag_size / 2 - margin
        tags = ((-edge, -edge), (edge, -edge), (edge, edge), (-edge, edge))
        for item in self.objects.values():
            bounds = self.pb.getAABB(item["body"])
            if not self.footprint_fits(bounds, half):
                raise ValueError("Move objects inside the new terrain edges before resizing")

        floor = self.create_surface(half, self.terrain_thickness, self.terrain_top)
        border = max(.055, side_mm * .00006)
        backdrop = self.create_surface(half + border, .014, self.terrain_top - self.terrain_thickness)
        previous_layout = self.side_mm, self.tags_mm, self.tag_size_mm
        self.side_mm, self.tags_mm, self.tag_size_mm = side_mm, tags, tag_size
        previous_tracker = self.tracking
        try:
            tracker = self.create_tracker(settings) if previous_tracker else None
        except Exception:
            self.side_mm, self.tags_mm, self.tag_size_mm = previous_layout
            self.pb.removeBody(floor)
            self.pb.removeBody(backdrop)
            raise
        if previous_tracker:
            tracker.tilt_deg = previous_tracker.tilt_deg
            tracker.paused = previous_tracker.paused
            previous_tracker.close()
            self.arm.tracker = tracker
        self.pb.removeBody(self.floor)
        self.pb.removeBody(self.backdrop)
        self.floor, self.backdrop = floor, backdrop
        self.set_floor_color(self.floor_color)
        self._update_floor_texture()

    def set_floor_checkerboard(self, enabled):
        self.floor_checkerboard = enabled
        self._update_floor_texture()

    def set_floor_square_size(self, percent):
        self.floor_square_size = percent
        if self.floor_checkerboard:
            self._update_floor_texture()

    def _update_floor_texture(self):
        percent = self.floor_square_size if self.floor_checkerboard else 0
        if percent == 0 and not self.floor_textures:
            return
        if percent not in self.floor_textures:
            # Use the original texture resolution at 100%. Smaller sizes
            # use ten pixels per original square for exact 10% decrements.
            extent = 160 if 0 < percent < 100 else 16
            square = extent if percent == 0 else max(1, extent * percent // 1600)
            header = bytes((0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, extent, 0, extent, 0, 24, 0))
            pixels = bytes(176 if (row // square + column // square) % 2 else 255
                           for row in range(extent) for column in range(extent) for _ in range(3))
            with TemporaryDirectory() as directory:
                path = Path(directory) / "floor.tga"
                path.write_bytes(header + pixels)
                self.floor_textures[percent] = self.pb.loadTexture(str(path))
        for body in (self.floor, self.backdrop):
            self.pb.changeVisualShape(body, -1, textureUniqueId=self.floor_textures[percent])

    def pose(self, positions, initialize=False):
        self.arm.backend.write(positions, initialize=initialize)

    def measured_simulation(self):
        return self.arm.backend.measured()

    def step(self, goal, speed, dt):
        snapshot = (dict(goal), speed)
        if self.last_target != snapshot:
            self.arm._submit_wire(goal, speed)
            self.last_target = snapshot
        if not self.legacy and goal["M6"] != self.grasp_request:
            self.grasp_closing = goal["M6"] < self.grasp_request
            self.grasp_request = goal["M6"]
        # The camera can take longer than one timer interval. Catch up in bounded
        # physics steps so rendering delays do not reduce the arm to a crawl.
        interval = 1/240
        self.remainder += max(0, min(dt, .5))
        steps = int(self.remainder / interval)
        self.remainder -= steps * interval
        for _ in range(steps):
            self.arm.advance(interval)
            self.pb.stepSimulation()
            if not self.legacy and (self.grasp or self.grasp_closing):
                self.update_grasp(goal["M6"])
        if self.legacy:
            self.update_grasp(goal["M6"])
        if steps and self.objects:
            self.catch_fallen_objects()

    def catch_fallen_objects(self):
        backdrop_low, backdrop_high = self.pb.getAABB(self.backdrop)
        for instance, item in self.objects.items():
            if instance == self.dragged_object or (self.grasp and instance == self.grasp[0]):
                continue
            body = item["body"]
            low, high = self.pb.getAABB(body)
            if high[2] >= backdrop_low[2]:
                continue
            center, orientation = self.pb.getBasePositionAndOrientation(body)
            # Catch objects that miss the backdrop on its nearest visible edge.
            x, y = (min(max(center[i], backdrop_low[i] + center[i] - low[i]),
                        backdrop_high[i] + center[i] - high[i]) for i in range(2))
            z = backdrop_high[2] + center[2] - low[2] + .001
            self.pb.resetBasePositionAndOrientation(body, (x, y, z), orientation)
            self.pb.resetBaseVelocity(body, (0, 0, 0), (0, 0, 0))

    def collision_status(self):
        contacts = self.pb.getContactPoints(bodyA=self.robot)
        labels = set()
        for contact in contacts:
            other = contact[2]
            if other == self.robot:
                labels.add("self")
            elif other in (self.floor, self.backdrop) and contact[3] != -1:
                labels.add("floor")
            elif other in {obj["body"] for obj in self.objects.values()}:
                labels.add("object")
        return ", ".join(sorted(labels)) or "none"

    def update_grasp(self, opening):
        if self.grasp:
            if (self.legacy and opening >= 65 or not self.legacy and not self.grasp_closing
                    and opening > self.grasp_opening + 2):
                self.release()
            return
        if self.legacy and opening >= 55 or not self.legacy and not self.grasp_closing:
            return
        left, right = [self.joints[name] for name in ("M6", "M6_mirror")]
        left_contacts = {contact[2] for contact in self.pb.getContactPoints(self.robot, linkIndexA=left)}
        right_contacts = {contact[2] for contact in self.pb.getContactPoints(self.robot, linkIndexA=right)}
        between_jaws = left_contacts & right_contacts
        for object_id, item in self.objects.items():
            if object_id == self.dragged_object or self.grasp_target is not None and object_id != self.grasp_target:
                continue
            body = item["body"]
            if body not in between_jaws:
                continue
            wrist = self.joints["M5"]
            parent = self.pb.getLinkState(self.robot, wrist)[:2]
            child = self.pb.getBasePositionAndOrientation(body)
            relative = self.pb.multiplyTransforms(*self.pb.invertTransform(*parent), *child)
            constraint = self.pb.createConstraint(self.robot, wrist, body, -1, pb.JOINT_FIXED,
                                                  [0, 0, 0], relative[0], [0, 0, 0],
                                                  parentFrameOrientation=relative[1])
            self.pb.changeConstraint(constraint, maxForce=12)
            self.grasp = object_id, constraint
            if not self.legacy:
                self.grasp_opening = self.arm.backend.measured()["M6"]
            break

    def release(self):
        if self.grasp:
            self.pb.removeConstraint(self.grasp[1])
            self.grasp = None
            self.grasp_opening = None

    def grip_profile(self, profile, x_mm, y_mm):
        return self.finish_pickup(self.iter_grip_profile(profile, x_mm, y_mm))

    @staticmethod
    def finish_pickup(motion):
        try:
            while True:
                next(motion)
        except StopIteration as complete:
            return complete.value

    def iter_grip_profile(self, profile, x_mm, y_mm, *, speed_percent=100):
        if self.legacy or self.arm.fault or self.grasp or self.dragged_object is not None:
            raise MotionError("Pickup requires a ready ROT3U simulator and free gripper")
        speed = number(speed_percent, 1, 100)
        x, y = (number(value, -self.side_mm / 2, self.side_mm / 2) / 1000 for value in (x_mm, y_mm))
        matches = []
        for key, item in self.objects.items():
            if item.get("profile_id") != profile["id"]:
                continue
            position, orientation = self.pb.getBasePositionAndOrientation(item["body"])
            if math.dist((x, y), position[:2]) <= .005:
                matches.append((key, item, position, orientation))
        if len(matches) != 1:
            raise MotionError("Expected one matching object within 5 mm of the supplied location")
        key, item, position, orientation = matches[0]
        reference = self.measured_simulation()
        descent, lift, span, approach_height = self.plan_catalog_grasp(
            profile["simulation_size_mm"], position, orientation, shape=item["name"], guide=True,
            reference=reference)
        tip = self.grasp_tip_position()
        first_pose = descent[0]
        pitch_axes = ("M2", "M3", "M4")
        center_offset = math.dist(tip[:2], position[:2])
        object_top = self.pb.getAABB(item["body"])[1][2]
        # A nearby hand can move laterally at the safe approach height. Near the
        # tabletop, require tighter centering so the fingers do not sweep through
        # the object while moving toward the planned descent line.
        nearby_tolerance = max(.006, span / 2000 + self.arm.settings.open_clearance / 1000)
        vertically_safe = (tip[2] >= object_top + .002 if center_offset <= .006
                           else tip[2] >= approach_height)
        already_above = (
            reference["M6"] >= 99
            and center_offset <= nearby_tolerance
            and vertically_safe
            and abs(sum(reference[name] - first_pose[name] for name in pitch_axes)) <= 8
            and all(abs(reference[name] - first_pose[name]) <= 5 for name in ("M1", "M5"))
        )
        self.grasp_target = key
        try:
            if already_above:
                if tip[2] < approach_height:
                    height_step = (approach_height - position[2]) / (len(descent) - 1)
                    first_step = min(len(descent) - 1,
                                     math.ceil((approach_height - tip[2]) / height_step))
                    descent = descent[first_step:]
            else:
                retract = self.grasp_retraction_pose(approach_height, tip)
                if retract is not None:
                    yield from self.grasp_move(retract, item["body"], speed, retracting=True)
            for pose in descent:
                yield from self.grasp_move(dict(pose, M6=100), item["body"], speed)
            yield from self.grasp_move(dict(descent[-1], M6=0), item["body"], speed, closing=True)
            if self.grasp is None or self.grasp[0] != key:
                raise MotionError("Both jaws did not contact the target")
            for pose in lift:
                yield from self.grasp_move(dict(pose, M6=self.grasp_opening), item["body"], speed)
        except (MotionError, GeneratorExit):
            self.grasp_closing = False
            measured = self.measured_simulation()
            motors = self.arm.config["motors"]
            self.arm._seed({name: max(motors[name]["min"], min(motors[name]["max"], angle))
                            for name, angle in measured.items()})
            self.pose(self.arm._position)
            self.last_target = None
            raise
        finally:
            self.grasp_target = None
        lifted_position, _ = self.pb.getBasePositionAndOrientation(item["body"])
        return {"instance_id": key, "profile_id": profile["id"], "held": True,
                "grasp_width_mm": span, "lift_mm": (lifted_position[2] - position[2]) * 1000}

    def selected_object_in_grasp_range(self):
        """Report whether the selected object has a feasible grasp plan."""
        return self.object_in_grasp_range(self.selected_object)

    def object_in_grasp_range(self, instance):
        """Report whether a catalog object has a feasible grasp plan."""
        item = self.objects.get(instance)
        if self.legacy or self.arm.fault or self.grasp or not item or "profile_id" not in item:
            return False
        position, orientation = self.pb.getBasePositionAndOrientation(item["body"])
        try:
            self.plan_catalog_grasp(tuple(value * 1000 for value in item["size"]), position, orientation,
                                    shape=item["name"])
        except MotionError:
            return False
        return True

    def object_near_gripper(self, instance):
        """Report whether the gripper is horizontally and vertically close to an object."""
        item = self.objects.get(instance)
        if item is None:
            return False
        x, y, z = self.grasp_tip_position()
        low, high = self.pb.getAABB(item["body"])
        gap_x = max(low[0] - x, x - high[0], 0)
        gap_y = max(low[1] - y, y - high[1], 0)
        # Keep both the visual cue and Grab trigger for objects within 10 mm
        # horizontally and no more than 50 mm above the object's top.
        return math.hypot(gap_x, gap_y) <= .01 and low[2] <= z <= high[2] + .05

    def selected_object_near_gripper(self):
        """Report whether the selected object is close and has a feasible grasp plan."""
        return (self.object_near_gripper(self.selected_object)
                and self.selected_object_in_grasp_range())

    def plan_catalog_grasp(self, dimensions, position, orientation, *, shape=None, guide=False, reference=None):
        if shape in ("Cube", "Block"):
            rotation = self.pb.getMatrixFromQuaternion(orientation)
            vertical = max(range(3), key=lambda axis: abs(rotation[6 + axis]))
            if abs(rotation[6 + vertical]) < math.cos(math.radians(8)):
                raise MotionError("The block is tilted. Let it rest flat on the tabletop before picking it up.")
            horizontal_x, horizontal_y = (axis for axis in range(3) if axis != vertical)
            width, length, height = (dimensions[axis] for axis in (horizontal_x, horizontal_y, vertical))
            object_yaw = math.atan2(rotation[3 + horizontal_x], rotation[horizontal_x])
        else:
            roll, pitch, object_yaw = self.pb.getEulerFromQuaternion(orientation)
            if max(abs(roll), abs(pitch)) > math.radians(8):
                raise MotionError("Pickup requires the object's normal resting orientation")
            width, length, height = dimensions
        span = min(width, length)
        capacity = self.arm.get_gripper_capacity()["max_gap_mm"]
        if span + 2 * self.arm.settings.open_clearance > capacity:
            raise MotionError("Object is too wide for the modeled jaw opening and clearance")
        grasp_height = height / 2000
        if abs(position[2] - grasp_height) > .004:
            raise MotionError("Pickup requires an object resting on the tabletop")
        axis_angles = [object_yaw + offset for dimension, offset in ((width, 0), (length, math.pi / 2))
                       if dimension == span]
        clearance = self.arm.settings.approach_clearance / 1000
        approach_height = grasp_height + clearance
        # Preflight both the descent and the higher lift before issuing any motion.
        heights = [approach_height + (grasp_height - approach_height) * i / 4 for i in range(5)]
        descent_count = len(heights)
        heights.extend(approach_height + clearance * i / 4 for i in range(1, 9))
        try:
            poses = self.grasp_path(position[:2], heights, axis_angles, reference=reference)
        except MotionError as exc:
            tilted = self.angled_grasp_path(position[:2], heights, object_yaw, width, length, capacity,
                                           reference=reference)
            if tilted is None:
                radius = math.hypot(*position[:2]) * 1000
                reachable = self.grasp_radius_range_mm(heights) if guide else None
                if reachable:
                    low, high = reachable
                    raise MotionError(f"Pickup is out of reach at {radius:.0f} mm. "
                                      f"For a straight-down pickup, move it {low}–{high} mm from the base.") from exc
                raise
            poses, span = tilted
        descent = poses[:descent_count]
        lift = list(reversed(descent[:-1])) + poses[descent_count:]
        return descent, lift, span, approach_height

    def grasp_tip_position(self):
        grip = self.arm.get_robot_dimensions()["wrist_to_grip"] / 1000
        finger = grip - min(.012, grip / 3)
        _, _, _, _, wrist, rotation = self.pb.getLinkState(self.robot, self.joints["M5"],
                                                            computeForwardKinematics=True)
        tip, _ = self.pb.multiplyTransforms(wrist, rotation, (0, 0, finger), (0, 0, 0, 1))
        return tip

    def grasp_retraction_pose(self, clearance_height, tip):
        if tip[2] >= clearance_height:
            return None
        motors = self.arm.config["motors"]
        pose = {name: max(motors[name]["min"], min(motors[name]["max"], angle))
                for name, angle in self.measured_simulation().items()}
        shoulder = pose["M2"]
        pose["M2"] -= math.copysign(min(abs(shoulder), 15), shoulder)
        return pose

    def grasp_radius_range_mm(self, heights):
        dims = self.arm.get_robot_dimensions()
        reach = sum(dims[name] for name in ("upper_arm_length", "forearm_length", "wrist_to_grip"))
        reachable = []
        for radius in range(1, math.ceil(reach) + 1):
            try:
                for height in heights:
                    self.vertical_grasp_pose((-radius / 1000, 0), height, (0,))
            except MotionError:
                continue
            reachable.append(radius)
        if reachable:
            return reachable[0], reachable[-1]
        return None

    def angled_grasp_path(self, xy, heights, object_yaw, width, length, capacity, *, reference=None):
        # At a tilted wrist, keep the jaws moving horizontally across the target.
        closing_axis = math.atan2(xy[1], xy[0]) + math.pi / 2
        angle = closing_axis - object_yaw
        span = abs(width * math.cos(angle)) + abs(length * math.sin(angle))
        if span + 2 * self.arm.settings.open_clearance > capacity:
            return None
        for pitch in (175, 185, 170, 190, 165, 195, 160, 200, 155, 205, 150, 210):
            try:
                return self.grasp_path(xy, heights, (closing_axis,), tool_pitch=pitch, reference=reference), span
            except MotionError:
                continue
        return None

    def vertical_grasp_pose(self, xy, height, axes, *, tool_pitch=180):
        return self.grasp_path(xy, (height,), axes, tool_pitch=tool_pitch)[0]

    def grasp_path(self, xy, heights, axes, *, tool_pitch=180, reference=None):
        motors = self.arm.config["motors"]
        heading = math.degrees(math.atan2(-xy[1], -xy[0]))
        roll_zero = 0 if self.legacy else WRIST_ROLL_ZERO_DEGREES
        paths = []
        for direction in (1, -1):
            base_heading = heading + (180 if direction < 0 else 0)
            for base in (base_heading, base_heading + 360, base_heading - 360):
                if not motors["M1"]["min"] <= base <= motors["M1"]["max"]:
                    continue
                rolls = {(base - math.degrees(angle) - roll_zero + 90) % 180 - 90 for angle in axes}
                rolls = sorted({roll + offset for roll in rolls for offset in (0, -180, 180)
                                if motors["M5"]["min"] <= roll + offset <= motors["M5"]["max"]},
                               key=abs)
                for roll in rolls:
                    for bend in (1, -1):
                        try:
                            path = [self.grasp_waypoint(xy, z, base, roll, direction, bend, tool_pitch)
                                    for z in heights]
                        except MotionError:
                            continue
                        if reference is None:
                            return path
                        paths.append(path)
        if paths:
            # Prefer the feasible grasp path that turns the base least from its
            # current heading. This prevents an unnecessary sweep around the
            # object when the gripper is already close. Use total joint travel
            # to choose between paths with equally small base turns.
            def total_joint_travel(path):
                previous = reference
                travel = 0
                for waypoint in path:
                    travel += sum(abs(waypoint[name] - previous[name]) for name in waypoint)
                    previous = waypoint
                return travel

            return min(paths, key=lambda path: (
                abs(path[0]["M1"] - reference["M1"]),
                total_joint_travel(path),
            ))
        raise MotionError("Straight-down approach exceeds the modeled joint limits")

    def grasp_waypoint(self, xy, height, base, roll, direction, bend, tool_pitch):
        dims = self.arm.get_robot_dimensions()
        upper, fore, grip, shoulder = (dims[field] / 1000 for field in
                                       ("upper_arm_length", "forearm_length", "wrist_to_grip", "shoulder_height"))
        radial_offset = dims.get("shoulder_radial_offset", 0) / 1000
        pitch = direction * tool_pitch
        tilt = math.radians(pitch)
        radius = direction * math.hypot(*xy) - radial_offset - grip * math.sin(tilt)
        z = height - grip * math.cos(tilt) - shoulder
        cosine = (radius**2 + z**2 - upper**2 - fore**2) / (2 * upper * fore)
        if abs(cosine) > 1:
            raise MotionError("Target is outside the straight-down grasp reach")
        elbow = bend * math.acos(cosine)
        lift = math.atan2(radius, z) - math.atan2(fore * math.sin(elbow), upper + fore * math.cos(elbow))
        shoulder_deg, elbow_deg = map(math.degrees, (lift, elbow))
        pose = dict(M1=base, M2=shoulder_deg, M3=elbow_deg,
                    M4=pitch - shoulder_deg - elbow_deg, M5=roll)
        motors = self.arm.config["motors"]
        if all(motors[name]["min"] <= angle <= motors[name]["max"] for name, angle in pose.items()):
            return pose
        raise MotionError("Straight-down approach exceeds the modeled joint limits")

    def grasp_move(self, pose, target_body, speed, *, closing=False, retracting=False):
        jaws = {self.joints[name] for name in ("M6", "M6_mirror")}
        existing_contacts = {}
        if retracting:
            self.pb.performCollisionDetection()
            for contact in self.pb.getContactPoints(bodyA=self.robot):
                other, link, other_link = contact[2:5]
                if link >= 0 and other in (self.robot, self.floor, self.backdrop, target_body):
                    key = other, link, other_link
                    existing_contacts[key] = min(contact[8], existing_contacts.get(key, 0))
        for _ in range(math.ceil(600 * 100 / speed)):
            self.step(pose, speed, 1 / 60)
            touching = False
            for contact in self.pb.getContactPoints(bodyA=self.robot):
                other, link, other_link = contact[2:5]
                expected = other == target_body and link in jaws and (closing or self.grasp)
                key = other, link, other_link
                if key in existing_contacts and contact[8] >= existing_contacts[key] - .002:
                    expected = True
                    touching |= contact[8] < -.001
                if link >= 0 and contact[8] < -.001 and not expected:
                    raise MotionError("Pickup stopped because the arm contacted an obstacle")
            yield pose
            if closing and self.grasp:
                return
            measured = self.measured_simulation()
            if all(abs(measured[name] - value) < .5 for name, value in pose.items()
                   if name != "M6" or not self.grasp):
                if touching:
                    raise MotionError("The gripper could not lift clear of its starting contact")
                return
        errors = ", ".join(f"{name} {measured[name] - value:+.1f}"
                           for name, value in pose.items() if name != "M6" and abs(measured[name] - value) >= .5)
        raise MotionError(f"Pickup motion did not reach its target ({errors or 'jaw motion stalled'})")

    def add(self, name, size=None, mass=.065, color=None):
        default_size, default_color = SHAPES[name]
        size, color = size or default_size, color or default_color
        half = self.side_mm / 2000
        slots = [(x * .055, y * .055) for y in range(2, int(half / .055))
                 for x in (2, -2, 3, -3, 1, -1, 0, 4, -4)]
        if half <= .25:
            slots = [(.04, .09), (-.04, .09), (.09, .015), (-.09, .015),
                     (.04, -.09), (-.04, -.09), (.09, -.035), (-.09, -.035)]
        for x, y in slots:
            position = (x, y, size[2]/2 + .0005)
            try:
                return self.put(name, size, mass, .8, color, position, (0, 0, 0))
            except ValueError:
                continue
        raise ValueError("No free spawn slot")

    def add_profile(self, profile, pose=None):
        size = tuple(value / 1000 for value in profile["simulation_size_mm"])
        rgb = profile["rgb"].lstrip("#")
        color = tuple(int(rgb[i:i + 2], 16) / 255 for i in (0, 2, 4))
        name = PROFILE_SHAPES[profile["shape"]]
        instance = str(uuid4())
        if pose is None:
            dims = self.arm.get_robot_dimensions()
            reach = sum(dims[key] for key in ("upper_arm_length", "forearm_length", "wrist_to_grip")) / 1000
            limit = int(min(reach - max(size) / 2, self.side_mm / 2000) / .034)
            xy = ((x * .034, y * .034) for y in (*range(2, limit + 1), *range(-2, -limit - 1, -1), 0, 1, -1)
                  for x in range(-limit, limit + 1) if math.hypot(x, y) * .034 < reach - max(size) / 2)
            candidates = ((x, y, size[2] / 2 + .001) for x, y in xy)
        else:
            try:
                x, y = pose
                candidates = ((number(x, -1900, 1900) / 1000,
                               number(y, -1900, 1900) / 1000, size[2] / 2 + .001),)
            except (TypeError, ValueError) as exc:
                raise ValueError("Pose must contain X and Y in millimeters") from exc
        for position in candidates:
            try:
                self.put(name, size, profile["simulation_mass_g"] / 1000,
                         profile["simulation_friction"], color, position, (0, 0, 0), instance)
            except ValueError:
                if pose is not None:
                    raise
            else:
                self.objects[instance]["profile_id"] = profile["id"]
                return instance
        raise ValueError("No free object placement within nominal reach")

    def object_geometry(self, name, size, color):
        if name == "Ball":
            kind, common = pb.GEOM_SPHERE, {"radius": size[0] / 2}
        elif name in ("Cylinder", "Horizontal cylinder"):
            kind, common = pb.GEOM_CYLINDER, {"radius": size[0] / 2}
        elif name in ("Cone", "Triangular prism"):
            x, y, z = (value / 2 for value in size)
            if name == "Cone":
                ring = [(x * math.cos(i * math.tau / 24), y * math.sin(i * math.tau / 24), -z)
                        for i in range(24)]
                vertices = [*ring, (0, 0, z)]
                faces = [(i, (i + 1) % 24, 24) for i in range(24)]
                faces.extend((0, i + 1, i) for i in range(1, 23))
            else:
                vertices = [(a, depth, h) for depth in (-y, y) for a, h in ((-x, -z), (x, -z), (0, z))]
                faces = [(0, 1, 2), (3, 5, 4), (0, 3, 4), (0, 4, 1),
                         (1, 4, 5), (1, 5, 2), (2, 5, 3), (2, 3, 0)]
            return (self.pb.createCollisionShape(pb.GEOM_MESH, vertices=vertices),
                    self.pb.createVisualShape(pb.GEOM_MESH, vertices=vertices,
                                              indices=[i for face in faces for i in face], rgbaColor=(*color, 1)))
        else:
            kind, common = pb.GEOM_BOX, {"halfExtents": [value / 2 for value in size]}
        collision, visual = {}, {}
        if kind == pb.GEOM_CYLINDER:
            length = size[1] if name == "Horizontal cylinder" else size[2]
            collision["height"], visual["length"] = length, length
            if name == "Horizontal cylinder":
                orientation = self.pb.getQuaternionFromEuler((math.pi / 2, 0, 0))
                collision["collisionFrameOrientation"] = orientation
                visual["visualFrameOrientation"] = orientation
        return (self.pb.createCollisionShape(kind, **common, **collision),
                self.pb.createVisualShape(kind, rgbaColor=(*color, 1), **common, **visual))

    def put(self, name, size, mass, friction, color, position, rotation, object_id=None):
        minimum, maximum = (.0001, 3.8) if isinstance(object_id, str) else (.015, .16)
        size = tuple(number(x, minimum, maximum) for x in size)
        position = tuple(number(x, -1.9, 1.9) for x in position)
        rotation = tuple(number(x, -360, 360) for x in rotation)
        color = tuple(number(x, 0, 1) for x in color)
        mass, friction = number(mass, .005, 3), number(friction, .01, 3)
        if not all(len(values) == 3 for values in (size, position, rotation, color)):
            raise ValueError("Enter three components")
        if (name in ("Cube", "Ball") and len(set(size)) != 1
                or name == "Cylinder" and size[0] != size[1]):
            raise ValueError("Use equal cube/ball dimensions or equal cylinder width and depth")
        shape_key = (name, size, color)
        if not isinstance(object_id, str):
            collision, appearance = self.object_geometry(name, size, color)
        else:
            if shape_key not in self.object_shapes:
                self.object_shapes[shape_key] = self.object_geometry(name, size, color)
            collision, appearance = self.object_shapes[shape_key]
        body = self.pb.createMultiBody(mass, collision, appearance, position,
                                       self.pb.getQuaternionFromEuler([math.radians(x) for x in rotation]))
        if not self.valid_object_position(body, object_id):
            self.pb.removeBody(body)
            raise ValueError("Object is outside the tabletop or overlaps the floor, arm or another object")
        self.pb.changeDynamics(body, -1, lateralFriction=friction)
        if object_id is None:
            object_id, self.next_object = self.next_object, self.next_object + 1
        elif object_id in self.objects:
            self.remove(object_id)
        self.objects[object_id] = dict(name=name, size=size, mass=mass, friction=friction,
                                       color=color, body=body)
        return object_id

    def valid_object_position(self, body, object_id):
        bounds = self.pb.getAABB(body)
        other_bodies = [o["body"] for key, o in self.objects.items() if key != object_id]
        half = self.side_mm / 2000
        occupied = [self.pb.getAABB(self.robot, -1)]
        occupied.extend(self.pb.getAABB(other) for other in other_bodies)
        return (self.footprint_fits(bounds, half)
                and not (bounds[0][2] < -.002 or isinstance(object_id, str) and self.pb.getClosestPoints(body, self.robot, 0)
                or any(
                all(bounds[0][i] < high[i] and bounds[1][i] > low[i] for i in range(3))
                for low, high in occupied)))

    @staticmethod
    def footprint_fits(bounds, half):
        """Check only the tabletop boundary; the visual floor markers are not obstacles."""
        low, high = bounds
        return all(low[i] >= -half and high[i] <= half for i in (0, 1))

    def select_instance(self, instance):
        if instance is not None and (not isinstance(instance, (str, int)) or instance not in self.objects):
            raise ValueError("Unknown virtual object")
        self.selected_object = instance

    def is_object_held(self, instance):
        item = self.objects.get(instance)
        return bool(item and (self.grasp and self.grasp[0] == instance or all(
            self.pb.getContactPoints(self.robot, item["body"], linkIndexA=self.joints[jaw])
            for jaw in ("M6", "M6_mirror"))))

    def movable_object(self, instance):
        if not isinstance(instance, (str, int)) or instance not in self.objects:
            raise ValueError("Unknown virtual object")
        if self.dragged_object != instance and self.is_object_held(instance):
            raise ValueError("Release the grasped object first")
        return self.objects[instance]

    def object_off_terrain(self, instance):
        low, high = self.pb.getAABB(self.objects[instance]["body"])
        half = self.side_mm / 2000
        return low[2] < self.terrain_top - .002 or any(low[i] < -half or high[i] > half for i in (0, 1))

    def restore_fallen_game_object(self, instance, slots):
        item = self.movable_object(instance)
        body = item["body"]
        start, orientation = self.pb.getBasePositionAndOrientation(body)
        velocity = self.pb.getBaseVelocity(body)
        upright = (0, 0, 0, 1)
        dimensions = tuple(value * 1000 for value in item["size"])
        nearby_slots = sorted(slots, key=lambda xy: math.dist(xy, (start[0] * 1000, start[1] * 1000)))
        for x, y in nearby_slots:
            position = (x / 1000, y / 1000, item["size"][2] / 2)
            try:
                self.plan_catalog_grasp(dimensions, position, upright, shape=item["name"])
            except MotionError:
                continue
            self.pb.resetBasePositionAndOrientation(body, (position[0], position[1], position[2] + .0005), upright)
            if self.valid_object_position(body, instance):
                self.pb.resetBaseVelocity(body, (0, 0, 0), (0, 0, 0))
                if self.tracking:
                    self.tracking.invalidate()
                return
        self.pb.resetBasePositionAndOrientation(body, start, orientation)
        self.pb.resetBaseVelocity(body, *velocity)
        raise MotionError("No clear pickup position is available for the fallen object.")

    def begin_object_drag(self, instance):
        if self.dragged_object is not None:
            raise ValueError("An object is already being dragged")
        item = self.movable_object(instance)
        body = item["body"]
        self.dragged_object = instance
        self.drag_inertia = self.pb.getDynamicsInfo(body, -1)[2]
        self.pb.changeDynamics(body, -1, mass=0)

    def end_object_drag(self):
        if self.dragged_object is not None:
            item = self.objects[self.dragged_object]
            self.pb.changeDynamics(item["body"], -1, mass=item["mass"], localInertiaDiagonal=self.drag_inertia)
            self.dragged_object = None
            if self.tracking:
                self.tracking.invalidate()

    def move_instance(self, instance, x_mm, y_mm):
        body = self.movable_object(instance)["body"]
        start, orientation = self.pb.getBasePositionAndOrientation(body)
        velocity = self.pb.getBaseVelocity(body)
        x, y = (number(value, -1900, 1900) / 1000 for value in (x_mm, y_mm))
        bounds = self.pb.getAABB(body)
        low, _ = bounds
        rest_z = start[2] - low[2] + .001
        recovering = self.dragged_object == instance and (
            low[2] < -.002 or not self.footprint_fits(bounds, self.side_mm / 2000)
        )
        # Off-terrain drags enter at the first valid landing position.
        count = 1 if recovering else max(1, math.ceil(math.dist(start[:2], (x, y)) / .004))
        for step in range(1, count + 1):
            t = step / count
            self.pb.resetBasePositionAndOrientation(body, (start[0] + t * (x - start[0]),
                                                            start[1] + t * (y - start[1]), rest_z), orientation)
            if not self.valid_object_position(body, instance):
                self.pb.resetBasePositionAndOrientation(body, start, orientation)
                self.pb.resetBaseVelocity(body, *velocity)
                raise ValueError("Object path is blocked or leaves the terrain")
        self.pb.resetBaseVelocity(body, (0, 0, 0), (0, 0, 0))
        if self.tracking and self.dragged_object is None:
            self.tracking.invalidate()

    def delete_instance(self, instance):
        self.movable_object(instance)
        if self.dragged_object == instance:
            raise ValueError("Finish dragging before deleting")
        self.remove(instance)
        if self.tracking:
            self.tracking.invalidate()

    def remove(self, object_id):
        if self.dragged_object == object_id:
            self.end_object_drag()
        if self.selected_object == object_id:
            self.selected_object = None
        if self.grasp and self.grasp[0] == object_id:
            self.release()
        self.pb.removeBody(self.objects.pop(object_id)["body"])

    def clear(self):
        for object_id in list(self.objects):
            self.remove(object_id)

    def show_observations(self, observations):
        """Display authoritative measurements as visual-only bodies."""
        for key in self.observation_bodies.keys() - observations.keys():
            body, _ = self.observation_bodies.pop(key)
            self.pb.removeBody(body)
        for key, item in observations.items():
            size = tuple(item["dimensions_mm"][axis] / 1000 for axis in ("width", "length", "height"))
            position = tuple(item[axis] / 1000 for axis in ("x_mm", "y_mm", "z_mm"))
            shape_key = item["shape"], size
            body, previous_shape = self.observation_bodies.get(key, (None, None))
            if shape_key != previous_shape:
                if body is not None:
                    self.pb.removeBody(body)
                color = SHAPES[item["shape"]][1]
                shape = self.pb.createVisualShape(pb.GEOM_BOX, halfExtents=[value / 2 for value in size],
                                                  rgbaColor=[*color, .65])
                body = self.pb.createMultiBody(baseVisualShapeIndex=shape, basePosition=position)
                self.observation_bodies[key] = body, shape_key
            else:
                self.pb.resetBasePositionAndOrientation(body, position, (0, 0, 0, 1))

    def joint_anchors(self):
        anchors = {name: self.pb.getLinkState(self.robot, index, computeForwardKinematics=True)[4]
                   for name, index in self.joints.items()}
        anchors["M6"] = tuple((a+b)/2 for a, b in zip(anchors["M6"], anchors.pop("M6_mirror")))
        return anchors

    def camera_matrices(self, width, height, target, distance, yaw, pitch):
        if pitch == -90:
            angle = math.radians(yaw)
            view = self.pb.computeViewMatrix((target[0], target[1], target[2] + distance),
                                             target, (-math.sin(angle), math.cos(angle), 0))
        else:
            view = self.pb.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2)
        projection = self.pb.computeProjectionMatrixFOV(44, width/height, .03, 8)
        return view, projection

    def frame(self, width, height, view, projection, *, viewport=False, segmentation=False):
        lighting = dict(lightDirection=(-3, -4, 7), lightAmbientCoeff=.69, lightDiffuseCoeff=.54)
        if viewport:
            # An offset light follows the viewport so the visible steel stays lit while orbiting.
            key_light = tuple(back + .45 * up - .30 * right
                              for right, up, back in zip(view[:12:4], view[1:12:4], view[2:12:4]))
            lighting = dict(lightDirection=key_light, lightAmbientCoeff=.78,
                            lightDiffuseCoeff=.32, lightSpecularCoeff=.45)
        flags = (pb.ER_SEGMENTATION_MASK_OBJECT_AND_LINKINDEX if segmentation
                 else pb.ER_NO_SEGMENTATION_MASK)
        return self.pb.getCameraImage(width, height, view, projection, shadow=0,
                                      flags=flags, renderer=pb.ER_TINY_RENDERER, **lighting)
