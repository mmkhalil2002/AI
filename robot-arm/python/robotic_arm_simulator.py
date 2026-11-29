"""PyBullet scene, camera and two-jaw grasp approximation."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import pybullet as pb

from robotic_arm import RobotArm
from robotic_arm.backends.pybullet import PyBulletBackend
from robotic_arm.protocol import ROOT, home, number

SHAPES = {
    "Cube": ((.055, .055, .055), (.04, .35, .96)),
    "Ball": ((.055, .055, .055), (1, .42, .03)),
    "Cylinder": ((.055, .055, .07), (.12, .75, .13)),
    "Block": ((.085, .044, .04), (.84, .08, .08)),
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
    def __init__(self, config, settings=None):
        from pybullet_utils.bullet_client import BulletClient
        self.pb = BulletClient(connection_mode=pb.DIRECT)
        self.config = config
        self.pb.setGravity(0, 0, -9.81)
        self.pb.setTimeStep(1/240)
        self.pb.setAdditionalSearchPath(str(ROOT / "models"))
        self.robot = self.pb.loadURDF("robotic_arm.urdf", useFixedBase=True,
                                      flags=pb.URDF_USE_SELF_COLLISION)
        self.joints = {self.pb.getJointInfo(self.robot, i)[1].decode(): i
                       for i in range(self.pb.getNumJoints(self.robot))}
        backend = PyBulletBackend(self.pb, self.robot, self.joints, config)
        self.arm = RobotArm("simulator", config, backend=backend, settings=settings)
        try:
            self.arm.start_robot()
        except Exception:
            self.pb.disconnect()
            raise
        initial = settings.initial_targets(config) if settings is not None else home(config)
        self.arm._seed(initial)
        self.last_target = None
        self.remainder = 0
        self.objects = {}
        self.next_object = 1
        self.grasp = None
        ground = [2, 2, .01]
        floor = self.pb.createCollisionShape(pb.GEOM_BOX, halfExtents=ground)
        surface = self.pb.createVisualShape(pb.GEOM_BOX, halfExtents=ground, rgbaColor=FLOOR_COLORS["Slate Blue"])
        self.floor = self.pb.createMultiBody(baseCollisionShapeIndex=floor, baseVisualShapeIndex=surface,
                                            basePosition=[0, 0, -.011])
        self.floor_textures = {}
        self.floor_checkerboard = False
        self.floor_square_size = 100
        self.pose(initial, initialize=True)

    def set_floor_color(self, name):
        self.pb.changeVisualShape(self.floor, -1, rgbaColor=FLOOR_COLORS[name])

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
        self.pb.changeVisualShape(self.floor, -1, textureUniqueId=self.floor_textures[percent])

    def pose(self, positions, initialize=False):
        self.arm.backend.write(positions, initialize=initialize)

    def measured_simulation(self):
        return self.arm.backend.measured()

    def step(self, goal, speed, dt):
        snapshot = (dict(goal), speed)
        if self.last_target != snapshot:
            self.arm._submit_wire(goal, speed)
            self.last_target = snapshot
        # The camera can take longer than one timer interval. Catch up in bounded
        # physics steps so rendering delays do not reduce the arm to a crawl.
        interval = 1/240
        self.remainder += max(0, min(dt, .5))
        steps = int(self.remainder / interval)
        self.remainder -= steps * interval
        for _ in range(steps):
            self.arm.advance(interval)
            self.pb.stepSimulation()
        self.update_grasp(goal["M6"])

    def collision_status(self):
        contacts = self.pb.getContactPoints(bodyA=self.robot)
        labels = set()
        for contact in contacts:
            other = contact[2]
            if other == self.robot:
                labels.add("self")
            elif other == self.floor and contact[3] != -1:
                labels.add("floor")
            elif other in {obj["body"] for obj in self.objects.values()}:
                labels.add("object")
        return ", ".join(sorted(labels)) or "none"

    def update_grasp(self, opening):
        if self.grasp:
            if opening >= 65:
                self.release()
            return
        if opening >= 55:
            return
        left, right = [self.joints[name] for name in ("M6", "M6_mirror")]
        for object_id, item in self.objects.items():
            body = item["body"]
            if not all(self.pb.getContactPoints(self.robot, body, linkIndexA=jaw) for jaw in (left, right)):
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
            break

    def release(self):
        if self.grasp:
            self.pb.removeConstraint(self.grasp[1])
            self.grasp = None

    def add(self, name):
        size, color = SHAPES[name]
        for slot in range(70):
            position = (-.43 + (slot % 7) * .16, -.26 - (slot // 7) * .16, size[2]/2 + .005)
            if all(math.dist(position[:2], self.pb.getBasePositionAndOrientation(o["body"])[0][:2])
                   > .065 + max(o["size"])/2 for o in self.objects.values()):
                return self.put(name, size, .065, .8, color, position, (0, 0, 0))
        raise ValueError("No free spawn slot")

    def put(self, name, size, mass, friction, color, position, rotation, object_id=None):
        size = tuple(number(x, .015, .16) for x in size)
        position = tuple(number(x, -1.9, 1.9) for x in position)
        rotation = tuple(number(x, -360, 360) for x in rotation)
        color = tuple(number(x, 0, 1) for x in color)
        mass, friction = number(mass, .005, 3), number(friction, .01, 3)
        if not all(len(values) == 3 for values in (size, position, rotation, color)):
            raise ValueError("Enter three components")
        if (name in ("Cube", "Ball") and len(set(size)) != 1
                or name == "Cylinder" and size[0] != size[1]):
            raise ValueError("Use equal cube/ball dimensions or equal cylinder width and depth")
        if name == "Ball":
            shape, props = pb.GEOM_SPHERE, {"radius": size[0]/2}
        elif name == "Cylinder":
            shape, props = pb.GEOM_CYLINDER, {"radius": size[0]/2}
        else:
            shape, props = pb.GEOM_BOX, {"halfExtents": [x/2 for x in size]}
        geometry = {"height": size[2]} if name == "Cylinder" else {}
        visual = {"length": size[2]} if name == "Cylinder" else {}
        collision = self.pb.createCollisionShape(shape, **props, **geometry)
        appearance = self.pb.createVisualShape(shape, rgbaColor=[*color, 1], **props, **visual)
        body = self.pb.createMultiBody(mass, collision, appearance, position,
                                       self.pb.getQuaternionFromEuler([math.radians(x) for x in rotation]))
        bounds = self.pb.getAABB(body)
        other_bodies = [o["body"] for key, o in self.objects.items() if key != object_id]
        if (bounds[0][2] < -.002 or any(
                all(bounds[0][i] < high[i] and bounds[1][i] > low[i] for i in range(3))
                for low, high in (self.pb.getAABB(other) for other in other_bodies))):
            self.pb.removeBody(body)
            raise ValueError("Object overlaps the floor or another object")
        self.pb.changeDynamics(body, -1, lateralFriction=friction)
        if object_id is None:
            object_id, self.next_object = self.next_object, self.next_object + 1
        else:
            self.remove(object_id)
        self.objects[object_id] = dict(name=name, size=size, mass=mass, friction=friction,
                                       color=color, body=body)
        return object_id

    def remove(self, object_id):
        if self.grasp and self.grasp[0] == object_id:
            self.release()
        self.pb.removeBody(self.objects.pop(object_id)["body"])

    def clear(self):
        for object_id in list(self.objects):
            self.remove(object_id)

    def joint_anchors(self):
        anchors = {name: self.pb.getLinkState(self.robot, index, computeForwardKinematics=True)[4]
                   for name, index in self.joints.items()}
        anchors["M6"] = tuple((a+b)/2 for a, b in zip(anchors["M6"], anchors.pop("M6_mirror")))
        return anchors

    def camera_matrices(self, width, height, target, distance, yaw, pitch):
        view = self.pb.computeViewMatrixFromYawPitchRoll(target, distance, yaw, pitch, 0, 2)
        projection = self.pb.computeProjectionMatrixFOV(44, width/height, .03, 8)
        return view, projection

    def frame(self, width, height, view, projection):
        return self.pb.getCameraImage(width, height, view, projection, shadow=0,
                                      flags=pb.ER_NO_SEGMENTATION_MASK,
                                      lightDirection=[-3, -4, 7], lightAmbientCoeff=.69,
                                      lightDiffuseCoeff=.54, renderer=pb.ER_TINY_RENDERER)
