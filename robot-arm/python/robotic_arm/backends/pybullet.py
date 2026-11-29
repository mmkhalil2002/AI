"""Control an existing PyBullet scene without owning its physics loop."""
import math

from ..protocol import MOTORS


class PyBulletBackend:
    kind = "simulator"
    online = True

    def __init__(self, client, body, joints, config):
        from pybullet import POSITION_CONTROL

        if not {*MOTORS, "M6_mirror"} <= joints.keys():
            raise ValueError("Simulator joint mapping is incomplete")
        self.client, self.body, self.joints, self.config = client, body, joints, config
        self.control_mode = POSITION_CONTROL
        self.applied = None

    def joint_targets(self, position):
        for name, index in self.joints.items():
            gripper = name in ("M6", "M6_mirror")
            motor = self.config["motors"]["M6" if gripper else name]
            if gripper:
                travel = self.config["jaw_travel_m"]
                target = position["M6"] * travel / 100
                velocity = motor["speed"] * travel / 100
            else:
                target = math.radians(position[name])
                velocity = math.radians(motor["speed"])
            yield index, target, velocity, gripper

    def write(self, position, initialize=False):
        for index, target, velocity, gripper in self.joint_targets(position):
            if initialize:
                self.client.resetJointState(self.body, index, target)
            self.client.setJointMotorControl2(self.body, index, self.control_mode, targetPosition=target,
                                             force=12 if gripper else 45, maxVelocity=velocity)
        self.applied = dict(position)

    def validate_pose(self, position):
        state = self.client.saveState()
        try:
            for index, target, _, _ in self.joint_targets(position):
                self.client.resetJointState(self.body, index, target)
            self.client.performCollisionDetection()
            if any(contact[3] >= 0 and contact[8] < -.001
                   for contact in self.client.getContactPoints(bodyA=self.body)):
                raise ValueError("The requested simulated neutral pose overlaps the arm or scene")
        finally:
            self.client.restoreState(state)
            self.client.removeState(state)
            self.client.performCollisionDetection()

    def disable(self):
        position = self.measured()
        self.write(position)
        self.applied = None

    def measured(self):
        values = {name: self.client.getJointState(self.body, self.joints[name])[0] for name in MOTORS}
        return {name: math.degrees(value) if name != "M6" else value * 100 / self.config["jaw_travel_m"]
                for name, value in values.items()}
