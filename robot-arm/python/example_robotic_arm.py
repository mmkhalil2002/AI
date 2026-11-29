"""Run a mock-only example using the shared deployment defaults."""
from robotic_arm import RobotArm


def main():
    with RobotArm(mode="mock") as arm:
        arm.move_hand_left(30)
        arm.shoulder_raise(45)
        result = arm.gripper_close(50)
        print(arm.wait_for_command(result.command_id))


if __name__ == "__main__":
    main()
