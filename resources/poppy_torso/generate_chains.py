# Regenerate the JSON chains of Poppy Torso: python generate_chains.py, from this directory
from ikpy.chain import Chain


def get_torso_arm(side):
    return Chain.from_urdf_file(
        "./poppy_torso.URDF",
        base="base",
        tip=f"{side[0]}_elbow_y",
        tip_offset=[0, 0.18, 0],
        active_joints_mask=[0, 0, 0, 0, True, True, True, True, True],
        name=f"poppy_torso_{side}_arm")


def get_torso_right_arm():
    return get_torso_arm("right")


def get_torso_left_arm():
    return get_torso_arm("left")


if __name__ == "__main__":
    get_torso_left_arm().to_json_file(force=True)
    get_torso_right_arm().to_json_file(force=True)
