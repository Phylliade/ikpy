# Regenerate the JSON chains of Robotis OP3: python generate_chains.py, from this directory
from ikpy.chain import Chain

for side, tip_offset in (("l", [0, 0.10, 0]), ("r", [0, -0.10, 0])):
    Chain.from_urdf_file(
        "robotis_op3.urdf",
        base="body_link",
        tip=f"{side}_el",
        tip_offset=tip_offset,
        active_joints_mask=[0] + 3 * [True] + [0],
        name=f"robotis_op3_{'left' if side == 'l' else 'right'}_arm").to_json_file(force=True)

for side in ("l", "r"):
    Chain.from_urdf_file(
        "robotis_op3.urdf",
        base="body_link",
        tip=f"{side}_ank_roll",
        tip_offset=[0, 0, 0],
        active_joints_mask=[0] + 6 * [True] + [0],
        name=f"robotis_op3_{'left' if side == 'l' else 'right'}_leg").to_json_file(force=True)
