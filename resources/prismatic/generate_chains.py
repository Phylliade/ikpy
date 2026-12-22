# Regenerate the JSON chains of the prismatic robots: python generate_chains.py, from this directory
from ikpy.chain import Chain

prismatic_robot_chain = Chain.from_urdf_file(
    "./prismatic_robot.URDF",
    base="baseLink",
    tip="joint_baseLink_childA",
    tip_offset=[0, 1, 0],
    active_joints_mask=[0, True, 0],
    name="prismatic_robot")
prismatic_robot_chain.to_json_file(force=True)
print("Saved chain: ", prismatic_robot_chain)

prismatic_mixed_robot_chain = Chain.from_urdf_file(
    "./prismatic_mixed_robot.URDF",
    base="base_link",
    tip="arm5",
    tip_offset=[0, 0.18, 0],
    active_joints_mask=2 * [0] + [True] * 5 + [0],
    name="prismatic_mixed_robot")
prismatic_mixed_robot_chain.to_json_file(force=True)
print("Saved chain: ", prismatic_mixed_robot_chain)
