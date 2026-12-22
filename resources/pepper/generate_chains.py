# Regenerate the JSON chains of Pepper: python generate_chains.py, from this directory
from ikpy.chain import Chain
from ikpy.urdf.utils import get_urdf_tree

# Generate the pdf
dot, urdf_tree = get_urdf_tree("./pepper.urdf", out_image_path="./pepper", root_element="base_link")

for side, letter in (("left", "L"), ("right", "R")):
    Chain.from_urdf_file(
        "./pepper.urdf",
        base="base_link",
        tip=f"{letter}Hand",
        tip_offset=[0, 0, 0],
        # The hand is held at the lower bound of its opening (0.02, 0.98)
        active_joints_mask=2 * [0] + 4 * [True] + [0, 0.02, 0],
        name=f"pepper_{side}_arm").to_json_file(force=True)

Chain.from_urdf_file(
    "./pepper.urdf",
    base="base_link",
    tip="CameraTop_optical_frame_fixedjoint",
    tip_offset=[0, 0, 0],
    active_joints_mask=[0, 0, True, True, 0, 0, 0],
    name="pepper_head").to_json_file(force=True)

Chain.from_urdf_file(
    "./pepper.urdf",
    base="base_link",
    tip="base_footprint_joint",
    tip_offset=[0, 0, 0],
    active_joints_mask=[0, 0, True, True, True, 0, 0],
    name="pepper_legs").to_json_file(force=True)
