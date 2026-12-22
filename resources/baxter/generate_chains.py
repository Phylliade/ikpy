# Regenerate the JSON chains of Baxter: python generate_chains.py, from this directory
from ikpy.chain import Chain
from ikpy.urdf.utils import get_urdf_tree

# Generate the pdf
dot, urdf_tree = get_urdf_tree("./baxter.urdf", out_image_path="./baxter", root_element="base")

for side in ("left", "right"):
    Chain.from_urdf_file(
        "./baxter.urdf",
        base="base",
        tip=f"{side}_endpoint",
        tip_offset=[0, 0.18, 0],
        active_joints_mask=3 * [0] + 7 * [True] + 4 * [0],
        name=f"baxter_{side}_arm").to_json_file(force=True)

Chain.from_urdf_file(
    "./baxter.urdf",
    base="base",
    tip="display_joint",
    tip_offset=[0, 0.18, 0],
    active_joints_mask=[0, 0, True, 0, 0, 0],
    name="baxter_head").to_json_file(force=True)

Chain.from_urdf_file(
    "./baxter.urdf",
    base="base",
    tip="pedestal_fixed",
    tip_offset=[0, 0.18, 0],
    # Only fixed joints: the default mask holds them all, the chain serves to draw the pedestal
    name="baxter_pedestal").to_json_file(force=True)
