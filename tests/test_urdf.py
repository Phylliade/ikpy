import os

import matplotlib.pyplot as plt
import numpy as np

# ikpy imports
from ikpy import chain
from ikpy.urdf import URDF
from ikpy.urdf.utils import get_urdf_tree
from ikpy.utils import plot


def test_urdf_chain(resources_path, interactive):
    """Test that we can open chain from a URDF file"""
    chain1 = chain.Chain.from_urdf_file(
        os.path.join(resources_path, "poppy_torso/poppy_torso.URDF"),
        base="base",
        tip="r_elbow_y",
        tip_offset=[0, 0.18, 0],
        active_joints_mask=[
            False, False, False, False, True, True, True, True, True
        ])

    joints = [0] * len(chain1.joints)
    joints[-4] = 0
    fig, ax = plot.init_3d_figure()
    chain1.plot(joints, ax)
    plt.savefig("out/chain1.png")
    if interactive:
        plt.show()


def test_urdf_parser(poppy_torso_urdf):
    """Test the correctness of a URDF parser"""
    links = URDF.get_urdf_parameters(poppy_torso_urdf, base="base", tip="r_elbow_y", tip_offset=[0, 0.18, 0])

    # The 7 joints from base to r_elbow_y, and the tip offset
    assert [link.name for link in links] == ["abs_z", "bust_y", "bust_x", "r_shoulder_y", "r_shoulder_x", "r_arm_z", "r_elbow_y", "last_joint"]


def test_plot_urdf_tree(baxter_urdf):
    _ = get_urdf_tree(baxter_urdf, root_element="base", out_image_path="./out/baxter")


def test_urdf_tree_children():
    urdf_file = "out/urdf_tree_children.urdf"
    with open(urdf_file, "w") as file:
        file.write(
            """<?xml version="1.0"?>
<robot name="test">
  <link name="base"/>
  <link name="left"/>
  <link name="right"/>
  <link name="right_tip"/>
  <joint name="j_left" type="fixed"><parent link="base"/><child link="left"/></joint>
  <joint name="j_right" type="fixed"><parent link="base"/><child link="right"/></joint>
  <joint name="j_tip" type="fixed"><parent link="right"/><child link="right_tip"/></joint>
</robot>
"""
        )

    try:
        dot, tree = get_urdf_tree(urdf_file, root_element="base")
    finally:
        os.remove(urdf_file)

    assert list(tree.children_links) == ["left", "right"]
    assert list(tree.children_links["right"].children_links) == ["right_tip"]
    assert any("link_base -> joint_j_left" in line for line in dot.body)
    assert any("link_right -> joint_j_tip" in line for line in dot.body)


def test_chain_from_joints(poppy_ergo_urdf):
    joint_list = ["m1", "m2", "m3", "m4", "m5", "m6"]
    elements_list = URDF.get_chain_from_joints(poppy_ergo_urdf, joints=joint_list)
    assert len(elements_list) == 2 * len(joint_list)
    assert elements_list[1::2] == joint_list

    # And also a manual test in the end, can be removed in the future
    # Note: The last link is not included here, by design
    assert elements_list == [
        "base_link",
        "m1",
        "U_shape",
        "m2",
        "module_1",
        "m3",
        "base_module_2",
        "m4",
        "tip_module_1",
        "m5",
        "tip_middle",
        "m6",
        "tip"
    ][:-1]


def test_prismatic_joints(prismatic_robot_urdf):
    """Test prismatic joints"""
    chain1 = chain.Chain.from_urdf_file(
        prismatic_robot_urdf,
        base="baseLink",
        tip="childA",
        tip_offset=[0, 1, 0])

    initial_kinematics = [0.15] * len(chain1)
    fk = chain1.forward_kinematics(initial_kinematics)
    ik = chain1.inverse_kinematics_frame(fk)

    np.testing.assert_almost_equal(fk, chain1.forward_kinematics(ik))


def test_urdf_tree_of_a_long_chain(tmp_path):
    """The tree is walked without recursion: a chain longer than the recursion limit of Python is fine"""
    import sys
    n = sys.getrecursionlimit() + 1000
    path = tmp_path / "long.urdf"
    path.write_text('<robot name="r">' + "".join(f'<link name="l{i}"/>' for i in range(n + 1))
                    + "".join(f'<joint name="j{i}" type="fixed"><parent link="l{i}"/><child link="l{i + 1}"/></joint>' for i in range(n)) + "</robot>")
    _, tree = get_urdf_tree(str(path), root_element="l0")
    depth = 0
    while tree.children_links:
        (tree,) = tree.children_links.values()
        depth += 1
    assert depth == n


def test_chain_from_joints_unknown_joint(poppy_ergo_urdf):
    import pytest
    with pytest.raises(ValueError, match="nope"):
        URDF.get_chain_from_joints(poppy_ergo_urdf, joints=["m1", "nope"])
