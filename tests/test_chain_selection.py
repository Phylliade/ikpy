"""Selecting a chain with base and tip, in the three formats, and the base_elements of the JSON files v1"""
import json
import shutil
import warnings

import numpy as np
import pytest

# ikpy imports
from ikpy import chain, selection
from ikpy.bvh import BVH
from ikpy.mjcf import MJCF
from ikpy.urdf import URDF

BAXTER = "../resources/baxter/baxter.urdf"
POPPY_TORSO = "../resources/poppy_torso/poppy_torso.URDF"
ERGO = "../resources/poppy_ergo.URDF"
PRISMATIC = "../resources/prismatic/prismatic_robot.URDF"
UR5E = "../resources/mjcf/ur5e_simplified.xml"
SIMPLE_BVH = "../resources/bvh/simple_skeleton.bvh"

BAXTER_LEFT_ARM_ELEMENTS = ["base", "torso_t0", "torso", "left_torso_arm_mount", "left_arm_mount", "left_s0", "left_upper_shoulder", "left_s1", "left_lower_shoulder", "left_e0", "left_upper_elbow", "left_e1", "left_lower_elbow", "left_w0", "left_upper_forearm", "left_w1", "left_lower_forearm", "left_w2", "left_wrist", "left_hand", "left_hand", "left_gripper_base", "left_gripper_base", "left_endpoint", "left_gripper"]


def names(my_chain):
    return [link.name for link in my_chain.joints]


def write_v1_json(tmp_path, urdf_file, elements, last_link_vector="", name="v1_chain"):
    """Write a chain file in the format v1, next to a copy of its URDF"""
    shutil.copy(urdf_file, tmp_path / "robot.urdf")
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps({"elements": elements, "urdf_file": "robot.urdf", "active_links_mask": None, "last_link_vector": last_link_vector, "name": name, "version": "v1"}))
    return str(path)


# Tree helpers

def test_path_between_and_leaves():
    parent_of = {"b": "a", "c": "b", "d": "b", "e": "d"}
    children_of = {"a": ["b"], "b": ["c", "d"], "c": [], "d": ["e"], "e": []}
    assert selection.path_between(parent_of, "a", "e") == ["a", "b", "d", "e"]
    assert selection.path_between(parent_of, "e", "e") == ["e"]
    with pytest.raises(ValueError, match="not below"):
        selection.path_between(parent_of, "c", "e")
    assert selection.leaves_below(children_of, "a") == ["c", "e"]
    assert selection.unique_leaf(children_of, "d", "nodes") == "e"
    with pytest.raises(ValueError, match="Several nodes"):
        selection.unique_leaf(children_of, "a", "nodes")
    assert selection.unique_root(["a"], "nodes") == "a"
    with pytest.raises(ValueError, match="2 root nodes"):
        selection.unique_root(["a", "z"], "nodes")


# The arguments removed in IKPy 5.0

@pytest.mark.parametrize("argument, value", [("base_elements", ["base"]), ("last_link_vector", [0, 0, 1]), ("base_element_type", "link")])
def test_removed_selection_arguments_raise(argument, value):
    with pytest.raises(TypeError, match=argument):
        chain.Chain.from_urdf_file(POPPY_TORSO, **{argument: value})
    with pytest.raises(TypeError, match=argument):
        URDF.get_urdf_parameters(POPPY_TORSO, **{argument: value})
    if argument != "base_element_type":
        with pytest.raises(TypeError, match=argument):
            chain.Chain.from_mjcf_file(UR5E, **{argument: value})
        with pytest.raises(TypeError, match=argument):
            MJCF.get_mjcf_parameters(UR5E, **{argument: value})
        with pytest.raises(TypeError, match=argument):
            chain.Chain.from_bvh_file(SIMPLE_BVH, **{argument: value})
        with pytest.raises(TypeError, match=argument):
            BVH.get_bvh_parameters(SIMPLE_BVH, **{argument: value})
        with pytest.raises(TypeError, match=argument):
            BVH.get_bvh_motion(SIMPLE_BVH, **{argument: value})


def test_symbolic_is_deprecated():
    with pytest.warns(DeprecationWarning, match="symbolic argument is ignored since IKPy 5.0"):
        chain.Chain.from_urdf_file(ERGO, symbolic=False)
    with pytest.warns(DeprecationWarning, match="symbolic"):
        chain.Chain.from_mjcf_file(UR5E, symbolic=True)
    with pytest.warns(DeprecationWarning, match="symbolic"):
        chain.Chain.from_bvh_file(SIMPLE_BVH, tip="LeftForeArm", symbolic=False)
    # Not given: no warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        chain.Chain.from_urdf_file(ERGO)
        chain.Chain.from_mjcf_file(UR5E)
        chain.Chain.from_bvh_file(SIMPLE_BVH, tip="LeftForeArm")


# URDF

@pytest.mark.parametrize(
    "description, error",
    [
        pytest.param(
            '<link name="base"/><link name="base"/><link name="tip"/>'
            '<joint name="j" type="fixed"><parent link="base"/><child link="tip"/></joint>',
            "Duplicate link name 'base'", id="duplicate-link",
        ),
        pytest.param(
            '<link name="base"/><link name="other"/><link name="tip"/>'
            '<joint name="j" type="fixed"><parent link="base"/><child link="other"/></joint>'
            '<joint name="j" type="fixed"><parent link="base"/><child link="tip"/></joint>',
            "Duplicate joint name 'j'", id="duplicate-joint",
        ),
        pytest.param(
            '<link name="base"/><link name="other"/><link name="tip"/>'
            '<joint name="j0" type="fixed"><parent link="base"/><child link="other"/></joint>'
            '<joint name="j1" type="fixed"><parent link="base"/><child link="tip"/></joint>'
            '<joint name="j2" type="fixed"><parent link="other"/><child link="tip"/></joint>',
            "Link 'tip' has more than one parent joint", id="ambiguous-parent",
        ),
    ],
)
def test_urdf_rejects_ambiguous_tree(tmp_path, description, error):
    urdf = tmp_path / "ambiguous.urdf"
    urdf.write_text(f'<robot name="fixture">{description}</robot>')
    with pytest.raises(ValueError, match=error):
        chain.Chain.from_urdf_file(urdf, base="base", tip="tip")


def test_urdf_base_and_tip_give_the_v1_chain(tmp_path):
    new = chain.Chain.from_urdf_file(BAXTER, base="base", tip="left_gripper")
    v1 = chain.Chain.from_json_file(write_v1_json(tmp_path, BAXTER, BAXTER_LEFT_ARM_ELEMENTS))
    assert names(new) == names(v1)
    joints = np.linspace(-0.5, 0.6, len(new.joints))
    np.testing.assert_array_equal(new.forward_kinematics(joints), v1.forward_kinematics(joints))
    assert names(new)[-1] == "left_endpoint"
    assert new.base == "base" and new.tip == "left_gripper"


def test_urdf_tip_and_base_can_be_joints():
    by_link = chain.Chain.from_urdf_file(BAXTER, base="base", tip="left_gripper")
    by_joint = chain.Chain.from_urdf_file(BAXTER, base="base", tip="left_endpoint")
    assert names(by_link) == names(by_joint)
    from_joint = chain.Chain.from_urdf_file(BAXTER, base="left_s0", tip="left_gripper")
    assert names(from_joint)[1] == "left_s0"
    from_link = chain.Chain.from_urdf_file(BAXTER, base="left_upper_shoulder", tip="left_gripper")
    assert names(from_link)[1] == "left_s1"
    # A name shared by a joint and its child link means the link: both readings give the same chain
    shared = chain.Chain.from_urdf_file(BAXTER, base="base", tip="left_hand")
    assert names(shared)[-1] == "left_hand"


def test_urdf_dict_says_link_or_joint():
    # Baxter has a joint and a link both named left_hand: as a base, the two readings differ
    as_link = chain.Chain.from_urdf_file(BAXTER, base="left_hand", tip="left_gripper")
    explicit_link = chain.Chain.from_urdf_file(BAXTER, base={"name": "left_hand", "type": "link"}, tip="left_gripper")
    as_joint = chain.Chain.from_urdf_file(BAXTER, base={"name": "left_hand", "type": "joint"}, tip={"name": "left_gripper", "type": "link"})
    assert names(as_link) == names(explicit_link) == ["Base link", "left_gripper_base", "left_endpoint"]
    assert names(as_joint) == ["Base link", "left_hand", "left_gripper_base", "left_endpoint"]
    by_joint_tip = chain.Chain.from_urdf_file(BAXTER, base="base", tip={"name": "left_endpoint", "type": "joint"})
    by_link_tip = chain.Chain.from_urdf_file(BAXTER, base="base", tip={"name": "left_gripper", "type": "link"})
    assert names(by_joint_tip) == names(by_link_tip)
    with pytest.raises(ValueError, match="is not a joint of the URDF"):
        chain.Chain.from_urdf_file(BAXTER, base={"name": "left_gripper", "type": "joint"})
    with pytest.raises(ValueError, match="is not a link of the URDF"):
        chain.Chain.from_urdf_file(BAXTER, base="base", tip={"name": "left_endpoint", "type": "link"})
    with pytest.raises(ValueError, match='must be {"name": ..., "type": "link"}'):
        chain.Chain.from_urdf_file(BAXTER, base={"name": "base", "type": "body"})
    with pytest.raises(ValueError, match='must be {"name": ..., "type": "link"}'):
        chain.Chain.from_urdf_file(BAXTER, base={"link": "base"})


def test_urdf_defaults_root_and_unique_leaf():
    # poppy_ergo: one root, one leaf, nothing to say
    assert names(chain.Chain.from_urdf_file(ERGO)) == ["Base link", "m1", "m2", "m3", "m4", "m5", "m6"]
    # prismatic_robot has no link named base_link: the root is found anyway
    assert names(chain.Chain.from_urdf_file(PRISMATIC)) == ["Base link", "joint_baseLink_childA"]
    # A branching robot needs a tip
    with pytest.raises(ValueError, match="Several links end the tree below 'base'.*tip="):
        chain.Chain.from_urdf_file(POPPY_TORSO)
    with pytest.raises(ValueError, match="r_forearm"):
        chain.Chain.from_urdf_file(POPPY_TORSO, base="chest")
    # Below a branch, the leaf is unique
    arm = chain.Chain.from_urdf_file(POPPY_TORSO, base="r_shoulder_y")
    assert names(arm)[1:] == ["r_shoulder_y", "r_shoulder_x", "r_arm_z", "r_elbow_y"]


def test_urdf_bad_names_raise():
    with pytest.raises(ValueError, match="neither a link nor a joint"):
        chain.Chain.from_urdf_file(BAXTER, base="nope")
    with pytest.raises(ValueError, match="neither a link nor a joint"):
        chain.Chain.from_urdf_file(BAXTER, base="base", tip="nope")
    with pytest.raises(ValueError, match="not below"):
        chain.Chain.from_urdf_file(BAXTER, base="left_s0", tip="right_gripper")


def test_urdf_tip_offset(tmp_path):
    new = chain.Chain.from_urdf_file(POPPY_TORSO, base="base", tip="r_elbow_y", tip_offset=[0, 0.18, 0])
    assert names(new)[-1] == "last_joint"
    np.testing.assert_array_equal(new.joints[-1].origin_translation, [0, 0.18, 0])
    # The v1 elements stop at r_shoulder_y, the first child of each element leads to r_elbow_y
    v1 = chain.Chain.from_json_file(write_v1_json(tmp_path, POPPY_TORSO, ["base", "abs_z", "spine", "bust_y", "bust_motors", "bust_x", "chest", "r_shoulder_y"], [0, 0.18, 0]))
    assert names(new) == names(v1)
    np.testing.assert_array_equal(new.forward_kinematics([0, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, 0]), v1.forward_kinematics([0, 0.1, -0.2, 0.3, 0.4, -0.5, 0.6, 0.7, 0]))
    with pytest.raises(TypeError):
        chain.Chain.from_urdf_file(POPPY_TORSO, ["base"])  # the selection is keyword-only


def test_json_v1_without_elements_starts_at_base_link(tmp_path):
    v1 = chain.Chain.from_json_file(write_v1_json(tmp_path, ERGO, ""))
    assert names(v1) == ["Base link", "m1", "m2", "m3", "m4", "m5", "m6"]
    with pytest.raises(ValueError, match="empty list"):
        chain.Chain.from_json_file(write_v1_json(tmp_path, ERGO, [], name="empty"))


def test_json_round_trip_both_formats(tmp_path):
    new = chain.Chain.from_urdf_file(POPPY_TORSO, base={"name": "base", "type": "link"}, tip="r_elbow_y", tip_offset=[0, 0.18, 0], name="arm_v2")
    new._urdf_metadata["urdf_file"] = str(tmp_path / "poppy_torso.URDF")
    shutil.copy(POPPY_TORSO, tmp_path / "poppy_torso.URDF")
    path = new.to_json_file()
    saved = json.load(open(path))
    assert saved["version"] == "v2" and saved["base"] == {"name": "base", "type": "link"} and saved["tip"] == "r_elbow_y" and saved["tip_offset"] == [0, 0.18, 0]
    loaded = chain.Chain.from_json_file(path)
    assert names(loaded) == names(new)

    # The v1 resources still load, without a deprecation warning
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        baxter = chain.Chain.from_json_file("../resources/baxter/baxter_left_arm.json")
        # The former pepper_right_arm.json: its elements name links of the left arm where the right ones are
        # meant, without consequence, since only the joints count
        pepper = chain.Chain.from_json_file(write_v1_json(tmp_path, "../resources/pepper/pepper.urdf", [
            "base_link", "base_link_fixedjoint", "torso", "RShoulderPitch", "RShoulder", "RShoulderRoll", "RBicep",
            "RElbowYaw", "RElbow", "RElbowRoll", "RForeArm", "RWristYaw", "l_wrist", "RHand", "l_gripper"], [0, 0, 0], name="pepper_right_arm"))
    assert names(baxter)[-2:] == ["left_endpoint", "last_joint"]
    assert names(pepper) == ["Base link", "base_link_fixedjoint", "RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw", "RHand", "last_joint"]
    # Saved again, a v1 chain is in the format v2
    baxter._urdf_metadata["urdf_file"] = str(tmp_path / "poppy_torso.URDF")
    saved = json.load(open(baxter.to_json_file()))
    assert saved["version"] == "v2" and saved["base"] == {"name": "base", "type": "link"} and saved["tip"] == {"name": "left_endpoint", "type": "joint"}


# MJCF

def test_mjcf_base_and_tip():
    new = chain.Chain.from_mjcf_file(UR5E, base="base", tip="wrist_3_link")
    assert names(new)[-1] == "wrist_3_joint"
    assert names(chain.Chain.from_mjcf_file(UR5E)) == names(new)
    with pytest.raises(ValueError, match="Body 'nope' not found"):
        chain.Chain.from_mjcf_file(UR5E, base="nope")


def test_mjcf_branching_needs_a_tip(tmp_path):
    mjcf_file = tmp_path / "branched_arm.xml"
    mjcf_file.write_text("""
<mujoco model="branched_arm">
  <worldbody>
    <body name="base" pos="1 0 0">
      <body name="left_arm" pos="0 -2 0"/>
      <body name="right_arm" pos="0 2 0">
        <joint name="right_shoulder" type="hinge" axis="0 0 1"/>
        <body name="tool" pos="1 0 0"/>
      </body>
    </body>
  </worldbody>
</mujoco>
""")
    with pytest.raises(ValueError, match="Several bodies.*left_arm.*tool"):
        chain.Chain.from_mjcf_file(str(mjcf_file))
    right = chain.Chain.from_mjcf_file(str(mjcf_file), tip="tool")
    assert names(right) == ["Base link", "base", "right_shoulder", "tool"]
    # The chain stops at the tip
    short = chain.Chain.from_mjcf_file(str(mjcf_file), base="base", tip="right_arm")
    assert names(short) == ["Base link", "base", "right_shoulder"]
    with pytest.raises(ValueError, match="not below"):
        chain.Chain.from_mjcf_file(str(mjcf_file), base="left_arm", tip="tool")


# BVH

def test_bvh_base_and_tip():
    arm = chain.Chain.from_bvh_file(SIMPLE_BVH, base="Hips", tip="LeftForeArm")
    assert names(arm)[-1] == "LeftForeArm_end_site"
    # A branching skeleton needs a tip, a branch with one leaf does not
    with pytest.raises(ValueError, match="Several joints.*LeftForeArm.*Head.*LeftLeg"):
        chain.Chain.from_bvh_file(SIMPLE_BVH)
    assert names(chain.Chain.from_bvh_file(SIMPLE_BVH, base="LeftArm"))[-1] == "LeftForeArm_end_site"
    # The motion follows the same selection
    trajectory, _ = BVH.get_bvh_motion(SIMPLE_BVH, base="Hips", tip="LeftForeArm")
    assert trajectory.shape[1] == len(arm.joints)
    with pytest.raises(ValueError, match="not a descendant"):
        chain.Chain.from_bvh_file(SIMPLE_BVH, base="Spine", tip="LeftLeg")


def test_json_file_in_the_current_directory(monkeypatch):
    """A JSON file given by its bare name, in the current directory, finds its URDF next to it"""
    import os

    from ikpy.chain import Chain
    monkeypatch.chdir(os.path.join(os.path.dirname(__file__), "..", "resources", "poppy_torso"))
    chain = Chain.from_json_file("poppy_torso_right_arm.json")
    assert chain.joints[-1].name == "last_joint"
