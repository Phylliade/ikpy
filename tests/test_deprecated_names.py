"""The names of IKPy 4 that talked about links, deprecated in IKPy 5.0 for the joint vocabulary and removed in 6.0

Each former name must keep working exactly as before, with a DeprecationWarning naming its replacement. This is
the only test file that uses them.
"""
import importlib
import json
import shutil
import warnings

import numpy as np
import pytest

import ikpy.link
from ikpy.chain import Chain
from ikpy.joint import BaseJoint, Joint

POPPY_TORSO = "../resources/poppy_torso/poppy_torso.URDF"
SIMPLE_ARM = "../resources/mjcf/simple_arm.xml"
SKELETON = "../resources/bvh/simple_skeleton.bvh"
BAXTER_LEFT_ARM = "../resources/baxter/baxter_left_arm.json"

TORSO_ARM = dict(base="base", tip="r_elbow_y", tip_offset=[0, 0.18, 0])
TORSO_MASK = [0, 0, 0, 0, True, True, True, True, 0]


def _arm_joints():
    return [Joint.origin(),
            Joint(name="shoulder", origin_translation=[0, 0, 0.1], rotation=[0, 0, 1], bounds=(-2, 2)),
            Joint(name="elbow", origin_translation=[0.3, 0, 0], origin_orientation=[0.1, 0.2, 0.3], rotation=[0, 1, 0], bounds=(-2, 2)),
            Joint(name="tip", origin_translation=[0.2, 0, 0], joint_type="fixed")]


def _same_joint(old, new):
    assert type(old) is Joint and type(new) is Joint
    assert old.name == new.name and old.joint_type == new.joint_type and tuple(old.bounds) == tuple(new.bounds)
    assert old.length == new.length and old.axis_length == new.axis_length
    np.testing.assert_array_equal(old.coefficients, new.coefficients)
    for q in (0.0, 0.7, -1.3):
        np.testing.assert_array_equal(old.get_frame_matrix(q), new.get_frame_matrix(q))


# ikpy.link


def test_importing_the_module_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        module = importlib.reload(ikpy.link)
        assert module.Joint is Joint and module.BaseJoint is BaseJoint
        from ikpy.link import BaseJoint as base_joint
        from ikpy.link import Joint as joint
        assert base_joint is BaseJoint and joint is Joint


def test_unknown_names_still_raise():
    with pytest.raises(AttributeError):
        ikpy.link.NoSuchLink  # noqa: B018
    assert {"URDFLink", "DHLink", "OriginLink", "Link"} <= set(dir(ikpy.link))


def test_urdf_link_is_a_joint():
    arguments = dict(name="elbow", origin_translation=[0.3, 0, 0.1], origin_orientation=[0.1, 0.2, 0.3], rotation=[0, 1, 0],
                     bounds=(-1, 1), mimic_joint="shoulder", mimic_multiplier=2.0, mimic_offset=0.1)
    with pytest.warns(DeprecationWarning, match=r"ikpy\.link\.URDFLink .*ikpy\.joint\.Joint instead") as record:
        from ikpy.link import URDFLink
    assert record[0].filename == __file__
    old = URDFLink(**arguments)
    _same_joint(old, Joint(**arguments))
    assert (old.mimic_joint, old.mimic_multiplier, old.mimic_offset) == ("shoulder", 2.0, 0.1)
    # Positionally too, a prismatic joint
    _same_joint(URDFLink("slide", [0, 0, 1], [0, 0, 0], None, [1, 0, 0], (0, 1), "rpy", True, "prismatic"),
                Joint("slide", [0, 0, 1], [0, 0, 0], None, [1, 0, 0], (0, 1), "rpy", True, "prismatic"))


@pytest.mark.parametrize("convention", ["classic", "modified"])
def test_dh_link_is_joint_from_dh(convention):
    with pytest.warns(DeprecationWarning, match=r"ikpy\.link\.DHLink .*ikpy\.joint\.Joint\.from_dh instead"):
        DHLink = ikpy.link.DHLink
    # The positional order of DHLink: name, d, a, alpha, theta, bounds, use_symbolic_matrix, length, convention
    old = DHLink("j", 0.1, 0.4, np.pi / 3, 0.2, (-1, 1), True, 0.4, convention)
    new = Joint.from_dh(name="j", d=0.1, a=0.4, alpha=np.pi / 3, theta=0.2, bounds=(-1, 1), length=0.4, convention=convention)
    _same_joint(old, new)
    # The positional order of Joint.from_dh is the same, so that DHLink( -> Joint.from_dh( is an exact replacement
    _same_joint(Joint.from_dh("j", 0.1, 0.4, np.pi / 3, 0.2, (-1, 1), True, 0.4, convention), new)
    assert Joint.from_dh("j", 0.1, 0.4, np.pi / 3, 0.2, (-1, 1), True, 0.4, convention).length == 0.4
    assert (old.d, old.a, old.alpha, old.theta, old.convention) == (0.1, 0.4, np.pi / 3, 0.2, convention)
    assert repr(old) == repr(new) == f"DH Joint name=j convention={convention} d=0.1 a=0.4 alpha={np.pi / 3} theta=0.2 bounds=(-1, 1)"
    with pytest.raises(ValueError, match="Unknown DH convention"):
        DHLink(name="j", convention="craig")


def test_origin_link_is_joint_origin():
    with pytest.warns(DeprecationWarning, match=r"ikpy\.link\.OriginLink .*ikpy\.joint\.Joint\.origin instead"):
        OriginLink = ikpy.link.OriginLink
    old = OriginLink()
    _same_joint(old, Joint.origin())
    assert old.name == "Base link" and old.joint_type == "fixed" and old.length == 1
    np.testing.assert_array_equal(old.get_frame_matrix(0.3), np.eye(4))


def test_the_former_classes_are_now_functions_returning_a_joint():
    with pytest.warns(DeprecationWarning):
        from ikpy.link import DHLink, OriginLink, URDFLink
    assert all(not isinstance(cls, type) for cls in (URDFLink, DHLink, OriginLink))
    assert type(OriginLink()) is Joint and type(DHLink(name="j")) is Joint


def test_link_is_base_joint():
    with pytest.warns(DeprecationWarning, match=r"ikpy\.link\.Link .*ikpy\.joint\.BaseJoint instead"):
        Link = ikpy.link.Link
    assert Link is BaseJoint
    assert isinstance(Joint.origin(), Link)


# get_link_frame_matrix


class _OldStyleJoint(BaseJoint):
    """A custom joint written for IKPy 4: it only implements get_link_frame_matrix"""

    def __init__(self, name, x):
        BaseJoint.__init__(self, name=name, length=x, bounds=(-3, 3))
        self.x = x
        self.has_rotation = True
        self.joint_type = "revolute"

    def get_link_frame_matrix(self, q):
        c, s = np.cos(q), np.sin(q)
        return np.array([[c, -s, 0, self.x], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def test_get_link_frame_matrix_of_a_joint():
    joint = _arm_joints()[2]
    with pytest.warns(DeprecationWarning, match="get_link_frame_matrix is deprecated.*use get_frame_matrix instead") as record:
        old = joint.get_link_frame_matrix(0.4)
    assert record[0].filename == __file__
    np.testing.assert_array_equal(old, joint.get_frame_matrix(0.4))


def test_a_subclass_implementing_get_link_frame_matrix_still_works():
    custom = [Joint.origin(), _OldStyleJoint("a", 0.5), _OldStyleJoint("b", 0.3), Joint(name="tip", origin_translation=[0.2, 0, 0], joint_type="fixed")]
    same = [Joint.origin(), Joint(name="a", origin_translation=[0.5, 0, 0], rotation=[0, 0, 1], bounds=(-3, 3)),
            Joint(name="b", origin_translation=[0.3, 0, 0], rotation=[0, 0, 1], bounds=(-3, 3)), Joint(name="tip", origin_translation=[0.2, 0, 0], joint_type="fixed")]
    old_chain, new_chain = Chain(custom, joints_mask=[0, True, True, 0]), Chain(same, joints_mask=[0, True, True, 0])
    joints = [0, 0.4, -0.7, 0]
    with pytest.warns(DeprecationWarning, match="_OldStyleJoint implements get_link_frame_matrix.*implement get_frame_matrix instead"):
        frame = old_chain.forward_kinematics(joints)
    np.testing.assert_allclose(frame, new_chain.forward_kinematics(joints), atol=1e-12)
    # The inverse kinematics too, with finite differences
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        solution = old_chain.inverse_kinematics(new_chain.forward_kinematics([0, 0.9, 0.5, 0])[:3, 3], initial_position=[False, 0.5, 0.2, False])
        np.testing.assert_allclose(old_chain.forward_kinematics(solution)[:3, 3], new_chain.forward_kinematics([0, 0.9, 0.5, 0])[:3, 3], atol=1e-4)
    # Called by its former name, the method of the subclass is called directly
    np.testing.assert_array_equal(custom[1].get_link_frame_matrix(0.4), same[1].get_frame_matrix(0.4))


def test_a_subclass_implementing_neither_name_raises_without_recursion():
    class Empty(BaseJoint):
        pass
    joint = Empty(name="empty", length=0)
    with pytest.raises(NotImplementedError):
        joint.get_frame_matrix(0.0)
    with pytest.warns(DeprecationWarning), pytest.raises(NotImplementedError):
        joint.get_link_frame_matrix(0.0)


# Chain


def test_chain_links_and_active_links_mask_arguments():
    new = Chain(_arm_joints(), joints_mask=[0, True, True, 0])
    with pytest.warns(DeprecationWarning, match="The links argument is deprecated.*use joints instead") as record:
        old = Chain(links=_arm_joints(), joints_mask=[0, True, True, 0])
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning, match="The active_joints_mask argument is deprecated.*use joints_mask instead") as record:
        old_joints_mask = Chain(_arm_joints(), active_joints_mask=[0, True, True, 0])
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning, match="The active_links_mask argument is deprecated.*use joints_mask instead") as record:
        old_links_mask = Chain(_arm_joints(), active_links_mask=[0, True, True, 0])
    assert record[0].filename == __file__
    for chain in (old, old_joints_mask, old_links_mask):
        assert [joint.name for joint in chain.joints] == [joint.name for joint in new.joints]
        np.testing.assert_array_equal(chain.active_joints_mask, new.active_joints_mask)
        assert chain.joints_mask == new.joints_mask
        np.testing.assert_array_equal(chain.forward_kinematics([0, 0.3, 0.2, 0]), new.forward_kinematics([0, 0.3, 0.2, 0]))


def test_chain_giving_both_names_raises():
    with pytest.raises(TypeError, match="joints or links"):
        Chain(_arm_joints(), links=_arm_joints())
    with pytest.raises(TypeError, match="joints_mask or active_joints_mask"):
        Chain(_arm_joints(), joints_mask=[0, True, True, 0], active_joints_mask=[0, True, True, 0])
    with pytest.raises(TypeError, match="active_joints_mask or active_links_mask"):
        Chain(_arm_joints(), active_joints_mask=[0, True, True, 0], active_links_mask=[0, True, True, 0])
    with pytest.raises(TypeError, match="joints"):
        Chain()


def test_chain_former_attributes():
    chain = Chain(_arm_joints(), joints_mask=[0, True, True, 0])
    with pytest.warns(DeprecationWarning, match=r"Chain\.links is deprecated.*use Chain\.joints instead") as record:
        assert chain.links is chain.joints
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning, match=r"Chain\.active_links_mask is deprecated.*use Chain\.active_joints_mask instead"):
        assert chain.active_links_mask is chain.active_joints_mask
    with pytest.warns(DeprecationWarning, match=r"Chain\.links_mask is deprecated.*use Chain\.joints_mask instead"):
        assert chain.links_mask == chain.joints_mask == [0.0, True, True, 0.0]

    # And set
    joints = _arm_joints()
    with pytest.warns(DeprecationWarning, match=r"Chain\.links is deprecated"):
        chain.links = joints
    assert chain.joints is joints
    mask = np.array([False, True, False, False])
    with pytest.warns(DeprecationWarning, match=r"Chain\.active_links_mask is deprecated"):
        chain.active_links_mask = mask
    assert chain.active_joints_mask is mask


@pytest.mark.parametrize("loader,path,selection", [
    (Chain.from_urdf_file, POPPY_TORSO, TORSO_ARM),
    (Chain.from_mjcf_file, SIMPLE_ARM, {"tip_offset": [0, 0, 0.1]}),
    (Chain.from_bvh_file, SKELETON, {"base": "Hips", "tip": "LeftForeArm"}),
])
def test_parsers_active_links_mask_argument(loader, path, selection):
    mask = loader(path, **selection).joints_mask
    # Hold the first active joint at 0.1
    mask[mask.index(True)] = 0.1
    new = loader(path, joints_mask=mask, **selection)
    with pytest.warns(DeprecationWarning, match="The active_joints_mask argument is deprecated.*use joints_mask instead") as record:
        old_joints = loader(path, active_joints_mask=mask, **selection)
    assert record[0].filename == __file__
    with pytest.warns(DeprecationWarning, match="The active_links_mask argument is deprecated.*use joints_mask instead") as record:
        old_links = loader(path, active_links_mask=mask, **selection)
    assert record[0].filename == __file__
    assert old_joints.joints_mask == old_links.joints_mask == new.joints_mask == mask
    with pytest.raises(TypeError, match="joints_mask or active_joints_mask"):
        loader(path, joints_mask=mask, active_joints_mask=mask, **selection)
    with pytest.raises(TypeError, match="active_joints_mask or active_links_mask"):
        loader(path, active_joints_mask=mask, active_links_mask=mask, **selection)


# JSON


def test_json_files_keep_loading_the_active_links_mask(tmp_path):
    # The files of the resources, written before IKPy 5.0, load silently
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        baxter = Chain.from_json_file(BAXTER_LEFT_ARM)
    assert baxter.joints_mask == json.load(open(BAXTER_LEFT_ARM))["active_links_mask"]

    # Files written before IKPy 5.0 (active_links_mask) and in IKPy 5.0 (active_joints_mask) load silently
    shutil.copy(POPPY_TORSO, tmp_path / "poppy_torso.URDF")
    for key in ("active_links_mask", "active_joints_mask"):
        old_file = tmp_path / "old.json"
        old_file.write_text(json.dumps({"base": "base", "tip": "r_elbow_y", "tip_offset": [0, 0.18, 0], "urdf_file": "poppy_torso.URDF",
                                        key: TORSO_MASK, "name": "old", "version": "v2"}))
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            old = Chain.from_json_file(str(old_file))
        assert old.joints_mask == TORSO_MASK

    # Written again, it names the mask joints_mask
    saved = json.load(open(old.to_json_file(force=True)))
    assert saved["joints_mask"] == TORSO_MASK and "active_joints_mask" not in saved and "active_links_mask" not in saved
    assert Chain.from_json_file(str(tmp_path / "old.json")).joints_mask == TORSO_MASK
