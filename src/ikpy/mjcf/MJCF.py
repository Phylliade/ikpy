"""
This module contains the main functions used to parse MJCF (MuJoCo XML) files.

MJCF is MuJoCo's native XML format for defining robots and environments.
Unlike URDF which has a flat structure with separate joints and links,
MJCF uses a hierarchical structure where bodies are nested inside each other.

For more information, see: https://mujoco.readthedocs.io/en/latest/modeling.html
"""

import warnings
import xml.etree.ElementTree as ET

import numpy as np

# Ikpy imports
from ikpy import logs, selection
from ikpy.joint import Joint
from ikpy.utils import geometry

from . import utils as mjcf_utils


def _get_compiler_settings(root):
    """
    Extract compiler settings from the MJCF file.

    Parameters
    ----------
    root: xml.etree.ElementTree.Element
        The root element of the MJCF XML

    Returns
    -------
    dict
        Compiler settings including angle unit
    """
    settings = {
        "angle": "degree",  # Default is degree in MJCF
        "eulerseq": "xyz"   # Default euler sequence
    }

    compiler = root.find("compiler")
    if compiler is not None:
        if "angle" in compiler.attrib:
            settings["angle"] = compiler.attrib["angle"]
        if "eulerseq" in compiler.attrib:
            settings["eulerseq"] = compiler.attrib["eulerseq"]

    return settings


def _get_joint_defaults(root):
    """
    Resolve the joint defaults of every default class, following MJCF's inheritance rules.

    The top-level ``<default>`` element is the ``main`` class. Each nested ``<default class="...">`` inherits the
    joint attributes of its parent class and overrides only the ones its own ``<joint>`` element sets.

    Parameters
    ----------
    root: xml.etree.ElementTree.Element
        The root element of the MJCF XML

    Returns
    -------
    dict
        Class name -> joint attributes (raw XML strings) resolved for this class
    """
    classes = {"main": {}}

    def visit(default_elem, inherited, is_top_level):
        attributes = dict(inherited)
        joint_elem = default_elem.find("joint")
        if joint_elem is not None:
            attributes.update({key: value for key, value in joint_elem.attrib.items() if key not in ("name", "class")})
        class_name = default_elem.get("class")
        if is_top_level:
            classes["main"] = attributes
        if class_name is not None:
            classes[class_name] = attributes
        for child in default_elem.findall("default"):
            visit(child, attributes, False)

    for default_elem in root.findall("default"):
        visit(default_elem, {}, True)

    return classes


def _get_body_classes(worldbody):
    """
    Return the class applied by default to the joints of each body, following ``childclass`` down the body tree.

    Parameters
    ----------
    worldbody: xml.etree.ElementTree.Element
        The worldbody element of the MJCF XML

    Returns
    -------
    dict
        Body element -> class name
    """
    body_classes = {}
    stack = [(body, "main") for body in worldbody.findall("body")]
    while stack:
        body, inherited_class = stack.pop()
        body_class = body.get("childclass", inherited_class)
        body_classes[body] = body_class
        stack.extend((child, body_class) for child in body.findall("body"))
    return body_classes


def _parse_body_transform(body_elem, compiler_settings):
    """
    Parse the position and orientation of a body element.

    Parameters
    ----------
    body_elem: xml.etree.ElementTree.Element
        The body element
    compiler_settings: dict
        Compiler settings (angle unit, etc.)

    Returns
    -------
    tuple
        (translation, rotation) where rotation is the 3x3 rotation matrix of the body frame
    """
    # Parse position
    pos = [0, 0, 0]
    if "pos" in body_elem.attrib:
        pos = [float(x) for x in body_elem.attrib["pos"].split()]

    # Parse orientation - MJCF supports multiple formats
    rotation = np.eye(3)

    if "quat" in body_elem.attrib:
        quat = [float(x) for x in body_elem.attrib["quat"].split()]
        rotation = mjcf_utils.quat_to_rotation_matrix(quat)

    elif "axisangle" in body_elem.attrib:
        axisangle = [float(x) for x in body_elem.attrib["axisangle"].split()]
        angle = axisangle[3]
        if compiler_settings["angle"] == "degree":
            angle = np.radians(angle)
        rotation = mjcf_utils.axisangle_to_rotation_matrix(axisangle[:3], angle)

    elif "euler" in body_elem.attrib:
        euler = [float(x) for x in body_elem.attrib["euler"].split()]
        if compiler_settings["angle"] == "degree":
            euler = [np.radians(e) for e in euler]
        rotation = mjcf_utils.euler_to_rotation_matrix(euler, compiler_settings["eulerseq"])

    elif "xyaxes" in body_elem.attrib:
        xyaxes = [float(x) for x in body_elem.attrib["xyaxes"].split()]
        rotation = mjcf_utils.xyaxes_to_rotation_matrix(xyaxes)

    elif "zaxis" in body_elem.attrib:
        zaxis = [float(x) for x in body_elem.attrib["zaxis"].split()]
        rotation = mjcf_utils.zaxis_to_rotation_matrix(zaxis)

    return pos, rotation


def _expand_frames(element, compiler_settings):
    """
    Move the bodies and joints held by ``<frame>`` elements to the body around them, like the MuJoCo compiler does.

    A ``<frame>`` is only a coordinate transformation of its children: it disappears when the model is compiled.
    Frames can be nested, and the ``childclass`` of a frame applies to its children.

    Parameters
    ----------
    element: xml.etree.ElementTree.Element
        The worldbody, modified in place
    compiler_settings: dict
        Compiler settings (angle unit, etc.)

    Returns
    -------
    dict
        Body or joint element -> (translation, rotation) of the frame that held it, in the body around it
    """
    frames = {}

    def visit(parent):
        expanded = []
        for child in parent:
            visit(child)
            if child.tag != "frame":
                expanded.append(child)
                continue
            frame_pos, frame_rotation = _parse_body_transform(child, compiler_settings)
            childclass = child.get("childclass")
            for held in child:
                # The frames nested in this one are already expanded
                held_pos, held_rotation = frames.get(held, (np.zeros(3), np.eye(3)))
                frames[held] = (frame_pos + frame_rotation @ held_pos, frame_rotation @ held_rotation)
                class_attribute = "childclass" if held.tag == "body" else "class"
                if childclass is not None and held.get(class_attribute) is None:
                    held.set(class_attribute, childclass)
                expanded.append(held)
        parent[:] = expanded

    visit(element)
    return frames


def _normalized_joint_axis(joint_info):
    """Return the joint axis as a unit vector, like the MuJoCo compiler does.

    MJCF only gives the direction of the axis: its length is meaningless. A zero axis is a compile error in MuJoCo.
    """
    axis = np.array(joint_info["axis"], dtype=float)
    norm = np.linalg.norm(axis)
    if norm <= 1e-14:
        raise ValueError("Joint {} has a zero axis".format(joint_info["name"]))
    return (axis / norm).tolist()


def _parse_joint(joint_elem, compiler_settings, default_settings):
    """
    Parse a joint element.

    Parameters
    ----------
    joint_elem: xml.etree.ElementTree.Element
        The joint element
    compiler_settings: dict
        Compiler settings
    default_settings: dict
        Joint attributes (raw XML strings) of this joint's default class

    Returns
    -------
    dict
        Joint parameters
    """
    attributes = dict(default_settings)
    attributes.update(joint_elem.attrib)

    joint_info = {
        "name": attributes.get("name", "unnamed_joint"),
        "type": attributes.get("type", "hinge"),  # Default is hinge (revolute)
        "axis": [0.0, 0.0, 1.0],  # Default axis in MJCF
        "range": [-np.inf, np.inf],
        "pos": [0, 0, 0],
        "ref": 0.0
    }

    # Parse joint-specific position (offset within the body)
    if "pos" in attributes:
        joint_info["pos"] = [float(x) for x in attributes["pos"].split()]

    # Parse axis
    if "axis" in attributes:
        joint_info["axis"] = [float(x) for x in attributes["axis"].split()]

    # Parse range (limits)
    if "range" in attributes:
        range_vals = [float(x) for x in attributes["range"].split()]
        if compiler_settings["angle"] == "degree" and joint_info["type"] in ["hinge", "ball"]:
            range_vals = [np.radians(r) for r in range_vals]
        joint_info["range"] = range_vals

    # Parse the reference position: the joint value at which the body has the pose given in the file
    if "ref" in attributes:
        joint_info["ref"] = float(attributes["ref"])
        if compiler_settings["angle"] == "degree" and joint_info["type"] == "hinge":
            joint_info["ref"] = np.radians(joint_info["ref"])

    # Check limited attribute ("auto", the default, means limited when a range is given)
    if attributes.get("limited", "auto").lower() in ["false", "0"]:
        joint_info["range"] = [-np.inf, np.inf]

    return joint_info


BALL_JOINT_AXES = (("x", [1.0, 0.0, 0.0]), ("y", [0.0, 1.0, 0.0]), ("z", [0.0, 0.0, 1.0]))


def _ball_joint_axes(joint_info, origin_translation, origin_rotation, post_transform=None):
    """
    Expand a ball joint into three revolute joints of the chain, around the X, Y and Z axes of the joint frame, in that order.

    The rotation of the ball joint is ``Rx(angle_x) @ Ry(angle_y) @ Rz(angle_z)``: the three joints are named
    ``<joint>_x``, ``<joint>_y`` and ``<joint>_z``, and :func:`ikpy.mjcf.utils.ball_joint_angles_to_quat` and
    :func:`ikpy.mjcf.utils.quat_to_ball_joint_angles` convert their angles from and to MuJoCo's quaternion.
    Like any Euler decomposition, this one is singular when ``angle_y`` is +-90 degrees.

    MuJoCo limits the total rotation angle of a ball joint to the second value of its range. Each of the three
    angles is bounded by this value: the limit is exact for a rotation around a single axis, and allows somewhat
    larger total rotations around other axes.

    Parameters
    ----------
    joint_info: dict
        The ball joint, parsed by ``_parse_joint``
    origin_translation: list
        Position of the joint in the frame of the previous joint of the chain
    origin_rotation: numpy.array
        Rotation matrix of the joint frame in the frame of the previous joint of the chain
    post_transform: numpy.array
        The 4x4 transformation from the joint frame back to the body frame, applied after the last of the three joints

    Returns
    -------
    list[dict]
        The three joints, in the format of the chain path
    """
    max_angle = joint_info["range"][1]
    return [{
        "name": "{}_{}".format(joint_info["name"], suffix),
        "type": "revolute",
        "origin_translation": origin_translation if index == 0 else [0, 0, 0],
        "origin_rotation": origin_rotation if index == 0 else np.eye(3),
        "rotation": axis,
        "translation": None,
        "bounds": (-max_angle, max_angle),
        "post_transform": post_transform if index == len(BALL_JOINT_AXES) - 1 else None,
    } for index, (suffix, axis) in enumerate(BALL_JOINT_AXES)]


def _body_joints(defaults, frames, body_elem, compiler_settings, chain_path):
    """
    Append the joints of a body to the chain: one per MJCF joint, or a fixed joint when the body has no joint.

    Parameters
    ----------
    defaults: dict
        ``"joints"``: joint attributes of each default class (see ``_get_joint_defaults``),
        ``"bodies"``: class applied by default in each body (see ``_get_body_classes``)
    frames: dict
        Transformation of the bodies and joints that were held by a ``<frame>`` (see ``_expand_frames``)
    body_elem: xml.etree.ElementTree.Element
        Current body element
    compiler_settings: dict
        Compiler settings
    chain_path: list
        List to accumulate chain elements
    """
    body_name = body_elem.get("name")
    logs.logger.debug(f"Processing body: {body_name}")

    # Class applied to the joints of this body that don't name one (childclass, inherited down the body tree)
    childclass = defaults["bodies"][body_elem]

    # Parse body transform
    body_pos, body_rotation = _parse_body_transform(body_elem, compiler_settings)
    if body_elem in frames:
        frame_pos, frame_rotation = frames[body_elem]
        body_pos = (frame_pos + frame_rotation @ body_pos).tolist()
        body_rotation = frame_rotation @ body_rotation

    # Find joints in this body
    joints = body_elem.findall("joint")

    if len(joints) == 0:
        # No joint means this body is welded to parent - create a fixed joint
        chain_path.append({
            "name": body_name,
            "type": "fixed",
            "origin_translation": body_pos,
            "origin_rotation": body_rotation,
            "axis": None,
            "bounds": (-np.inf, np.inf)
        })
    else:
        # Process each joint
        for i, joint_elem in enumerate(joints):
            # Get default class for this joint
            joint_class = joint_elem.get("class", childclass)
            if joint_class not in defaults["joints"]:
                raise ValueError(f"Joint '{joint_elem.get('name')}' uses the undefined default class '{joint_class}'")
            default_settings = defaults["joints"][joint_class]

            joint_info = _parse_joint(joint_elem, compiler_settings, default_settings)
            if joint_elem in frames:
                frame_pos, frame_rotation = frames[joint_elem]
                joint_info["pos"] = (frame_pos + frame_rotation @ joint_info["pos"]).tolist()
                joint_info["axis"] = (frame_rotation @ joint_info["axis"]).tolist()

            # MuJoCo moves the body by T(pos) @ J @ T(-pos) for each joint, in order, where pos is the joint anchor
            # in the body frame: each joint is a Joint with the origin T(pos) (after the body transform for the first
            # one) and the post transform T(-pos). The frame after each joint is then the body frame, as in MuJoCo
            anchor = np.array(joint_info["pos"], dtype=float)
            if i == 0:
                origin_translation = (np.array(body_pos, dtype=float) + body_rotation @ anchor).tolist()
                origin_rotation = body_rotation
            else:
                origin_translation = anchor.tolist()
                origin_rotation = np.eye(3)
            post_transform = geometry.to_transformation_matrix(-anchor, np.eye(3)) if anchor.any() else None

            # Map MJCF joint types to IKPy joint types
            # MuJoCo moves the joint by its value minus ref: put the motion by -ref in the origin of the joint
            ref = joint_info["ref"]
            if joint_info["type"] in ["hinge", "revolute"]:
                ikpy_type = "revolute"
                rotation_axis = _normalized_joint_axis(joint_info)
                translation_axis = None
                if ref != 0:
                    origin_rotation = origin_rotation @ geometry.axis_rotation_matrix(rotation_axis, -ref)
            elif joint_info["type"] in ["slide", "prismatic"]:
                ikpy_type = "prismatic"
                rotation_axis = None
                translation_axis = _normalized_joint_axis(joint_info)
                if ref != 0:
                    origin_translation = (np.array(origin_translation) - ref * origin_rotation @ translation_axis).tolist()
            elif joint_info["type"] == "ball":
                chain_path.extend(_ball_joint_axes(joint_info, origin_translation, origin_rotation, post_transform))
                continue
            elif joint_info["type"] == "free":
                warnings.warn(f"Free joint '{joint_info['name']}' not supported, treating as fixed")
                ikpy_type = "fixed"
                rotation_axis = None
                translation_axis = None
                post_transform = None
            else:
                ikpy_type = "fixed"
                rotation_axis = None
                translation_axis = None
                post_transform = None

            chain_path.append({
                "name": joint_info["name"],
                "type": ikpy_type,
                "origin_translation": origin_translation,
                "origin_rotation": origin_rotation,
                "rotation": rotation_axis,
                "translation": translation_axis,
                "bounds": tuple(joint_info["range"]),
                "post_transform": post_transform,
            })


def _mjcf_tree(worldbody):
    """Index the bodies of a MJCF file: name -> element, child -> parent name, parent -> child names"""
    bodies = {}
    parent_of = {}
    children_of = {}
    stack = [(body, None) for body in reversed(worldbody.findall("body"))]
    while stack:
        body, parent = stack.pop()
        name = body.get("name")
        if name is None:
            raise ValueError("A body of the MJCF file has no name: name every body to select a chain")
        if name in bodies:
            raise ValueError(f"Two bodies of the MJCF file are named '{name}'")
        bodies[name] = body
        children_of[name] = [child.get("name") for child in body.findall("body")]
        if parent is not None:
            parent_of[name] = parent
        stack.extend((child, name) for child in reversed(body.findall("body")))
    return bodies, parent_of, children_of


def _resolve_mjcf_path(worldbody, base, tip):
    """Return the body names from base to tip"""
    bodies, parent_of, children_of = _mjcf_tree(worldbody)
    if base is None:
        base = selection.unique_root([body.get("name") for body in worldbody.findall("body")], "bodies")
    elif base not in bodies:
        raise ValueError(f"Body '{base}' not found in the MJCF file. Bodies: {list(bodies)}")
    if tip is None:
        tip = selection.unique_leaf(children_of, base, "bodies")
    elif tip not in bodies:
        raise ValueError(f"Body '{tip}' not found in the MJCF file. Bodies: {list(bodies)}")
    return selection.path_between(parent_of, base, tip)


def get_mjcf_parameters(mjcf_file, base=None, tip=None, tip_offset=None, symbolic=True):
    """
    Returns translated parameters from the given MJCF file.
    Parse the MJCF bodies and joints into IKPy joints.

    Parameters
    ----------
    mjcf_file: str
        The path of the MJCF file
    base: str
        The name of the body where the chain starts. Defaults to the only body under ``worldbody``; when there
        are several, the error lists them.
    tip: str
        The name of the body where the chain ends; the path from base to tip is found automatically. Defaults
        to the only leaf under base; when there are several, the error lists them.
    tip_offset: numpy.array
        Optional: a translation added at the end of the chain, in the frame of the tip body (the end-effector
        offset)
    symbolic: bool
        Ignored since IKPy 5.0: the kinematics are always precomputed, without sympy

    Returns
    -------
    list[ikpy.joint.Joint]
        List of joints that can be used to create a Chain. The frame after each joint is the frame of its body, as
        the ``xpos`` and ``xmat`` of MuJoCo

    Example
    -------
    >>> # Parse UR5e robot
    >>> joints = get_mjcf_parameters("ur5e.xml", base="base", tip="wrist_3_link")
    """
    tree = ET.parse(mjcf_file)
    root = tree.getroot()

    # Verify this is an MJCF file
    if root.tag != "mujoco":
        raise ValueError(f"Expected MJCF file (root element 'mujoco'), got '{root.tag}'")

    # Get compiler settings
    compiler_settings = _get_compiler_settings(root)
    logs.logger.debug(f"Compiler settings: {compiler_settings}")

    # Find worldbody
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("No 'worldbody' element found in MJCF file")

    frames = _expand_frames(worldbody, compiler_settings)
    defaults = {"joints": _get_joint_defaults(root), "bodies": _get_body_classes(worldbody)}

    if worldbody.find("body") is None:
        raise ValueError("No body found in worldbody")
    path = _resolve_mjcf_path(worldbody, base, tip)
    bodies, _, _ = _mjcf_tree(worldbody)
    chain_path = []
    for body_name in path:
        _body_joints(defaults, frames, bodies[body_name], compiler_settings, chain_path)

    # Convert chain_path to Joint objects
    parameters = []
    for spec in chain_path:
        parameters.append(Joint(
            name=spec["name"],
            bounds=spec.get("bounds", (-np.inf, np.inf)),
            origin_translation=spec["origin_translation"],
            origin_rotation=spec["origin_rotation"],
            rotation=spec.get("rotation"),
            translation=spec.get("translation"),
            use_symbolic_matrix=symbolic,
            joint_type=spec["type"],
            post_transform=spec.get("post_transform"),
        ))

    # Add the tip offset if provided
    if tip_offset is not None:
        parameters.append(Joint(
            origin_translation=tip_offset,
            origin_orientation=[0, 0, 0],
            rotation=None,
            translation=None,
            name="last_joint",
            use_symbolic_matrix=symbolic,
            joint_type="fixed"
        ))

    return parameters


def get_body_names(mjcf_file):
    """
    Get all body names from an MJCF file.

    Parameters
    ----------
    mjcf_file: str
        Path to the MJCF file

    Returns
    -------
    list[str]
        List of body names
    """
    tree = ET.parse(mjcf_file)
    root = tree.getroot()

    worldbody = root.find("worldbody")
    if worldbody is None:
        return []

    names = []
    for body in worldbody.iter("body"):
        name = body.get("name")
        if name:
            names.append(name)

    return names


def get_joint_names(mjcf_file):
    """
    Get all joint names from an MJCF file.

    Parameters
    ----------
    mjcf_file: str
        Path to the MJCF file

    Returns
    -------
    list[str]
        List of joint names
    """
    tree = ET.parse(mjcf_file)
    root = tree.getroot()

    worldbody = root.find("worldbody")
    if worldbody is None:
        return []

    names = []
    for joint in worldbody.iter("joint"):
        name = joint.get("name")
        if name:
            names.append(name)

    return names
