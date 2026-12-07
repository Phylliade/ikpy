# coding= utf8
"""
This module contains the main functions used to parse MJCF (MuJoCo XML) files.

MJCF is MuJoCo's native XML format for defining robots and environments.
Unlike URDF which has a flat structure with separate joints and links,
MJCF uses a hierarchical structure where bodies are nested inside each other.

For more information, see: https://mujoco.readthedocs.io/en/latest/modeling.html
"""

import xml.etree.ElementTree as ET
import numpy as np
import warnings

# Ikpy imports
from ikpy import link as lib_link
from ikpy import logs
from ikpy import selection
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
        (translation, orientation_rpy) where orientation is in radians
    """
    # Parse position
    pos = [0, 0, 0]
    if "pos" in body_elem.attrib:
        pos = [float(x) for x in body_elem.attrib["pos"].split()]

    # Parse orientation - MJCF supports multiple formats
    orientation_rpy = [0, 0, 0]

    if "quat" in body_elem.attrib:
        quat = [float(x) for x in body_elem.attrib["quat"].split()]
        orientation_rpy = mjcf_utils.quat_to_rpy(quat)

    elif "axisangle" in body_elem.attrib:
        axisangle = [float(x) for x in body_elem.attrib["axisangle"].split()]
        angle = axisangle[3]
        if compiler_settings["angle"] == "degree":
            angle = np.radians(angle)
        orientation_rpy = mjcf_utils.axisangle_to_rpy(axisangle[:3], angle)

    elif "euler" in body_elem.attrib:
        euler = [float(x) for x in body_elem.attrib["euler"].split()]
        if compiler_settings["angle"] == "degree":
            euler = [np.radians(e) for e in euler]
        orientation_rpy = mjcf_utils.euler_to_rpy(euler, compiler_settings["eulerseq"])

    elif "xyaxes" in body_elem.attrib:
        xyaxes = [float(x) for x in body_elem.attrib["xyaxes"].split()]
        orientation_rpy = mjcf_utils.xyaxes_to_rpy(xyaxes)

    elif "zaxis" in body_elem.attrib:
        zaxis = [float(x) for x in body_elem.attrib["zaxis"].split()]
        orientation_rpy = mjcf_utils.zaxis_to_rpy(zaxis)

    return pos, orientation_rpy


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


def _ball_joint_links(joint_info, origin_translation, origin_orientation):
    """
    Expand a ball joint into three revolute links, around the X, Y and Z axes of the joint frame, in that order.

    The rotation of the ball joint is ``Rx(angle_x) @ Ry(angle_y) @ Rz(angle_z)``: the links are named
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
        Position of the joint in the frame of the previous link
    origin_orientation: list
        Orientation (RPY) of the joint frame in the frame of the previous link

    Returns
    -------
    list[dict]
        The three links, in the format of the chain path
    """
    max_angle = joint_info["range"][1]
    return [{
        "name": "{}_{}".format(joint_info["name"], suffix),
        "type": "revolute",
        "origin_translation": origin_translation if index == 0 else [0, 0, 0],
        "origin_orientation": origin_orientation if index == 0 else [0, 0, 0],
        "rotation": axis,
        "translation": None,
        "bounds": (-max_angle, max_angle)
    } for index, (suffix, axis) in enumerate(BALL_JOINT_AXES)]


def _traverse_body_tree(defaults, body_elem, compiler_settings, chain_path, base_elements, current_depth=0, follow_first_child=True,
                        parent_offset=(0, 0, 0)):
    """
    Recursively traverse the body tree and extract kinematic chain.

    Parameters
    ----------
    defaults: dict
        ``"joints"``: joint attributes of each default class (see ``_get_joint_defaults``),
        ``"bodies"``: class applied by default in each body (see ``_get_body_classes``)
    body_elem: xml.etree.ElementTree.Element
        Current body element
    compiler_settings: dict
        Compiler settings
    chain_path: list
        List to accumulate chain elements
    base_elements: list or None
        List of body names to follow, or None to follow first child
    current_depth: int
        Current recursion depth
    follow_first_child: bool
        Once the list of names is exhausted, whether to go on with the first child of each body down to a leaf
        (the deprecated behaviour) or to stop
    parent_offset: tuple
        Translation from the frame of the last link of the parent body back to the parent body frame: minus the
        anchor (``pos``) of the parent's last joint. MuJoCo rotates a body around the anchor of its joints without
        moving the body frame, so the offset is added to this body's position.

    Returns
    -------
    bool
        True if we should continue traversing
    """
    body_name = body_elem.get("name", f"body_{current_depth}")
    logs.logger.debug(f"Processing body: {body_name}")

    # Check if we should process this body based on base_elements
    if base_elements is not None and len(base_elements) > 0:
        if body_name != base_elements[0]:
            return False
        base_elements = base_elements[1:]

    # Class applied to the joints of this body that don't name one (childclass, inherited down the body tree)
    childclass = defaults["bodies"][body_elem]

    # Parse body transform
    body_pos, body_orientation = _parse_body_transform(body_elem, compiler_settings)
    body_pos = [body_pos[j] + parent_offset[j] for j in range(3)]
    # Translation from the frame of this body's last link back to the body frame, for the children
    child_offset = [0.0, 0.0, 0.0]

    # Find joints in this body
    joints = body_elem.findall("joint")

    if len(joints) == 0:
        # No joint means this body is welded to parent - create a fixed link
        chain_path.append({
            "name": body_name,
            "type": "fixed",
            "origin_translation": body_pos,
            "origin_orientation": body_orientation,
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

            # MuJoCo moves the body by T(pos) @ J @ T(-pos) for each joint, in order, where pos is the joint anchor
            # in the body frame. Each link sits at the anchor of its joint: the first one includes the body
            # transform, the next ones go from the previous anchor to theirs, and the children go back from the
            # last anchor to the body frame (child_offset).
            anchor = np.array(joint_info["pos"], dtype=float)
            if i == 0:
                body_rotation = geometry.rpy_matrix(*body_orientation)
                origin_translation = (np.array(body_pos, dtype=float) + body_rotation @ anchor).tolist()
                origin_orientation = body_orientation
            else:
                origin_translation = (anchor + np.array(child_offset)).tolist()
                origin_orientation = [0, 0, 0]
            child_offset = (-anchor).tolist()

            # Map MJCF joint types to IKPy joint types
            # MuJoCo moves the joint by its value minus ref: put the motion by -ref in the origin of the link
            ref = joint_info["ref"]
            if joint_info["type"] in ["hinge", "revolute"]:
                ikpy_type = "revolute"
                rotation_axis = _normalized_joint_axis(joint_info)
                translation_axis = None
                if ref != 0:
                    origin_rotation = geometry.rpy_matrix(*origin_orientation) @ geometry.axis_rotation_matrix(rotation_axis, -ref)
                    origin_orientation = mjcf_utils.rotation_matrix_to_rpy(origin_rotation)
            elif joint_info["type"] in ["slide", "prismatic"]:
                ikpy_type = "prismatic"
                rotation_axis = None
                translation_axis = _normalized_joint_axis(joint_info)
                if ref != 0:
                    origin_translation = (np.array(origin_translation) - ref * geometry.rpy_matrix(*origin_orientation) @ translation_axis).tolist()
            elif joint_info["type"] == "ball":
                chain_path.extend(_ball_joint_links(joint_info, origin_translation, origin_orientation))
                continue
            elif joint_info["type"] == "free":
                warnings.warn(f"Free joint '{joint_info['name']}' not supported, treating as fixed")
                ikpy_type = "fixed"
                rotation_axis = None
                translation_axis = None
            else:
                ikpy_type = "fixed"
                rotation_axis = None
                translation_axis = None

            chain_path.append({
                "name": joint_info["name"],
                "type": ikpy_type,
                "origin_translation": origin_translation,
                "origin_orientation": origin_orientation,
                "rotation": rotation_axis,
                "translation": translation_axis,
                "bounds": tuple(joint_info["range"])
            })

    # Find child bodies and traverse
    child_bodies = body_elem.findall("body")
    next_body = None
    if base_elements is not None and len(base_elements) > 0:
        # Follow the specified path (if the specified body is not found, stop)
        next_body = next((child for child in child_bodies if child.get("name") == base_elements[0]), None)
    elif follow_first_child and len(child_bodies) > 0:
        next_body = child_bodies[0]
        base_elements = None

    if next_body is not None:
        _traverse_body_tree(defaults, next_body, compiler_settings, chain_path, base_elements, current_depth + 1, follow_first_child,
                            parent_offset=child_offset)
    elif any(child_offset):
        # The chain ends in this body: go back from the anchor of its last joint to the body frame
        chain_path.append({
            "name": "{}_frame".format(body_name),
            "type": "fixed",
            "origin_translation": child_offset,
            "origin_orientation": [0, 0, 0],
            "bounds": (-np.inf, np.inf)
        })

    return True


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
            raise ValueError("Two bodies of the MJCF file are named '{}'".format(name))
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
        raise ValueError("Body '{}' not found in the MJCF file. Bodies: {}".format(base, list(bodies)))
    if tip is None:
        tip = selection.unique_leaf(children_of, base, "bodies")
    elif tip not in bodies:
        raise ValueError("Body '{}' not found in the MJCF file. Bodies: {}".format(tip, list(bodies)))
    return selection.path_between(parent_of, base, tip)


def get_mjcf_parameters(mjcf_file, base=None, tip=None, tip_offset=None, symbolic=True, base_elements=None, last_link_vector=None):
    """
    Returns translated parameters from the given MJCF file.
    Parse the MJCF bodies and joints into IKPY links.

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
        Optional: a translation added at the end of the chain, in the frame of its last joint (the end-effector
        offset)
    symbolic: bool
        Use symbolic matrix computations
    base_elements: list of strings
        Deprecated, use base and tip. An ordered list of body names to follow; when the list is exhausted, the
        parser follows the first child of each body down to a leaf.
    last_link_vector: numpy.array
        Deprecated, use tip_offset.

    Returns
    -------
    list[ikpy.link.URDFLink]
        List of links that can be used to create a Chain

    Example
    -------
    >>> # Parse UR5e robot
    >>> links = get_mjcf_parameters("ur5e.xml", base="base", tip="wrist_3_link")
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

    defaults = {"joints": _get_joint_defaults(root), "bodies": _get_body_classes(worldbody)}

    base, tip, tip_offset, legacy = selection.resolve_selection(base, tip, tip_offset, base_elements, last_link_vector)
    chain_path = []

    if legacy is not None:
        # Deprecated: follow the given body names, then the first child of each body down to a leaf
        base_elements = list(legacy[0]) if legacy[0] is not None else []
        if len(base_elements) > 0:
            start_body = None
            for body in worldbody.iter("body"):
                if body.get("name") == base_elements[0]:
                    start_body = body
                    break
            if start_body is None:
                raise ValueError(f"Starting body '{base_elements[0]}' not found in MJCF")
            _traverse_body_tree(defaults, start_body, compiler_settings, chain_path, base_elements)
        else:
            first_body = worldbody.find("body")
            if first_body is None:
                raise ValueError("No body found in worldbody")
            _traverse_body_tree(defaults, first_body, compiler_settings, chain_path, None)
    else:
        if worldbody.find("body") is None:
            raise ValueError("No body found in worldbody")
        path = _resolve_mjcf_path(worldbody, base, tip)
        bodies, _, _ = _mjcf_tree(worldbody)
        _traverse_body_tree(defaults, bodies[path[0]], compiler_settings, chain_path, path, follow_first_child=False)

    # Convert chain_path to URDFLink objects
    parameters = []
    for link_info in chain_path:
        parameters.append(lib_link.URDFLink(
            name=link_info["name"],
            bounds=link_info.get("bounds", (-np.inf, np.inf)),
            origin_translation=link_info["origin_translation"],
            origin_orientation=link_info["origin_orientation"],
            rotation=link_info.get("rotation"),
            translation=link_info.get("translation"),
            use_symbolic_matrix=symbolic,
            joint_type=link_info["type"]
        ))

    # Add the tip offset if provided
    if tip_offset is not None:
        parameters.append(lib_link.URDFLink(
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
