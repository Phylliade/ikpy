"""
This module contains the main functions used to parse URDF files.
"""

import itertools
import json
import warnings
import xml.etree.ElementTree as ET

import numpy as np

# Ikpy imports
from ikpy import logs, selection
from ikpy.joint import Joint


def _find_parent_link(root, joint_name):
    """Find the first link which is the parent of the given joint"""
    try:
        parent_link = next(joint.find("parent").attrib["link"]
                           for joint in root.iter("joint")
                           if joint.attrib["name"] == joint_name)
    except StopIteration:
        raise ValueError("Unable to locate the parent link") from None

    return parent_link


def get_chain_from_joints(urdf_file, joints):
    """
    Return a complete URDF chain (e.g. links + joints) from a list of joints.
    This function is notafbly used by PyPot, which considers only joints, but needs the links between them

    Parameters
    ----------
    urdf_file: str
    joints: list[str]

    Returns
    -------
    list[str]
        The names of the URDF links and joints of the chain, interleaved
    """
    tree = ET.parse(urdf_file)
    root = tree.getroot()

    links = [_find_parent_link(root, j) for j in joints]

    # Merge and interleave the `links` and `chain`
    # Two ways to do this:
    # First
    # chain = list(itertools.chain(*list(zip(links, joints))))

    # Second:
    iters = [iter(links), iter(joints)]
    chain = []
    for it in itertools.cycle(iters):
        try:
            item = next(it)
        except StopIteration:
            break
        chain.append(item)

    return chain


def _parse_urdf(urdf_file):
    """Parse a URDF file, and refuse a xacro file with a clear message"""
    tree = ET.parse(urdf_file)
    root = tree.getroot()
    if root.tag != "robot":
        raise ValueError(f"Expected a URDF file (root element 'robot'), got '{root.tag}' in {urdf_file}")
    for element in root.iter():
        unexpanded = "xacro" in element.tag or any("$(" in value or "${" in value for value in element.attrib.values())
        if unexpanded:
            raise ValueError(
                f"{urdf_file} is a xacro file, not a URDF file: it contains macros or expressions that must be expanded "
                f"first, with `xacro {urdf_file} > robot.urdf` (ROS) or `python -m xacro`")
    return root


def _urdf_tree(root):
    """Index the links and joints of a URDF

    Links and joints are two namespaces (a joint and its child link often share a name), so the nodes of the tree
    are keyed by ("link", name) and ("joint", name).

    Returns
    -------
    links: dict
        name -> link element
    joints: dict
        name -> joint element
    parent_of: dict
        node -> parent node: the parent link of a joint, the joint leading to a link
    children_of: dict
        node -> child nodes: the joints under a link, the child link of a joint
    """
    links = {link.attrib["name"]: link for link in root.findall("link")}
    joints = {}
    parent_of = {}
    children_of = {("link", name): [] for name in links}
    for joint in root.findall("joint"):
        name = joint.attrib["name"]
        joints[name] = joint
        node = ("joint", name)
        parent = ("link", joint.find("parent").attrib["link"])
        child = ("link", joint.find("child").attrib["link"])
        parent_of[node] = parent
        parent_of[child] = node
        children_of.setdefault(parent, []).append(node)
        children_of[node] = [child]
    return links, joints, parent_of, children_of


def _urdf_node(element, links, joints):
    """The node of a base or tip argument

    A string names a link or a joint; when a link and a joint share a name, the name means the link. A dict
    ``{"name": ..., "type": "link" | "joint"}`` says which of the two is meant.
    """
    if isinstance(element, dict):
        if set(element) != {"name", "type"} or element["type"] not in ("link", "joint"):
            raise ValueError(f'A URDF element given as a dict must be {{"name": ..., "type": "link"}} or {{"name": ..., "type": "joint"}}, got {element}')
        kind, name = element["type"], element["name"]
        namespace = links if kind == "link" else joints
        if name not in namespace:
            raise ValueError(f"'{name}' is not a {kind} of the URDF. {kind.capitalize()}s: {list(namespace)}")
        return (kind, name)
    if element in links:
        return ("link", element)
    if element in joints:
        return ("joint", element)
    raise ValueError(f"'{element}' is neither a link nor a joint of the URDF. Links: {list(links)}. Joints: {list(joints)}")


def _resolve_urdf_chain(root, base, tip):
    """Return the joint elements of the chain from base to tip

    base and tip are the names of a link or of a joint; when a joint and a link share a name, the link is meant.
    The chain starts with the joints under a base link, or with a base joint itself; it ends with the joint
    leading to a tip link, or with a tip joint itself.
    """
    links, joints, parent_of, children_of = _urdf_tree(root)
    display = lambda node: node[1]  # noqa: E731

    if base is None:
        roots = [node for node in children_of if node[0] == "link" and node not in parent_of]
        base_node = selection.unique_root(roots, "links", display)
    else:
        base_node = _urdf_node(base, links, joints)

    if tip is None:
        tip_node = selection.unique_leaf(children_of, base_node, "links", display)
    else:
        tip_node = _urdf_node(tip, links, joints)

    path = selection.path_between(parent_of, base_node, tip_node, display)
    chain_joints = [joints[name] for kind, name in path if kind == "joint"]
    logs.logger.debug("URDF chain from {} to {}: {}".format(display(base_node), display(tip_node), [joint.attrib["name"] for joint in chain_joints]))
    return chain_joints


def _v1_base_and_tip(urdf_file, elements):
    """Translate the selection of a chain saved in the format v1 of our JSON files into base and tip

    The format v1 stores ``elements``: an ordered list of names, alternately links and joints and starting with a
    link (``["base_link"]`` when it is empty), completed by following the first child of each element down to a
    leaf: the first joint, in the order of the file, whose parent is the current link, and the child link of the
    current joint. Only the joints make the chain: a link given by name is just where the search for an unnamed
    next joint starts (some files of IKPy name a link of the wrong side there, without consequence). The joints
    found this way follow each other in the tree, so they are the chain from the first link to the last joint.

    Returns
    -------
    base, tip: dict
        ``{"name": ..., "type": "link" | "joint"}``, as accepted by :func:`get_urdf_parameters`
    """
    if elements is None:
        elements = ["base_link"]
    elements = list(elements)
    if elements == []:
        raise ValueError("The elements of a v1 chain can't be the empty list []")

    root = _parse_urdf(urdf_file)
    links, joints, parent_of, children_of = _urdf_tree(root)
    first_link = elements.pop(0)
    if first_link not in links:
        raise ValueError(f"Error: link '{first_link}' given but not found in the URDF. Available links: {list(links)}")

    # The walk of the former parser: alternately find the next joint below the current link, and the next link
    current_link = first_link
    chain_joints = []
    while True:
        # Next joint
        given = elements.pop(0) if elements else None
        if given is None:
            children = children_of.get(("link", current_link), [])
            if not children:
                break
            current_joint = children[0][1]
        elif given not in joints:
            raise ValueError(f"Error: joint '{given}' given but not found in the URDF. Available joints: {list(joints)}")
        else:
            current_joint = given
        chain_joints.append(current_joint)
        # Next link
        given = elements.pop(0) if elements else None
        if given is None:
            current_link = joints[current_joint].find("child").attrib["link"]
            if current_link not in links:
                break
        elif given not in links:
            raise ValueError(f"Error: link '{given}' given but not found in the URDF. Available links: {list(links)}")
        else:
            current_link = given

    base = {"name": first_link, "type": "link"}
    tip = {"name": chain_joints[-1], "type": "joint"} if chain_joints else base
    path_joints = [name for kind, name in selection.path_between(parent_of, ("link", first_link), (tip["type"], tip["name"]), lambda node: node[1]) if kind == "joint"] if chain_joints else []
    if path_joints != chain_joints:
        raise ValueError(f"The joints of the v1 chain {chain_joints} do not follow each other in the tree of {urdf_file}")
    return base, tip


def _urdf_joint(joint, symbolic):
    """Build the IKPy joint of a URDF joint, with the conventions of ROS (urdfdom and KDL)"""
    name = joint.attrib["name"]
    origin_translation = [0, 0, 0]
    origin_orientation = [0, 0, 0]
    rotation = None
    translation = None
    bounds = [-np.inf, np.inf]

    origin = joint.find("origin")
    if origin is not None:
        if "xyz" in origin.attrib.keys():
            origin_translation = [float(x) for x in origin.attrib["xyz"].split()]
        if "rpy" in origin.attrib.keys():
            origin_orientation = [float(x) for x in origin.attrib["rpy"].split()]

    joint_type = joint.attrib["type"]
    if joint_type in ("floating", "planar"):
        # Like KDL: these joints have no single joint value, the chain goes through them as through a fixed joint
        warnings.warn(f"Joint {name} is of type '{joint_type}', which has several degrees of freedom: it is treated as a fixed joint, as KDL does")
        joint_type = "fixed"
    if joint_type not in ["revolute", "continuous", "prismatic", "fixed"]:
        raise ValueError(f"Unknown joint type: {joint_type}")

    axis = joint.find("axis")
    if axis is not None:
        if "xyz" in axis.attrib:
            axis_xyz = axis.attrib["xyz"]
        else:
            # The xyz attribute is required by the URDF specification; fall back on the
            # same default as a missing axis element, but let the user know
            warnings.warn(f"Joint {name} has an 'axis' element without an 'xyz' attribute. Defaulting to the URDF default axis (1, 0, 0)")
            axis_xyz = "1 0 0"
        axis_vector = np.array([float(x) for x in axis_xyz.split()])
        if joint_type != "fixed":
            norm = np.linalg.norm(axis_vector)
            if norm == 0:
                raise ValueError(f"Joint {name} has a zero axis")
            if not np.isclose(norm, 1.0):
                # Like KDL: the axis is a direction, its length is meaningless
                warnings.warn(f"Joint {name} has a non-unit axis {axis_vector.tolist()}: it is normalized")
                axis_vector = axis_vector / norm
        if joint_type in ("revolute", "continuous"):
            rotation = axis_vector.tolist()
            translation = None
        elif joint_type == "prismatic":
            rotation = None
            translation = axis_vector.tolist()
        elif joint_type == "fixed":
            warnings.warn(f"Joint {name} is of type: fixed, but has an 'axis' attribute defined. This is not in the URDF spec and thus this axis is ignored")
        else:
            raise ValueError(f"Unknown joint type with an axis: {joint_type}, {axis}")
    elif joint_type in ("revolute", "continuous"):
        # No axis element at all: the URDF specification defaults the
        # joint axis to (1, 0, 0)
        rotation = [1, 0, 0]
        translation = None
    elif joint_type == "prismatic":
        translation = [1, 0, 0]
        rotation = None

    limit = joint.find("limit")
    # Continuous joints have no limits in the URDF specification, so
    # their bounds always stay unbounded, even if a limit element is
    # present in the file.
    if limit is not None and joint_type != "continuous":
        if "lower" in limit.attrib:
            bounds[0] = float(limit.attrib["lower"])
        if "upper" in limit.attrib:
            bounds[1] = float(limit.attrib["upper"])

    # A mimic element makes this joint's value a function of another
    # joint's value: value = multiplier * value(master) + offset. The
    # multiplier and offset attributes are optional in the specification
    # and default to 1 and 0.
    mimic = joint.find("mimic")
    mimic_joint = None
    mimic_multiplier = 1.0
    mimic_offset = 0.0
    if mimic is not None:
        if "joint" not in mimic.attrib:
            raise ValueError(f"Joint {name} has a 'mimic' element without a 'joint' attribute")
        mimic_joint = mimic.attrib["joint"]
        if "multiplier" in mimic.attrib:
            mimic_multiplier = float(mimic.attrib["multiplier"])
        if "offset" in mimic.attrib:
            mimic_offset = float(mimic.attrib["offset"])

    return Joint(
        name=name,
        bounds=tuple(bounds),
        origin_translation=origin_translation,
        origin_orientation=origin_orientation,
        rotation=rotation,
        translation=translation,
        use_symbolic_matrix=symbolic,
        joint_type=joint_type,
        mimic_joint=mimic_joint,
        mimic_multiplier=mimic_multiplier,
        mimic_offset=mimic_offset
    )


def get_urdf_parameters(urdf_file, base=None, tip=None, tip_offset=None, symbolic=True):
    """
    Returns translated parameters from the given URDF file.
    Parse the URDF joints into IKPy joints, throw away the URDF links.

    Parameters
    ----------
    urdf_file: str
        The path of the URDF file
    base: str or dict
        The name of the link or joint where the chain starts. Defaults to the root link of the file. The chain
        starts with the joints under a link, or with the joint itself. When a link and a joint share a name, the
        name means the link; ``{"name": ..., "type": "joint"}`` or ``{"name": ..., "type": "link"}`` says which one is meant.
    tip: str or dict
        The name of the link or joint where the chain ends, as a string or a dict like base. The path from base
        to tip is found automatically. Defaults to the only leaf under base; when there are several, the error
        lists them.
    tip_offset: numpy.array
        Optional : a translation added at the end of the chain, in the frame of its last joint, as a fixed
        joint named ``last_joint``
    symbolic: bool
        Ignored since IKPy 5.0: the kinematics are always precomputed, without sympy

    Returns
    -------
    list[ikpy.joint.Joint]
    """
    root = _parse_urdf(urdf_file)
    joints = _resolve_urdf_chain(root, base, tip)

    parameters = [_urdf_joint(joint, symbolic) for joint in joints]

    # Add the tip offset
    if tip_offset is not None:
        # The last joint doesn't provide a rotation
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


def _get_motor_parameters(json_file):
    """Returns a dictionary with joints as keys, and a description (dict) of each joint as value"""
    with open(json_file) as motor_fd:
        global_config = json.load(motor_fd)

    motors = global_config["motors"]
    # Returned dict
    motor_config = {}

    # Add motor to the config
    for motor in motors:
        motor_config[motor] = motors[motor]

    return motor_config


def _convert_angle_to_pypot(angle, joint, **kwargs):
    """Converts an angle to a PyPot-compatible format"""
    angle_deg = (angle * 180 / np.pi)

    if joint["orientation-convention"] == "indirect":
        angle_deg = -1 * angle_deg

    # UGLY
    if joint["name"].startswith("l_shoulder_x"):
        angle_deg = -1 * angle_deg

    angle_pypot = angle_deg - joint["offset"]

    return angle_pypot


def _convert_angle_from_pypot(angle, joint, **kwargs):
    """Converts an angle to a PyPot-compatible format"""
    angle_internal = angle + joint["offset"]

    if joint["orientation-convention"] == "indirect":
        angle_internal = -1 * angle_internal

    # UGLY
    if joint["name"].startswith("l_shoulder_x"):
        angle_internal = -1 * angle_internal

    angle_internal = (angle_internal / 180 * np.pi)

    return angle_internal


def _convert_angle_limit(angle, joint, **kwargs):
    """Converts the limit angle of the PyPot JSON file to the internal format"""
    angle_pypot = angle

    # No need to take care of orientation
    if joint["orientation"] == "indirect":
        angle_pypot = 1 * angle_pypot

    # angle_pypot = angle_pypot + offset

    return angle_pypot * np.pi / 180
