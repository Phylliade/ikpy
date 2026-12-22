from xml.etree import ElementTree

from graphviz import Digraph

LINK_COLOR = "blue"
JOINT_COLOR = "green"


def _index_urdf_tree(root):
    """Index joints by parent link and links by name, preserving document order."""
    joints_by_parent = {}
    for joint in root.findall("joint"):
        parent_name = joint.find("parent").attrib["link"]
        joints_by_parent.setdefault(parent_name, []).append(joint)

    links_by_name = {}
    for link in root.findall("link"):
        links_by_name.setdefault(link.attrib["name"], link)

    return joints_by_parent, links_by_name


class URDFTree:
    """
    Utility class to represent a URDF tree, only used here
    Still very experimental, this class will change in the future
    """
    def __init__(self, name):
        self.name = name
        self.children_links = {}

    def __repr__(self):
        return f"URDF Link: {self.name};\n"


def _create_robot_tree_aux(dot, joints_by_parent, links_by_name, current_link, current_robot_link):
    """

    Parameters
    ----------
    dot: Digraph
    joints_by_parent: dict
    links_by_name: dict
    current_link
    current_robot_link

    Returns
    -------

    """
    for next_joint in joints_by_parent.get(current_link.attrib["name"], []):
        # NOTE: We need to create IDs that are unique to each joint/link and use them as node ids
        # Actually, some joints and links can have the same name, and they would appear as the same node in the final graph

        # Get next joint

        next_joint_id = "joint_" + next_joint.attrib["name"]
        dot.node(next_joint_id, label=next_joint.attrib["name"], color=JOINT_COLOR, fillcolor="lightgrey", style="filled")
        dot.edge("link_" + current_link.attrib["name"], next_joint_id)

        # Get link associated with each joint
        next_link = links_by_name[next_joint.find("child").attrib["link"]]
        next_robot_link = URDFTree(name=next_link.attrib["name"])
        current_robot_link.children_links[next_link.attrib["name"]] = next_robot_link
        next_link_id = "link_" + next_link.attrib["name"]
        dot.node(next_link_id, label=next_link.attrib["name"], shape="box", color=LINK_COLOR, fillcolor="lightgrey", style="filled")
        dot.edge(next_joint_id, next_link_id)

        _create_robot_tree_aux(dot, joints_by_parent, links_by_name, next_link, next_robot_link)


def get_urdf_tree(urdf_path, root_element, out_image_path=None, legend=False):
    """
    Parse an URDF file into a tree of links

    Parameters
    ----------
    urdf_path: str
        Path towards the URDF file
    out_image_path: str
        If set, save the graph as a pdf in `out_image_path`
    root_element: str
        name of the element that will be used as the root of the tree. Common to be "base"

    legend: bool
        Add a legend to the final graph

    Returns
    -------
    dot: graphviz.Digraph
        The rendered plot
    urdf_tree: URDFTree

    """
    tree = ElementTree.parse(urdf_path)
    root = tree.getroot()

    base_link = root.find(f"link[@name='{root_element}']")
    if base_link is None:
        raise ValueError(f"{root_element} not found in the URDF")
    urdf_tree = URDFTree(root_element)

    # Initialize the rec
    dot = Digraph(name="robot")
    dot.node("link_" + root_element, label=root_element, shape="box", color=LINK_COLOR, fillcolor="lightgrey", style="filled")

    # Parse the tree
    joints_by_parent, links_by_name = _index_urdf_tree(root)
    _create_robot_tree_aux(dot, joints_by_parent, links_by_name, base_link, urdf_tree)

    if legend:
        # Add a little legend
        with dot.subgraph(name="cluster_legend") as legend:
            legend.attr(style="filled", fillcolor="grey", rankdir="TB")
            legend.attr(label='legend')
            legend.node("Link", style="filled", color=LINK_COLOR, shape="square", fillcolor="lightgrey", rank="same")
            legend.node("Joint", style="filled", color=JOINT_COLOR, fillcolor="lightgrey", rank="same")

    # Finally render the tree
    if out_image_path is not None:
        dot.render(out_image_path)

    return dot, urdf_tree
