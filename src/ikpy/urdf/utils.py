"""Inspection of a URDF file: its tree of links and joints, drawn with Graphviz"""
from ikpy.urdf import URDF

LINK_COLOR = "blue"
JOINT_COLOR = "green"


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
    # Imported here: Graphviz is only needed to draw the tree, it is an optional dependency (the "plot" extra)
    from graphviz import Digraph

    # The same parsing and the same index of the tree as the URDF parser of the chains
    links, _, _, children_of = URDF._urdf_tree(URDF._parse_urdf(urdf_path))
    if root_element not in links:
        raise ValueError(f"{root_element} not found in the URDF")
    urdf_tree = URDFTree(root_element)

    dot = Digraph(name="robot")
    dot.node("link_" + root_element, label=root_element, shape="box", color=LINK_COLOR, fillcolor="lightgrey", style="filled")

    # Depth first, each joint followed by its child link and the subtree of that link, in the order of the file.
    # The nodes are prefixed with their kind: a joint and a link often share a name
    stack = [(root_element, urdf_tree, iter(children_of[("link", root_element)]))]
    while stack:
        link_name, tree_node, joints = stack[-1]
        joint = next(joints, None)
        if joint is None:
            stack.pop()
            continue
        joint_id = "joint_" + joint[1]
        dot.node(joint_id, label=joint[1], color=JOINT_COLOR, fillcolor="lightgrey", style="filled")
        dot.edge("link_" + link_name, joint_id)

        child_name = children_of[joint][0][1]
        child_node = URDFTree(name=child_name)
        tree_node.children_links[child_name] = child_node
        child_id = "link_" + child_name
        dot.node(child_id, label=child_name, shape="box", color=LINK_COLOR, fillcolor="lightgrey", style="filled")
        dot.edge(joint_id, child_id)
        stack.append((child_name, child_node, iter(children_of.get(("link", child_name), []))))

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
