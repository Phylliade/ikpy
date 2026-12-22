"""
Selection of a kinematic chain inside a tree: the common vocabulary of the URDF, MJCF and BVH parsers.

A robot description is a tree. A chain is the path from a ``base`` element to a ``tip`` element, and in a tree
that path is unique, so the two names are all it takes to select it. ``tip_offset`` adds a fixed translation at
the end of the chain, in the frame of its last joint.

The former way of selecting a chain, ``base_elements`` (an ordered list of names, completed by following the
first child of each element) with ``base_element_type`` and ``last_link_vector``, was removed in IKPy 5.0. Only the
JSON files of format v1 still store it; :meth:`ikpy.chain.Chain.from_json_file` translates them into a base and a tip.
"""


def path_between(parent_of, base, tip, display=str):
    """Return the nodes from base to tip, both included, in a tree given as a child -> parent mapping

    Raises a ValueError if tip is not below base. `display` turns a node into the name shown in that error.
    """
    path = [tip]
    while path[-1] != base:
        parent = parent_of.get(path[-1])
        if parent is None:
            raise ValueError(f"'{display(tip)}' is not below '{display(base)}' in the tree: the chain must go from an element to one of its descendants")
        path.append(parent)
    return path[::-1]


def leaves_below(children_of, base):
    """Return the names of the leaves below a node, in depth-first order, the node itself if it is a leaf"""
    leaves = []
    stack = [base]
    while stack:
        node = stack.pop()
        children = children_of.get(node, [])
        if not children:
            leaves.append(node)
        else:
            stack.extend(reversed(children))
    return leaves


def unique_leaf(children_of, base, kind, display=str):
    """Return the only leaf below a node, or raise a ValueError listing the leaves to choose a tip from"""
    leaves = leaves_below(children_of, base)
    if len(leaves) != 1:
        raise ValueError(f"Several {kind} end the tree below '{display(base)}': {[display(leaf) for leaf in leaves]}. Choose the end of the chain with tip=...")
    return leaves[0]


def unique_root(roots, kind, display=str):
    """Return the only root of a tree, or raise a ValueError listing them to choose a base from"""
    if len(roots) != 1:
        raise ValueError(f"The file has {len(roots)} root {kind}: {[display(root) for root in roots]}. Choose the start of the chain with base=...")
    return roots[0]
