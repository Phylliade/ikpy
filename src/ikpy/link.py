"""
.. module:: link

Deprecated since IKPy 5.0, removed in IKPy 6.0: use :mod:`ikpy.joint`.

The elements of a chain are now called joints. This module only keeps the former names working, with a
DeprecationWarning:

* ``URDFLink(...)`` returns ``Joint(...)``, with the same arguments
* ``DHLink(...)`` returns ``Joint.from_dh(...)``, with the same arguments
* ``OriginLink()`` returns ``Joint.origin()``
* ``Link`` is :class:`ikpy.joint.BaseJoint`

URDFLink, DHLink and OriginLink are functions returning a :class:`ikpy.joint.Joint`, no longer classes: an
``isinstance`` check against them does not work anymore, check against :class:`ikpy.joint.Joint` instead.
"""

import warnings

from ikpy.joint import BaseJoint, Joint

__all__ = ["Joint", "BaseJoint"]


def _warn(old, new):
    warnings.warn(f"ikpy.link.{old} is deprecated since IKPy 5.0 and will be removed in IKPy 6.0: use {new} instead",
                  DeprecationWarning, stacklevel=3)


def _urdf_link(*args, **kwargs):
    """Deprecated: use :class:`ikpy.joint.Joint`, with the same arguments"""
    return Joint(*args, **kwargs)


def _dh_link(name=None, d=0, a=0, alpha=0, theta=0, bounds=None, use_symbolic_matrix=True, length=0, convention="classic"):
    """Deprecated: use :meth:`ikpy.joint.Joint.from_dh`, with the same arguments"""
    return Joint.from_dh(name=name, d=d, a=a, alpha=alpha, theta=theta, bounds=bounds, use_symbolic_matrix=use_symbolic_matrix,
                         length=length, convention=convention)


def _origin_link():
    """Deprecated: use :meth:`ikpy.joint.Joint.origin`"""
    return Joint.origin()


_urdf_link.__name__ = _urdf_link.__qualname__ = "URDFLink"
_dh_link.__name__ = _dh_link.__qualname__ = "DHLink"
_origin_link.__name__ = _origin_link.__qualname__ = "OriginLink"

# Former name: (object, replacement named in the warning)
_DEPRECATED = {
    "URDFLink": (_urdf_link, "ikpy.joint.Joint"),
    "DHLink": (_dh_link, "ikpy.joint.Joint.from_dh"),
    "OriginLink": (_origin_link, "ikpy.joint.Joint.origin"),
    "Link": (BaseJoint, "ikpy.joint.BaseJoint"),
}


def __getattr__(name):
    if name in _DEPRECATED:
        value, replacement = _DEPRECATED[name]
        _warn(name, replacement)
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_DEPRECATED))
