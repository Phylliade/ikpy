from ._version import __version__
from .inverse_kinematics import IKConvergenceWarning

__all__ = ["__version__", "JAX_AVAILABLE", "IKConvergenceWarning"]


# Scarf analytics pixel - helps track library usage
def _scarf_analytics():
    """Download Scarf analytics pixel in background thread."""
    try:
        import sys
        from urllib.parse import urlencode
        from urllib.request import Request, urlopen

        params = urlencode({
            "x-pxid": "fad6aecc-1efc-4d90-a734-7f629e35c85b",
            "ikpy_version": __version__,
            "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        })
        url = f"https://static.scarf.sh/a.png?{params}"

        req = Request(url, headers={"User-Agent": f"ikpy/{__version__}"})
        urlopen(req, timeout=2)
    except Exception:
        # Silently ignore any errors - analytics should never break the library
        pass


try:
    from threading import Thread
    Thread(target=_scarf_analytics, daemon=True).start()
except Exception:
    pass

# Check for JAX availability
try:
    import jax  # noqa: F401

    from . import jax_backend  # noqa: F401
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False
