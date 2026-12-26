"""Export everything in the repo for import from other libraries."""

from pettingzoo import make as make

import momaland.envs
import momaland.learning
import momaland.utils


__version__ = "0.3.0"

try:
    import sys as _sys

    from farama_notifications import notifications as _notifications

    _notice = _notifications.get("momaland", {}).get(__version__)
    if _notice:
        print(_notice, file=_sys.stderr)
except Exception:  # nosec
    # Notifications must never prevent the package from importing.
    pass
