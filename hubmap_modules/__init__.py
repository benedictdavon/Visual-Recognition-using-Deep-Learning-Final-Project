"""Compatibility alias for the official Kaggle inference configs.

The copied final configs import ``hubmap_modules``.  In this local repo the
same custom registries live under ``custom_modules``.
"""

from custom_modules import *  # noqa: F401,F403

