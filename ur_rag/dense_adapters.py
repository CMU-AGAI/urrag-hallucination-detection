"""
Compatibility shim.

Historically this project imported from `ur_rag.dense_adapters`.
The implementation now lives in `dense_adapter.py`. Keep this module to
avoid breaking older import paths.
"""

from .dense_adapter import *  # noqa: F401,F403
