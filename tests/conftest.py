# This conftest.py marks the tests/ directory as the pytest collection root,
# preventing pytest from traversing into the parent package's __init__.py.

# Some tests install a stand-in for aiohttp when it is not loaded yet, which
# would then be used by every later test. Load the real one first.
import aiohttp  # noqa: F401
