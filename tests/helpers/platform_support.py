"""What the computer running the tests can do."""
import os
import unittest


def symlink_or_skip(target, link, target_is_directory=False):
    """Make a symbolic link, or skip the test where Windows does not let this user make one."""
    try:
        # Windows has two kinds of links, and one of the wrong kind cannot be followed.
        os.symlink(target, link, target_is_directory=target_is_directory or os.path.isdir(target))
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:  # ERROR_PRIVILEGE_NOT_HELD
            raise
        raise unittest.SkipTest("Windows needs Developer Mode or administrator rights for symbolic links") from None
