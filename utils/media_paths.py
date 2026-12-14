import os


OUTSIDE_ROOTS_MESSAGE = "Path is outside ComfyUI's input, output and temp folders"


def resolve_media_path(name):
    """Resolve a media name inside ComfyUI's input, output or temp folder.

    ``folder_paths.get_annotated_filepath`` only joins paths, so a name such as
    ``../../secret.png`` or an absolute path would otherwise reach any file on
    the machine. Apply the same containment check as ComfyUI's ``/view``.
    Newer ComfyUI (0.45+) runs its own check there and raises ValueError;
    both refusals are reported as PermissionError.
    """
    import folder_paths

    try:
        # realpath follows symlinks, so a link inside input/ that points
        # outside the roots is refused; the resolved path is what callers open.
        full_path = os.path.realpath(folder_paths.get_annotated_filepath(name))
    except ValueError:
        raise PermissionError(OUTSIDE_ROOTS_MESSAGE) from None
    roots = (
        folder_paths.get_input_directory(),
        folder_paths.get_output_directory(),
        folder_paths.get_temp_directory(),
    )
    for root in roots:
        root = os.path.realpath(root)
        try:
            if os.path.commonpath((root, full_path)) == root:
                return full_path
        except ValueError:
            continue  # Different drive on Windows.
    raise PermissionError(OUTSIDE_ROOTS_MESSAGE)
