import json

from ..utils.result_images import MAX_RESULT_PIXELS, open_result_png


def _parse_tiles_from_form(data):
    """Parse tiles submitted via multipart/form-data into a list of tile dicts."""
    try:
        padding = int(data.get('padding', 0)) if data.get('padding') is not None else 0
    except Exception:
        padding = 0

    meta_raw = data.get('tiles_metadata')
    if meta_raw is None:
        raise ValueError("Missing tiles_metadata")

    try:
        metadata = json.loads(meta_raw)
    except Exception as e:
        raise ValueError(f"Invalid tiles_metadata JSON: {e}")

    if not isinstance(metadata, list):
        raise ValueError("tiles_metadata must be a list")

    tiles = []
    pixels_left = MAX_RESULT_PIXELS  # for all tiles of the request together
    for i, meta in enumerate(metadata):
        file_field = data.get(f'tile_{i}')
        if file_field is None or not hasattr(file_field, 'file'):
            raise ValueError(f"Missing tile data for index {i}")

        raw = file_field.file.read()
        try:
            with open_result_png(raw, pixels_left) as opened:
                img = opened.convert("RGB")
            pixels_left -= img.width * img.height
        except Exception as e:
            raise ValueError(f"Invalid image data for tile {i}: {e}")

        try:
            tile_info = {
                'image': img,
                'tile_idx': int(meta.get('tile_idx', i)),
                'x': int(meta.get('x', 0)),
                'y': int(meta.get('y', 0)),
                'extracted_width': int(meta.get('extracted_width', img.width)),
                'extracted_height': int(meta.get('extracted_height', img.height)),
                'padding': int(padding),
            }
        except Exception as e:
            raise ValueError(f"Invalid metadata values for tile {i}: {e}")

        if 'batch_idx' in meta:
            try:
                tile_info['batch_idx'] = int(meta['batch_idx'])
            except Exception:
                pass
        if 'global_idx' in meta:
            try:
                tile_info['global_idx'] = int(meta['global_idx'])
            except Exception:
                pass

        tiles.append(tile_info)

    return tiles
