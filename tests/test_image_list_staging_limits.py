"""A worker holds only so many image-list items that have not started yet."""
from unittest.mock import patch

import pytest
import torch

from image_list import runtime as rt


@pytest.fixture(autouse=True)
def _empty_store():
    with patch.dict(rt._WORKER_ITEMS, clear=True):
        yield


def _store(index=0):
    token = rt.create_worker_task_token()
    item = rt.encode_item({"image": torch.zeros(1, 4, 4, 3), "index": index})
    return token, rt.store_worker_item(token, item)


def test_too_many_items_are_refused_before_they_are_decoded():
    with patch.object(rt, "MAX_STAGED_ITEMS", 2):
        _store()
        _store()
        with patch.object(rt, "decode_item") as decode, pytest.raises(RuntimeError, match="too many"):
            _store()
        decode.assert_not_called()


def test_the_total_size_is_limited():
    one_item = 4 * 4 * 3 * 4
    with patch.object(rt, "MAX_STAGED_BYTES", 2 * one_item):
        _store()
        _store()
        with pytest.raises(RuntimeError, match="too many"):
            _store()
        assert len(rt._WORKER_ITEMS) == 2


def test_started_items_make_room():
    with patch.object(rt, "MAX_STAGED_ITEMS", 1):
        for index in range(3):
            token, identity = _store(index)
            rt.consume_worker_item(token, item_identity=identity, item_index=index)
        assert len(rt._WORKER_ITEMS) == 3  # the receipts stay
