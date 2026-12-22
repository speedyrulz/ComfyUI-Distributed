"""4K 8-bit images across the direct-worker image-list transport (CPU only)."""
import asyncio
import base64
import importlib.util
import json
from pathlib import Path
import sys
import types
from unittest.mock import AsyncMock, Mock, patch

from aiohttp import web
import pytest
import torch

from image_list import runtime as rt
from serverless_bridge import image_codec
from test_image_list_master_runtime import Response, graph

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def image_4k():
    """3840x2160 RGB as LoadImage produces it: 8-bit levels divided by 255."""
    rows = torch.arange(2160, dtype=torch.int16).view(1, 2160, 1, 1)
    cols = torch.arange(3840, dtype=torch.int16).view(1, 1, 3840, 1)
    channels = torch.tensor([0, 85, 170], dtype=torch.int16).view(1, 1, 1, 3)
    return ((rows * 7 + cols * 3 + channels) % 256).to(torch.uint8).to(torch.float32) / 255.0


def run_one_item(image, capability, posted):
    """Send one Start item through the real dispatch path to a worker with these capabilities."""
    from test_image_list_master_runtime import MasterRuntimeTests

    fixture = MasterRuntimeTests()
    fixture.setUp()
    plain_post, plain_get = fixture.post, fixture.get

    def post(url, *, data=None, **kwargs):
        if url.endswith('/distributed/image-list/item'):
            posted.append(json.loads(data)['item']['image'])
        return plain_post(url, data=data, **kwargs)

    def get(url, **kwargs):
        if url.endswith('/distributed/image-list/capabilities'):
            return Response(capability)
        return plain_get(url, **kwargs)

    fixture.post, fixture.get = post, get
    try:
        fixture.workers.append({'id': 'remote', 'type': 'remote'})
        fixture.create(participates=False, count=1)
        fixture.state.items[0]['image'] = image
        return asyncio.run(fixture.rt.run_image_list_job(fixture.context))
    finally:
        # Borrowed IsolatedAsyncioTestCase without a runner: stop its patch directly.
        fixture.modules.stop()


def test_4k_start_image_goes_as_png_to_a_worker_advertising_the_budget(image_4k):
    posted = []
    result = run_one_item(image_4k, {'item_image_formats': ['png'],
                                     'item_decoded_bytes': rt.MAX_DECODED_IMAGE_BYTES}, posted)
    assert [image.get('encoding') for image in posted] == ['image-transfer-v1']
    assert len(base64.b64decode(posted[0]['data'])) <= rt.MAX_PAYLOAD_BYTES
    assert torch.equal(result[0][0].view(torch.int32), image_4k.view(torch.int32))


def test_4k_start_image_to_an_older_worker_keeps_the_50_mib_budget(image_4k):
    posted = []
    with pytest.raises(ValueError, match='3840x2160 is 99532800 bytes, over the 52428800-byte transport limit'):
        run_one_item(image_4k, {'item_image_formats': ['png']}, posted)
    assert posted == []


@pytest.mark.parametrize('advertised,expected', [
    (rt.MAX_DECODED_IMAGE_BYTES, rt.MAX_DECODED_IMAGE_BYTES),
    (rt.MAX_DECODED_IMAGE_BYTES * 4, rt.MAX_DECODED_IMAGE_BYTES),  # never above the master's own budget
    (10 * 1024 * 1024, 10 * 1024 * 1024),                           # a smaller worker budget is honoured
    (None, rt.MAX_PAYLOAD_BYTES),                                   # a worker from before item_decoded_bytes
    (True, rt.MAX_PAYLOAD_BYTES),
    ('268435456', rt.MAX_PAYLOAD_BYTES),
    (268435456.0, rt.MAX_PAYLOAD_BYTES),
    (0, rt.MAX_PAYLOAD_BYTES),
    (-1, rt.MAX_PAYLOAD_BYTES),
])
def test_master_reads_the_worker_decode_budget_from_the_same_probe(advertised, expected):
    payload = {'item_image_formats': ['png']}
    if advertised is not None:
        payload['item_decoded_bytes'] = advertised
    session = Mock()
    session.get = Mock(return_value=Response(payload))
    with patch.dict(sys.modules, {'utils.network': types.SimpleNamespace(build_worker_url=lambda *_a: 'http://w/caps')}):
        assert asyncio.run(rt._worker_item_image_capability(session, {'id': 'w1'})) == ('png', expected)
    session.get.assert_called_once()


def test_4k_png_result_round_trips(image_4k):
    encoded = rt.encode_result({'image': image_4k}, transfer_format='png')
    assert encoded['image']['descriptor']['format'] == 'png'
    decoded = rt.decode_result(json.loads(rt.encode_request_payload(encoded)))
    assert torch.equal(decoded['image'].view(torch.int32), image_4k.view(torch.int32))


def test_4k_exact_result_names_its_size_and_the_png_route():
    with pytest.raises(ValueError, match=r'3840x2160 is 99532800 bytes, over the 52428800-byte transport limit\. '
                                         r'Exact float32 transfer carries about 4\.3 MP RGB; 8-bit Start images '
                                         r'and End transfer_format=png carry about 9\.5 MP'):
        rt.encode_result({'image': torch.empty(1, 2160, 3840, 3, device='meta')}, transfer_format='exact')


def test_4k_rgba_png_result_is_refused_before_copying_the_tensor():
    # 36 B/px decoded is over 256 MiB; a meta tensor fails if anything copies it.
    with pytest.raises(ValueError, match='3840x2160x4 exceeds the 268435456-byte image-list decode limit'):
        rt.encode_result({'image': torch.empty(1, 2160, 3840, 4, device='meta')}, transfer_format='png')


def oversized_png(*_args, **_kwargs):
    return {'format': 'png'}, b'\0' * (rt.MAX_PAYLOAD_BYTES + 1)


def test_start_png_over_the_wire_cap_falls_back_to_float32():
    image = torch.zeros(1, 8, 8, 3)
    with patch.object(image_codec, 'encode_image', side_effect=oversized_png) as encode:
        encoded = rt.encode_item({'image': image, 'index': 0}, 'png', rt.MAX_DECODED_IMAGE_BYTES)
    encode.assert_called_once()
    assert 'encoding' not in encoded['image']
    assert torch.equal(rt.decode_item(encoded)['image'], image)


def test_end_png_over_the_wire_cap_is_refused():
    with patch.object(image_codec, 'encode_image', side_effect=oversized_png):
        with pytest.raises(ValueError, match='52428801 bytes, over the 52428800-byte image-list transport limit'):
            rt.encode_result({'image': torch.zeros(1, 8, 8, 3)}, transfer_format='png')


@pytest.fixture
def routes(monkeypatch):
    name = '_image_list_4k_routes'
    for suffix in ('', '.api', '.image_list'):
        monkeypatch.setitem(sys.modules, name + suffix, types.ModuleType(name + suffix))
    monkeypatch.setitem(sys.modules, name + '.image_list.runtime', rt)
    monkeypatch.setitem(sys.modules, 'server', types.SimpleNamespace(PromptServer=types.SimpleNamespace(
        instance=types.SimpleNamespace(routes=web.RouteTableDef()))))
    spec = importlib.util.spec_from_file_location(name + '.api.image_list_routes', ROOT / 'api/image_list_routes.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = rt.create_master_job('start', 'end', graph(),
                                   [{'image': torch.zeros(1, 2, 2, 3), 'index': 0, 'values': {}}], ['worker'], '')
    rt.register_assignment(context, 0, 'worker', 'token-0')
    try:
        yield module, context
    finally:
        rt.remove_master_job(context)


def post_result(module, monkeypatch, body):
    monkeypatch.setattr(module, '_json_body', AsyncMock(return_value=body))
    response = asyncio.run(module.image_list_result_endpoint(object()))
    return response.status, json.loads(response.text)


def test_capabilities_advertise_the_decode_budget(routes):
    module, _context = routes
    caps = json.loads(asyncio.run(module.image_list_capabilities_endpoint(None)).text)
    assert caps['item_decoded_bytes'] == rt.MAX_DECODED_IMAGE_BYTES == 256 * 1024 * 1024
    assert caps['item_image_formats'] == ['png']
    assert caps['protocol_version'] == 2


@pytest.mark.parametrize('change,message', [
    ({'context_id': 'unknown-context'}, 'Unknown or expired image-list context'),
    ({'token': 'wrong-token'}, 'token does not match an assigned item'),
    ({'item_index': 1}, 'token does not match an assigned item'),
    ('duplicate', 'Duplicate image-list result for item 0'),
])
def test_result_route_checks_the_assignment_before_decoding(routes, monkeypatch, change, message):
    module, context = routes
    body = {'context_id': context, 'token': 'token-0', 'item_index': 0, 'result': {'image': None}}
    if change == 'duplicate':
        rt.set_master_result(context, 0, 'token-0', {'image': torch.zeros(1, 2, 2, 3)})
    else:
        body.update(change)
    decode = Mock(side_effect=AssertionError('decoded before the assignment check'))
    monkeypatch.setattr(module, 'decode_result', decode)
    status, payload = post_result(module, monkeypatch, body)
    assert (status, payload) == (400, {'error': payload['error']})
    assert message in payload['error']
    decode.assert_not_called()


def test_result_route_decodes_an_assigned_result(routes, monkeypatch):
    module, context = routes
    image = torch.zeros(1, 2, 2, 3)
    decode = Mock(return_value={'image': image, 'mask': None, 'text': None})
    monkeypatch.setattr(module, 'decode_result', decode)
    status, _payload = post_result(module, monkeypatch, {'context_id': context, 'token': 'token-0',
                                                         'item_index': 0, 'result': {'wire': 1}})
    assert status == 200
    decode.assert_called_once_with({'wire': 1}, body_bounded=True)
    assert rt.get_master_job(context).results[0]['image'] is image
