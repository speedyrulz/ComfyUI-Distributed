"""Worker side routes for models a master sends; the rules are in orchestration/model_receiver.py."""
import json
import logging

from aiohttp import web
import server

from ..utils import model_transfer as mt
from .orchestration import model_receiver as receiver
from .request_guard import same_origin_only

routes = server.PromptServer.instance.routes


@routes.post(mt.HELLO_PATH)
@same_origin_only
async def model_hello_endpoint(request):
    # One answer for every reason, so that a stranger learns only on or off.
    length, answer = request.content_length, None
    if length is not None and length <= mt.MAX_HELLO_BYTES:
        try:
            answer = receiver.hello(receiver.load_object(await receiver.read_exactly(request.content, length)))
        except Exception:  # above all a broken connection: a stranger must not be able to fill the log
            logging.debug("[Distributed] A model hello failed", exc_info=True)
    if answer is None:
        return web.json_response({"code": "not_accepting"}, status=403)
    return web.json_response(answer)


@routes.post(mt.RECEIVE_PATH)
@same_origin_only
async def model_receive_endpoint(request):
    known = receiver.authenticate(request.headers, request.content_length)
    body = await receiver.read_body(*known, request.content) if known else None
    if body is None:
        return web.json_response({"code": "refused"}, status=403)
    session, meta = known
    payload = json.dumps(await receiver.answer(session, meta, body)).encode()
    return web.Response(body=payload, content_type="application/json",
                        headers={mt.SIGNATURE_HEADER: mt.sign_answer(session.key, meta["seq"], payload)})
