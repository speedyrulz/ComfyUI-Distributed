"""USDU worker routes answer a non-object or invalid JSON body with 400, not 500."""
import asyncio
import types
import unittest

import test_usdu_routes as usdu_tests

usdu_routes = usdu_tests.usdu_routes


class _InvalidJsonRequest(usdu_tests._FakeRequest):
    async def json(self):
        raise ValueError("Expecting value: line 1 column 1 (char 0)")


class USDUJsonBodyTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        usdu_routes._prompt_server_holder["value"] = types.SimpleNamespace(
            distributed_tile_jobs_lock=asyncio.Lock(),
            distributed_pending_tile_jobs={},
        )
        self.endpoints = {
            "heartbeat": usdu_routes.heartbeat_endpoint,
            "request_image": usdu_routes.request_image_endpoint,
        }

    async def test_non_object_json_is_a_400(self):
        for name, endpoint in self.endpoints.items():
            for body in ([], ["worker", "job"], "text", 7, None):
                with self.subTest(route=name, body=body):
                    response = await endpoint(usdu_tests._FakeRequest(json_payload=body))
                    self.assertEqual(response.status, 400)
                    self.assertIn("json object", response.payload["message"].lower())

    async def test_invalid_json_is_a_400(self):
        for name, endpoint in self.endpoints.items():
            with self.subTest(route=name):
                response = await endpoint(_InvalidJsonRequest())
                self.assertEqual(response.status, 400)
                self.assertIn("invalid json", response.payload["message"].lower())


if __name__ == "__main__":
    unittest.main()
