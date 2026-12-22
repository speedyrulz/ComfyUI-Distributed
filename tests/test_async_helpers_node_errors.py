"""queue_prompt_payload reports ComfyUI's per-node errors for prompts it still queues.

ComfyUI's /prompt returns ``node_errors`` (valid[3]) with a queued prompt when
some output branches failed validation; the distributed queue must not
replace them with ``{}``.
"""
import unittest

import test_async_helpers as helpers_tests


class QueuedPromptNodeErrorsTests(unittest.IsolatedAsyncioTestCase):
    async def test_partial_validation_errors_are_returned_with_the_queued_prompt(self):
        module, prompt_server = helpers_tests._load_async_helpers_module()
        node_errors = {
            "7": {
                "errors": [{"type": "value_not_in_list", "message": "Value not in list",
                            "details": "ckpt_name: 'missing.safetensors'", "extra_info": {}}],
                "dependent_outputs": ["8"],
                "class_type": "CheckpointLoaderSimple",
            }
        }

        async def partially_valid(prompt_id, prompt, partial_execution_targets):
            return (True, None, ["9"], node_errors)

        module.execution.validate_prompt = partially_valid
        result = await module.queue_prompt_payload(
            {"9": {"class_type": "SaveImage", "inputs": {}}}, None, "client",
            include_queue_metadata=True,
        )

        self.assertEqual(result["node_errors"], node_errors)
        self.assertEqual(len(prompt_server.prompt_queue.items), 1)

    async def test_clean_validation_still_reports_no_node_errors(self):
        module, _prompt_server = helpers_tests._load_async_helpers_module()
        result = await module.queue_prompt_payload(
            {"9": {"class_type": "SaveImage", "inputs": {}}}, None, "client",
            include_queue_metadata=True,
        )
        self.assertEqual(result["node_errors"], {})


if __name__ == "__main__":
    unittest.main()
