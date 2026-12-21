"""Let the real-ComfyUI helpers read results from old and new PromptExecutors.

ComfyUI used to keep a prompt's results on the PromptExecutor itself
(``success``, ``status_messages``, ``history_result``). Since prompts can be
in flight together, ``execute_async`` returns a ``PromptRun`` that holds them
instead. ``results(executor)`` wraps either kind so the helpers read
``executor.success`` and friends the same way on both.
"""
import asyncio

_RESULT_FIELDS = ('success', 'status_messages', 'history_result')


class _Results:
    def __init__(self, executor):
        self._executor = executor
        self._run = None

    async def execute_async(self, *args, **kwargs):
        self._run = await self._executor.execute_async(*args, **kwargs)
        return self._run

    def execute(self, *args, **kwargs):
        # Mirrors PromptExecutor.execute, which runs execute_async on a new loop.
        import torch
        with torch.inference_mode():
            return asyncio.run(self.execute_async(*args, **kwargs))

    def __getattr__(self, name):
        if name in _RESULT_FIELDS and self._run is not None:
            return getattr(self._run, name)
        return getattr(self._executor, name)


def results(executor):
    return _Results(executor)
