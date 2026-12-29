"""Initialize routes, distributed state and the existing worker lifecycle."""
import atexit
import os

import server

from ..utils.config import CONFIG_FILE, ensure_config_exists
from ..utils.logging import debug_log
from ..workers.startup import delayed_auto_launch, register_async_signals, sync_cleanup
from ..upscale.job_store import ensure_tile_jobs_initialized

_initialized = False


def initialize():
    """Called by ComfyExtension.on_load; initialize once per loaded package."""
    global _initialized
    if _initialized:
        return

    ensure_config_exists()
    from .. import api  # noqa: F401 - registers the existing @routes.* handlers
    from ..api.queue_orchestration import ensure_distributed_state

    ensure_distributed_state(server.PromptServer.instance)
    ensure_tile_jobs_initialized()
    # Other node packs ask which workers are enabled without importing this one.
    from ..api.participants import distributed_participants
    server.PromptServer.instance.distributed_participants = distributed_participants
    from ..image_list import runtime as image_list_runtime
    from ..image_list.lifecycle import install_lifecycle
    install_lifecycle(server.PromptServer.instance, image_list_runtime)
    from ..api.orchestration.collector_queues import install_collector_queue_sweeper
    install_collector_queue_sweeper(server.PromptServer.instance)
    from ..workers.error_reporter import install_worker_error_reporter
    install_worker_error_reporter(server.PromptServer.instance)
    from ..api.orchestration.model_receiver import start_receiving
    start_receiving()

    if not os.environ.get('COMFYUI_IS_WORKER'):
        atexit.register(sync_cleanup)
        delayed_auto_launch()
        register_async_signals()

    _initialized = True
    debug_log('Loaded Distributed nodes.')
    debug_log(f'Config file: {CONFIG_FILE}')
