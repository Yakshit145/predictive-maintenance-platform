"""CLI entrypoint for the standalone Virtual Sensor Simulator service.

Example (PowerShell):
    .\\.venv\\Scripts\\python.exe -m simulator.app.main
"""

from __future__ import annotations

import asyncio
import logging
import signal
import sys

from simulator.app.api_client import SimulatorApiClient
from simulator.app.config import get_simulator_settings
from simulator.app.dataset_reader import DatasetReaderError, load_trajectory_dataset
from simulator.app.logging_config import configure_simulator_logging
from simulator.app.worker import SimulatorWorker

logger = logging.getLogger(__name__)


async def _run_service() -> int:
    settings = get_simulator_settings()
    configure_simulator_logging(settings.sim_log_level)

    try:
        dataset = load_trajectory_dataset(
            csv_path=settings.sim_dataset_path,
            expected_subset=settings.sim_subset,
        )
    except DatasetReaderError as exc:
        logger.error("Failed to load simulator dataset: %s", exc)
        return 1

    logger.info(
        "Loaded %s trajectory dataset: %d engines, %d rows from %s",
        dataset.subset,
        dataset.engine_count,
        dataset.row_count,
        settings.sim_dataset_path,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    def _request_stop() -> None:
        logger.info("Shutdown signal received", extra={"event": "shutdown_signal"})
        stop_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:
            # Windows event loops fall back to signal.signal
            signal.signal(sig, lambda _s, _f: loop.call_soon_threadsafe(_request_stop))

    api_client = SimulatorApiClient(
        base_url=settings.backend_api_url,
        timeout_seconds=settings.sim_request_timeout_s,
        max_retries=settings.sim_max_retries,
        backoff_base_s=settings.sim_backoff_base_s,
        backoff_max_s=settings.sim_backoff_max_s,
        api_key=settings.sim_api_key,
    )
    worker = SimulatorWorker(settings=settings, dataset=dataset, api_client=api_client)
    try:
        await worker.run(stop_event)
    finally:
        await api_client.aclose()
    return 0


def main() -> int:
    try:
        return asyncio.run(_run_service())
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
