"""Serve the nightly refresh on a local Prefect server, without a cloud account."""

import os

from prefect import flow, get_run_logger
from prefect.schedules import Cron
from prefect.settings import PREFECT_API_URL, temporary_settings
from tzlocal import get_localzone_name

from integration.build_customer360 import (
    FORECAST_TABLE,
    PROFILE_TABLE,
    run_refresh,
)


@flow(name="customer360-refresh", retries=1, retry_delay_seconds=60, persist_result=False)
def refresh_customer360() -> dict[str, int]:
    """Publish one validated snapshot. Only aggregate statistics go to the run log."""
    logger = get_run_logger()
    logger.info("Reading PostgreSQL and scoring delivered customers")
    counts, monitoring = run_refresh()
    logger.info(
        "Published %s customers, %s forecast months",
        counts[PROFILE_TABLE],
        counts[FORECAST_TABLE],
    )
    logger.info(
        "Monitoring status %s with %s alerts; mean repeat score %.3f; flagged share %.1f%%",
        monitoring["status"],
        monitoring["alert_count"],
        monitoring["mean_repeat_score"],
        monitoring["flagged_share"] * 100,
    )
    for alert in monitoring["alerts"]:
        logger.warning(alert["message"])
    return counts


if __name__ == "__main__":
    # Keep the runner and its child processes on the local server.
    os.environ["PREFECT_API_URL"] = "http://127.0.0.1:4200/api"
    with temporary_settings(updates={PREFECT_API_URL: os.environ["PREFECT_API_URL"]}):
        refresh_customer360.serve(
            name="nightly",
            schedule=Cron("0 2 * * *", timezone=get_localzone_name()),
            limit=1,
            pause_on_shutdown=True,
        )
