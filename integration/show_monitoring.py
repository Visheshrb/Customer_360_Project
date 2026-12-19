"""Print the latest Customer 360 monitoring snapshot from PostgreSQL."""

from integration.build_customer360 import print_monitoring, read_latest_monitoring, read_monitoring_history
from ml.preprocessing import POSTGRES_SCHEMA


def main() -> None:
    snapshot = read_latest_monitoring()
    if snapshot is None:
        raise SystemExit(
            "No monitoring snapshot yet. Run: python -m integration.build_customer360"
        )
    print(f"Latest snapshot in {POSTGRES_SCHEMA}.customer360_monitoring")
    print_monitoring(snapshot)
    history = read_monitoring_history(limit=5)
    print("Recent runs:")
    for row in history:
        print(
            f"  {row['checked_at']}  {row['status']}  "
            f"alerts={row['alert_count']}  customers={row['customers']}"
        )


if __name__ == "__main__":
    main()
