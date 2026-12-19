"""Pretend a shop sent one new delivered order into PostgreSQL.

The demo inserts a clearly marked fake order, refreshes Customer 360, prints
the new customer's segment and score, then removes the fake rows and restores
the original snapshot. Use --keep only when you want to inspect the new buyer
in the API or Power BI before cleaning up.
"""

from __future__ import annotations

import argparse

from sqlalchemy import text

from integration.build_customer360 import run_refresh
from ml.preprocessing import get_db_engine

SIM_PREFIX = "simlive"
CUSTOMER_ID = "simlive000000000000000000000001"
CUSTOMER_UNIQUE_ID = "simlive000000000000000000000002"
ORDER_ID = "simlive000000000000000000000003"
ORDER_PRICE = 250.00
ORDER_FREIGHT = 15.00
PURCHASE_AT = "2018-08-29 16:00:00"


def source_counts() -> dict[str, int]:
    with get_db_engine().connect() as connection:
        return dict(
            connection.execute(
                text("""
                    SELECT
                      (SELECT count(*) FROM ecommerce.customers) AS customers,
                      (SELECT count(*) FROM ecommerce.orders) AS orders,
                      (SELECT count(*) FROM ecommerce.order_items) AS items,
                      (SELECT count(*) FROM ecommerce.payments) AS payments,
                      (SELECT count(*) FROM ecommerce.customer360_profiles) AS profiles,
                      (SELECT count(*) FROM ecommerce.customer360_predictions) AS predictions
                """)
            ).mappings().one()
        )


def simulated_row_counts() -> dict[str, int]:
    with get_db_engine().connect() as connection:
        return dict(
            connection.execute(
                text("""
                    SELECT
                      (SELECT count(*) FROM ecommerce.customers
                         WHERE customer_id LIKE :prefix) AS customers,
                      (SELECT count(*) FROM ecommerce.orders
                         WHERE order_id LIKE :prefix) AS orders,
                      (SELECT count(*) FROM ecommerce.order_items
                         WHERE order_id LIKE :prefix) AS items,
                      (SELECT count(*) FROM ecommerce.payments
                         WHERE order_id LIKE :prefix) AS payments
                """),
                {"prefix": f"{SIM_PREFIX}%"},
            ).mappings().one()
        )


def insert_incoming_order() -> None:
    """Add one new delivered buyer, as if the shop had just received the order."""
    if any(simulated_row_counts().values()):
        raise RuntimeError("A simulated order is already in PostgreSQL. Run --cleanup first.")

    with get_db_engine().begin() as connection:
        item = connection.execute(
            text("""
                SELECT product_id, seller_id
                FROM ecommerce.order_items
                WHERE product_id IS NOT NULL AND seller_id IS NOT NULL
                LIMIT 1
            """)
        ).mappings().one()
        connection.execute(
            text("""
                INSERT INTO ecommerce.customers (
                    customer_id, customer_unique_id, customer_zip_code_prefix,
                    customer_city, customer_state
                ) VALUES (
                    :customer_id, :customer_unique_id, 1310, 'sao paulo', 'SP'
                )
            """),
            {"customer_id": CUSTOMER_ID, "customer_unique_id": CUSTOMER_UNIQUE_ID},
        )
        connection.execute(
            text("""
                INSERT INTO ecommerce.orders (
                    order_id, customer_id, order_status, order_purchase_timestamp,
                    order_approved_at, order_delivered_carrier_date,
                    order_delivered_customer_date, order_estimated_delivery_date
                ) VALUES (
                    :order_id, :customer_id, 'delivered', :purchase_at,
                    TIMESTAMP '2018-08-29 16:10:00', TIMESTAMP '2018-08-30 10:00:00',
                    TIMESTAMP '2018-09-02 12:00:00', TIMESTAMP '2018-09-08 00:00:00'
                )
            """),
            {
                "order_id": ORDER_ID,
                "customer_id": CUSTOMER_ID,
                "purchase_at": PURCHASE_AT,
            },
        )
        connection.execute(
            text("""
                INSERT INTO ecommerce.order_items (
                    order_id, order_item_id, product_id, seller_id,
                    shipping_limit_date, price, freight_value
                ) VALUES (
                    :order_id, 1, :product_id, :seller_id,
                    TIMESTAMP '2018-08-31 16:00:00', :price, :freight
                )
            """),
            {
                "order_id": ORDER_ID,
                "product_id": item["product_id"],
                "seller_id": item["seller_id"],
                "price": ORDER_PRICE,
                "freight": ORDER_FREIGHT,
            },
        )
        connection.execute(
            text("""
                INSERT INTO ecommerce.payments (
                    order_id, payment_sequential, payment_type,
                    payment_installments, payment_value
                ) VALUES (
                    :order_id, 1, 'credit_card', 1, :payment_value
                )
            """),
            {"order_id": ORDER_ID, "payment_value": ORDER_PRICE + ORDER_FREIGHT},
        )


def remove_incoming_order() -> dict[str, int]:
    """Delete only the simulated rows. Real Olist orders stay untouched."""
    with get_db_engine().begin() as connection:
        deleted = {
            "payments": connection.execute(
                text("DELETE FROM ecommerce.payments WHERE order_id LIKE :prefix"),
                {"prefix": f"{SIM_PREFIX}%"},
            ).rowcount,
            "items": connection.execute(
                text("DELETE FROM ecommerce.order_items WHERE order_id LIKE :prefix"),
                {"prefix": f"{SIM_PREFIX}%"},
            ).rowcount,
            "orders": connection.execute(
                text("DELETE FROM ecommerce.orders WHERE order_id LIKE :prefix"),
                {"prefix": f"{SIM_PREFIX}%"},
            ).rowcount,
            "customers": connection.execute(
                text("DELETE FROM ecommerce.customers WHERE customer_id LIKE :prefix"),
                {"prefix": f"{SIM_PREFIX}%"},
            ).rowcount,
        }
    return deleted


def read_simulated_customer() -> dict | None:
    with get_db_engine().connect() as connection:
        row = connection.execute(
            text("""
                SELECT p.customer_unique_id, p.customer_city, p.customer_state,
                       p.customer_segment, p.recency_days, p.frequency AS orders,
                       round(p.monetary::numeric, 2) AS spending_brl,
                       r.repeat_purchase_probability, r.repeat_purchase_prediction
                FROM ecommerce.customer360_profiles p
                JOIN ecommerce.customer360_predictions r USING (customer_unique_id)
                WHERE p.customer_unique_id = :customer_id
            """),
            {"customer_id": CUSTOMER_UNIQUE_ID},
        ).mappings().one_or_none()
    return dict(row) if row is not None else None


def refresh_customer360() -> dict[str, int]:
    counts, _monitoring = run_refresh()
    return counts


def run_demo(*, keep: bool = False) -> dict:
    before = source_counts()
    print("Before simulation:", before)
    insert_incoming_order()
    print("Inserted one simulated delivered order for", CUSTOMER_UNIQUE_ID)
    published = False
    try:
        counts = refresh_customer360()
        customer = read_simulated_customer()
        if customer is None:
            raise RuntimeError("Refresh finished, but the simulated customer was not published.")
        print("After refresh:", counts)
        print("Simulated customer:", customer)
        published = True
        result = {"before": before, "after": counts, "customer": customer, "kept": keep}
        if keep:
            print("Kept the simulated order. Run with --cleanup when you are done.")
            return result
        return result
    finally:
        if not keep:
            deleted = remove_incoming_order()
            restored = refresh_customer360()
            print("Removed simulated rows:", deleted)
            print("Restored snapshot:", restored)
            leftover = simulated_row_counts()
            if any(leftover.values()):
                raise RuntimeError(f"Cleanup left simulated rows behind: {leftover}")
            after = source_counts()
            if published and (
                after["profiles"] != before["profiles"] or after["customers"] != before["customers"]
            ):
                raise RuntimeError(f"Snapshot was not restored. Before {before}, after {after}.")


def cleanup() -> None:
    deleted = remove_incoming_order()
    restored = refresh_customer360()
    print("Removed simulated rows:", deleted)
    print("Restored snapshot:", restored)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate one incoming delivered order.")
    parser.add_argument(
        "--keep",
        action="store_true",
        help="Leave the simulated order in PostgreSQL after scoring it.",
    )
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Remove a kept simulated order and restore the original snapshot.",
    )
    args = parser.parse_args()
    if args.keep and args.cleanup:
        raise SystemExit("Use either --keep or --cleanup, not both.")
    if args.cleanup:
        cleanup()
        return
    run_demo(keep=args.keep)


if __name__ == "__main__":
    main()
