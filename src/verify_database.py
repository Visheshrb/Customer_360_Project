from sqlalchemy import text
from db_connection import engine

query = text("""
    SELECT
        table_name,
        (xpath('/row/count/text()', query_to_xml(
            format('SELECT COUNT(*) AS count FROM ecommerce.%I', table_name),
            false, true, ''
        )))[1]::text::bigint AS row_count
    FROM information_schema.tables
    WHERE table_schema = 'ecommerce'
      AND table_type = 'BASE TABLE'
    ORDER BY table_name;
""")

with engine.connect() as connection:
    results = connection.execute(query).fetchall()

    print("\nCUSTOMER 360 DATABASE VALIDATION")
    print("-" * 45)

    for table_name, row_count in results:
        print(f"{table_name:<25} {row_count:>10,}")

    print("-" * 45)
    print(f"Total tables: {len(results)}")