# Customer 360 Analytics

This project uses historical Brazilian Olist orders to:

- group customers by recency, order count and product spending
- score whether a buyer is likely to place a second order within 180 days of the first delivered purchase
- forecast monthly product revenue in BRL
- publish those results to PostgreSQL, FastAPI and Power BI
- check later refreshes against a saved monitoring baseline

It runs on your computer. No cloud account is required. GitHub stores the code. Pushing to GitHub does not by itself run tests or deploy the API.

## What you get

| Piece | What it does |
|---|---|
| Notebooks | Original analysis: extraction, cleaning, exploration, statistics, repeat-purchase model, revenue forecast |
| PostgreSQL | Source orders plus published Customer 360 tables |
| Refresh | Scores current delivered customers and writes a new snapshot |
| FastAPI | Read-only lookup of customers, scores, forecast and monitoring |
| Dashboard | Four internal pages at `/`, `/ui/customers`, `/ui/forecast` and `/ui/monitoring` |
| Prefect | Optional nightly refresh at 2 AM |
| Power BI | Dashboard over the published PostgreSQL tables |
| Monitoring | Snapshot after each refresh, compared with the first baseline |
| Tests | Local checks for models, refresh, API, simulation and monitoring |

The original snapshot has 93,358 buyers, 96,478 delivered orders and R$13,221,498.11 in product revenue excluding freight. Counts can change after new orders.

## Project layout

```text
api/                 FastAPI app
frontend/            Internal dashboard: overview, customers, forecast, monitoring
data/                Original Olist CSVs and cleaned tables
integration/         Refresh, simulation, Prefect schedule, Power BI prep, monitoring printout
ml/                  Segmentation, repeat purchase, forecast, model loading, monitoring
models/              Saved segmentation and repeat-purchase artifacts
notebooks/           Original analysis notebooks
powerbi/             Power BI report and supporting workbook
reports/             Historical evaluation exports
sql/                 Power BI dashboard table definitions
src/                 Database connection helpers
tests/               Automated checks
```

Do not commit `.env` or `.venv`.

## Requirements

- Windows with PowerShell
- Python 3.14
- Local PostgreSQL
- Optional: Docker Desktop, Power BI Desktop, Prefect in the project `.venv`

The database must already contain the Olist tables in schema `ecommerce`, including:

- `customers`
- `orders`
- `order_items`
- `payments`

Power BI also uses `products`, `reviews`, `sellers` and `category_translation` when those tables are present.

## First-time setup

Open PowerShell in the project root.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Skip environment creation if `.venv` already exists.

Copy `.env.example` to `.env` and fill in your local PostgreSQL values. Never commit `.env`.

```text
DB_HOST=localhost
DB_PORT=5432
DB_NAME=your_database_name
DB_USER=your_database_user
DB_PASSWORD=your_database_password
```

The refresh needs permission to create and update its output tables. For a separate API-only install, use a read-only PostgreSQL account.

Check that PostgreSQL is reachable:

```powershell
.\.venv\Scripts\python.exe src\db_connection.py
.\.venv\Scripts\python.exe src\verify_database.py
```

The pipeline uses trusted local artifacts in `models/segmentation/` and `models/repeat_purchase/`. Historical comparison tests also need `data/processed/` and `reports/`. The notebooks are not required to run the API or refresh.

## Refresh PostgreSQL

```powershell
.\.venv\Scripts\python.exe -m integration.build_customer360
```

The refresh reads a consistent snapshot of the four source tables. It uses `ml/` to calculate recency, order count, product spending, segment and a first-order repeat score. It also compares forecast methods on monthly revenue, then writes a monitoring snapshot.

It validates each delivered customer's ID and the forecast before publishing these outputs in one transaction:

- `ecommerce.customer360_profiles` — one row per buyer with delivered orders
- `ecommerce.customer360_predictions` — one score per buyer, joined by `customer_unique_id`
- `ecommerce.customer360_revenue_forecast` — one row per forecast month
- `ecommerce.customer360_monitoring` — one health snapshot per refresh
- `ecommerce.customer360_monitoring_baseline` — the first snapshot used for later comparisons

Failed writes roll back. New orders must already be in PostgreSQL. The refresh does not collect orders from a shop and does not retrain the customer models.

## Try the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open the [internal dashboard](http://127.0.0.1:8000/). FastAPI serves the pages from `frontend/` and each page calls the JSON endpoints on the same server. The HTML pages and the JSON API use different paths, so `/customers` stays JSON while `/ui/customers` is the customer page. Open [the interactive API](http://127.0.0.1:8000/docs) to try endpoints by hand. Expand an endpoint, click **Try it out**, then **Execute**. Stop the server with `Ctrl+C`.

Dashboard pages:

- [Overview](http://127.0.0.1:8000/) explains the project and shows snapshot totals, segment mix, a short customer sample, and the forecast.
- [Customers](http://127.0.0.1:8000/ui/customers) browses buyers 25 at a time and looks up one `customer_unique_id`.
- [Forecast](http://127.0.0.1:8000/ui/forecast) shows the last observed month and the next three forecast months.
- [Monitoring](http://127.0.0.1:8000/ui/monitoring) shows the latest model-health check and recent refresh history.

- [Health](http://127.0.0.1:8000/health) checks that PostgreSQL can return the published outputs.
- [Summary](http://127.0.0.1:8000/summary) shows customer count, delivered orders, actual repeat buyers and product spending.
- [Two sample customers](http://127.0.0.1:8000/customers?limit=2) shows segments and scores. Copy a `customer_unique_id` into `/customers/{customer_id}` to look up that buyer.
- [Forecast](http://127.0.0.1:8000/forecast) shows the next three months **after the data ends**, not after today's date.
- [Monitoring](http://127.0.0.1:8000/monitoring) shows the latest model-health snapshot and any warnings.
- [Monitoring history](http://127.0.0.1:8000/monitoring/history) shows recent refresh checks.

The API reads the last published results. Requests do not run ML or write to PostgreSQL. It has no sign-in; keep it on localhost.

## Simulate a new incoming order

This pretends a shop received one new delivered order. It writes a marked demo row into PostgreSQL, refreshes Customer 360, prints the new buyer's segment and score, then deletes the demo rows and restores the original snapshot:

```powershell
.\.venv\Scripts\python.exe -m integration.simulate_orders
```

Use `--keep` to leave the demo buyer in place for API or Power BI checks, then `--cleanup` to remove it:

```powershell
.\.venv\Scripts\python.exe -m integration.simulate_orders --keep
.\.venv\Scripts\python.exe -m integration.simulate_orders --cleanup
```

The demo IDs start with `simlive`, so cleanup cannot delete the original Olist orders.

## Optional nightly automation

Open two PowerShell terminals in the project root. In the first, run the local Prefect server:

```powershell
$env:PREFECT_SERVER_ANALYTICS_ENABLED = "false"
.\.venv\Scripts\prefect.exe server start --host 127.0.0.1
```

Once [Prefect](http://127.0.0.1:4200) opens, run this in the second terminal:

```powershell
.\.venv\Scripts\python.exe -m integration.schedule
```

`customer360-refresh / nightly` runs at **2 AM in the computer's time zone**, one run at a time, with one retry after 60 seconds. Use **Deployments** in Prefect to run it immediately or view run history and logs. A run writes to the real output tables and records the monitoring status. Keep the computer awake and both processes running. Stop the runner first with `Ctrl+C` to pause its schedule, then stop the server. This does not install a Windows startup service.

## Power BI

Power BI Desktop is separate. It reads the dashboard tables in PostgreSQL. A new order does not change the report until these steps finish:

```powershell
.\.venv\Scripts\python.exe -m integration.build_customer360
.\.venv\Scripts\python.exe -m integration.prepare_powerbi
```

Then open `powerbi/Customer360.pbix` and click **Refresh**.

The first command updates customer segments, repeat scores, the revenue forecast and monitoring. The second rebuilds the dashboard tables. Model-evaluation tables stay historical results.

## Optional Docker API

Start Docker Desktop. The container uses the existing Windows PostgreSQL server through `host.docker.internal`. The image contains only the API and connection code, not `.env`, data or trained models.

```powershell
docker compose up -d --build --wait
```

Open the [Docker dashboard](http://127.0.0.1:8001/) or [Docker API docs](http://127.0.0.1:8001/docs). The other pages are `/ui/customers`, `/ui/forecast` and `/ui/monitoring` on port 8001. Run `docker compose down` to stop it. You do not need both API servers. Prefect and the ML pipeline run on the host.

If you change `api/main.py` or `frontend/`, rebuild the image before using the Docker API again.

## Monitor the models

A successful refresh only proves the pipeline ran. After each refresh, the project also saves a monitoring snapshot: customer counts, score averages, segment mix, closed-window repeat-purchase metrics, and forecast error once a new month of sales exists. The first snapshot becomes the baseline. Later refreshes warn if those numbers move a lot. Warnings do not block publishing.

```powershell
.\.venv\Scripts\python.exe -m integration.build_customer360
.\.venv\Scripts\python.exe -m integration.show_monitoring
```

You can also view monitoring here:

- Terminal: the refresh prints `Monitoring: ok`, `warning` or `baseline_created`
- API: [Monitoring](http://127.0.0.1:8000/monitoring)
- Prefect: the nightly run log includes the monitoring status and warning messages
- PostgreSQL: query `ecommerce.customer360_monitoring`

`status` meanings:

- `baseline_created` — first snapshot; later runs compare against this
- `ok` — later snapshot stayed close to the baseline
- `warning` — one or more checks moved beyond the saved limits

The original data ends in August 2018, so forecast error stays empty until a later month of actual sales arrives. Repeat-purchase ROC-AUC uses buyers whose 180-day window has already closed.

## GitHub checks

The repository is [Customer_360_Project](https://github.com/Visheshrb/Customer_360_Project).
Pushing code does not deploy the API. GitHub Actions runs the model tests that
do not need your local PostgreSQL.

After a push to `main`, open the [Actions tab](https://github.com/Visheshrb/Customer_360_Project/actions).
A green check means those tests passed. A red X means open the failed run and
read the log.

If the Actions tab says workflows are disabled, open **Settings → Actions →
General** and choose **Allow all actions**, then rerun the workflow.

The full local suite, including API, live PostgreSQL, and order simulation,
still runs on your computer:

## Check the results

Run the initial refresh first, then:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/ -q
```

Tests include live PostgreSQL checks, API responses, a simulated new customer, monitoring and a failed write. The write test requires permission to create a temporary test schema and rolls the transaction back. It does not edit the source or published customer data.

To run just the in-memory order simulation:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_refresh.py::test_new_buyer_and_new_month -v
```

## Model notes

The saved classifier estimates a repeat **within 180 days of the first delivered purchase**, not from today. Its historical ROC-AUC was 0.572 and average precision 0.046. Treat the output as an experimental ranking score, not a calibrated purchase chance.

The original forecast covers September to November 2018. Pipeline tests verify behavior. Monitoring checks whether later snapshots still look like the baseline. Neither step retrains the customer models.

## Suggested local run order

1. Create `.venv` and `.env`.
2. Confirm PostgreSQL with `src\verify_database.py`.
3. Run `python -m integration.build_customer360`.
4. Start the API and open `/`, `/ui/customers`, `/ui/forecast`, `/ui/monitoring`, and `/docs`.
5. Optionally simulate an order, start Prefect, or refresh Power BI.
6. Run `pytest tests/ -q`.
