const money = new Intl.NumberFormat("pt-BR", { style: "currency", currency: "BRL" });
const number = new Intl.NumberFormat("en-US");
const percent = (value) => `${(value * 100).toFixed(1)}%`;
const PAGE_SIZE = 25;

const $ = (id) => document.getElementById(id);
const page = document.body.dataset.page;
let customerOffset = 0;

async function getJson(path) {
  const response = await fetch(path);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.detail || `${path} returned ${response.status}`);
  }
  return body;
}

function setHealth(ok, text) {
  const pill = $("health-pill");
  pill.textContent = text;
  pill.className = `pill ${ok ? "ok" : "bad"}`;
}

function showError(message) {
  const banner = $("error-banner");
  banner.textContent = message;
  banner.classList.remove("hidden");
}

function hideError() {
  $("error-banner").classList.add("hidden");
}

function shortId(id) {
  return id.length > 12 ? `${id.slice(0, 8)}…${id.slice(-4)}` : id;
}

function setSnapshot(summary) {
  $("snapshot-label").textContent = `Snapshot ${String(summary.snapshot_date).slice(0, 10)}`;
}

function renderSummary(summary) {
  $("kpi-customers").textContent = number.format(summary.customers);
  $("kpi-orders").textContent = number.format(summary.orders);
  $("kpi-spend").textContent = money.format(summary.spending_brl);
  $("kpi-repeat").textContent = number.format(summary.repeat_customers);
  setSnapshot(summary);
}

function renderSegments(monitoring) {
  const rows = [
    ["High-Value Customers", monitoring.high_value_share],
    ["Lapsed Customers", monitoring.lapsed_share],
    ["Recent Low-Spend Customers", monitoring.recent_low_spend_share],
  ];
  $("segments").innerHTML = rows.map(([name, share]) => {
    const width = share == null ? 0 : Math.max(0, Math.min(100, share * 100));
    const label = share == null ? "—" : percent(share);
    return `<div class="bar-row"><span>${name}</span><span>${label}</span><div class="bar"><span style="width:${width}%"></span></div></div>`;
  }).join("");
}

function metricItems(monitoring, detailed) {
  const items = [
    ["Mean repeat score", monitoring.mean_repeat_score == null ? "—" : monitoring.mean_repeat_score.toFixed(3)],
    ["Flagged share", monitoring.flagged_share == null ? "—" : percent(monitoring.flagged_share)],
    ["ROC-AUC", monitoring.roc_auc == null ? "—" : monitoring.roc_auc.toFixed(3)],
    ["Last month revenue", monitoring.last_month_actual_revenue == null ? "—" : money.format(monitoring.last_month_actual_revenue)],
    ["Next month forecast", monitoring.next_month_forecast == null ? "—" : money.format(monitoring.next_month_forecast)],
    ["Forecast model", monitoring.forecast_model || "—"],
  ];
  if (detailed) {
    items.push(
      ["Customers", number.format(monitoring.customers)],
      ["Delivered orders", number.format(monitoring.delivered_orders)],
      ["Observed repeat rate", monitoring.observed_repeat_rate == null ? "—" : percent(monitoring.observed_repeat_rate)],
      ["Average precision", monitoring.average_precision == null ? "—" : monitoring.average_precision.toFixed(3)],
      ["High-value share", monitoring.high_value_share == null ? "—" : percent(monitoring.high_value_share)],
      ["Lapsed share", monitoring.lapsed_share == null ? "—" : percent(monitoring.lapsed_share)],
    );
  }
  return items;
}

function renderMonitoring(monitoring, detailed = false) {
  const statusClass = monitoring.status === "warning" ? "warn" : "ok";
  $("monitor-status").innerHTML = `<span class="pill ${statusClass}">${monitoring.status}</span> checked ${new Date(monitoring.checked_at).toLocaleString()}`;
  $("monitor-metrics").innerHTML = metricItems(monitoring, detailed)
    .map(([label, value]) => `<div><dt>${label}</dt><dd>${value}</dd></div>`)
    .join("");
  $("monitor-alerts").innerHTML = (monitoring.alerts || []).map((alert) => `<li>${alert.message}</li>`).join("");
}

function customerRow(customer, detailed) {
  const idCell = `<button class="id-btn" data-id="${customer.customer_unique_id}" title="${customer.customer_unique_id}">${shortId(customer.customer_unique_id)}</button>`;
  if (!detailed) {
    return `<tr>
      <td>${idCell}</td>
      <td>${customer.customer_state || "—"}</td>
      <td>${customer.customer_segment}</td>
      <td>${customer.orders}</td>
      <td>${money.format(customer.spending_brl)}</td>
      <td>${customer.repeat_purchase_probability.toFixed(3)}</td>
    </tr>`;
  }
  return `<tr>
    <td>${idCell}</td>
    <td>${customer.customer_city || "—"}</td>
    <td>${customer.customer_state || "—"}</td>
    <td>${customer.customer_segment}</td>
    <td>${customer.recency_days}</td>
    <td>${customer.orders}</td>
    <td>${money.format(customer.spending_brl)}</td>
    <td>${customer.repeat_purchase_probability.toFixed(3)}</td>
  </tr>`;
}

function renderCustomers(customers, detailed = false) {
  const colspan = detailed ? 8 : 6;
  if (!customers.length) {
    $("customer-rows").innerHTML = `<tr><td colspan="${colspan}" class="muted">No customers on this page.</td></tr>`;
    return;
  }
  $("customer-rows").innerHTML = customers.map((customer) => customerRow(customer, detailed)).join("");
}

function renderCustomerDetail(customer) {
  const box = $("customer-detail");
  box.classList.remove("hidden");
  box.innerHTML = `
    <strong>${customer.customer_unique_id}</strong>
    · ${customer.customer_city || "Unknown city"}, ${customer.customer_state || "—"}
    · ${customer.customer_segment}<br>
    Recency ${customer.recency_days} days · ${customer.orders} ${customer.orders === 1 ? "order" : "orders"} · ${money.format(customer.spending_brl)}
    · repeat score ${customer.repeat_purchase_probability.toFixed(3)}
    · flagged ${customer.repeat_purchase_prediction ? "yes" : "no"}
    · first order ${customer.first_order_date.slice(0, 10)}
  `;
}

function renderForecast(rows) {
  $("forecast-rows").innerHTML = rows.map((row) => `<tr>
    <td>${row.month}</td>
    <td>${money.format(row.forecast_product_revenue)}</td>
    <td>${money.format(row.lower_80)}</td>
    <td>${money.format(row.upper_80)}</td>
    <td>${row.model}</td>
  </tr>`).join("");
}

function renderHistory(rows) {
  if (!rows.length) {
    $("history-rows").innerHTML = `<tr><td colspan="7" class="muted">No monitoring history yet.</td></tr>`;
    return;
  }
  $("history-rows").innerHTML = rows.map((row) => `<tr>
    <td>${new Date(row.checked_at).toLocaleString()}</td>
    <td>${row.status}</td>
    <td>${row.alert_count}</td>
    <td>${number.format(row.customers)}</td>
    <td>${row.mean_repeat_score == null ? "—" : row.mean_repeat_score.toFixed(3)}</td>
    <td>${row.roc_auc == null ? "—" : row.roc_auc.toFixed(3)}</td>
    <td>${row.forecast_abs_pct_error == null ? "—" : percent(row.forecast_abs_pct_error)}</td>
  </tr>`).join("");
}

async function lookupCustomer(id) {
  const customer = await getJson(`/customers/${encodeURIComponent(id)}`);
  hideError();
  $("customer-id").value = customer.customer_unique_id;
  renderCustomerDetail(customer);
}

function bindLookup() {
  $("lookup-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const id = $("customer-id").value.trim();
    if (!id) return;
    try {
      await lookupCustomer(id);
    } catch (error) {
      showError(error.message);
    }
  });

  $("customer-rows").addEventListener("click", async (event) => {
    const button = event.target.closest("[data-id]");
    if (!button) return;
    try {
      await lookupCustomer(button.dataset.id);
    } catch (error) {
      showError(error.message);
    }
  });
}

async function loadCustomerPage() {
  const customers = await getJson(`/customers?limit=${PAGE_SIZE}&offset=${customerOffset}`);
  renderCustomers(customers, true);
  const start = customers.length ? customerOffset + 1 : 0;
  const end = customerOffset + customers.length;
  $("page-label").textContent = customers.length ? `Rows ${start}–${end}` : "No rows";
  $("prev-page").disabled = customerOffset === 0;
  $("next-page").disabled = customers.length < PAGE_SIZE;
}

function bindPager() {
  $("prev-page").addEventListener("click", async () => {
    customerOffset = Math.max(0, customerOffset - PAGE_SIZE);
    try {
      await loadCustomerPage();
    } catch (error) {
      showError(error.message);
    }
  });
  $("next-page").addEventListener("click", async () => {
    customerOffset += PAGE_SIZE;
    try {
      await loadCustomerPage();
    } catch (error) {
      showError(error.message);
    }
  });
}

async function ensureApi() {
  try {
    await getJson("/health");
    setHealth(true, "API ready");
    return true;
  } catch (error) {
    setHealth(false, "API unavailable");
    showError("Start the FastAPI server and refresh this page. " + error.message);
    return false;
  }
}

function reportFailures(results) {
  const failed = results.filter((result) => result.status === "rejected");
  if (failed.length) {
    showError(failed.map((result) => result.reason.message).join(" "));
  }
}

async function loadOverview() {
  const results = await Promise.allSettled([
    getJson("/summary"),
    getJson("/customers?limit=8"),
    getJson("/forecast"),
    getJson("/monitoring"),
  ]);
  const [summary, customers, forecast, monitoring] = results;
  if (summary.status === "fulfilled") renderSummary(summary.value);
  if (customers.status === "fulfilled") renderCustomers(customers.value);
  if (forecast.status === "fulfilled") renderForecast(forecast.value);
  if (monitoring.status === "fulfilled") {
    renderMonitoring(monitoring.value);
    renderSegments(monitoring.value);
  }
  reportFailures(results);
  bindLookup();
}

async function loadCustomers() {
  bindLookup();
  bindPager();
  const results = await Promise.allSettled([
    getJson("/summary"),
    loadCustomerPage(),
  ]);
  if (results[0].status === "fulfilled") setSnapshot(results[0].value);
  reportFailures(results);
}

async function loadForecast() {
  const results = await Promise.allSettled([
    getJson("/summary"),
    getJson("/forecast"),
    getJson("/monitoring"),
  ]);
  const [summary, forecast, monitoring] = results;
  if (summary.status === "fulfilled") setSnapshot(summary.value);
  if (forecast.status === "fulfilled") renderForecast(forecast.value);
  if (monitoring.status === "fulfilled") {
    $("last-month").textContent = monitoring.value.last_observed_month || "—";
    $("last-actual").textContent = monitoring.value.last_month_actual_revenue == null
      ? "—"
      : money.format(monitoring.value.last_month_actual_revenue);
    $("forecast-model").textContent = monitoring.value.forecast_model || "—";
  }
  reportFailures(results);
}

async function loadMonitoring() {
  const results = await Promise.allSettled([
    getJson("/summary"),
    getJson("/monitoring"),
    getJson("/monitoring/history?limit=20"),
  ]);
  const [summary, monitoring, history] = results;
  if (summary.status === "fulfilled") setSnapshot(summary.value);
  if (monitoring.status === "fulfilled") renderMonitoring(monitoring.value, true);
  if (history.status === "fulfilled") renderHistory(history.value);
  reportFailures(results);
}

async function start() {
  if (!(await ensureApi())) return;
  if (page === "overview") await loadOverview();
  if (page === "customers") await loadCustomers();
  if (page === "forecast") await loadForecast();
  if (page === "monitoring") await loadMonitoring();
}

start();
