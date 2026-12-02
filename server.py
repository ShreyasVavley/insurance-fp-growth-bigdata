"""Interactive Web Dashboard Server + Standalone HTML Report Generator."""

from __future__ import annotations

import csv
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

LIBS_DIR = Path(__file__).resolve().parent / ".libs"
if LIBS_DIR.exists() and str(LIBS_DIR) not in sys.path:
    sys.path.insert(0, str(LIBS_DIR))

from src.config import (
    ADDON_RULES_PATH,
    ASSOCIATION_RULES_PATH,
    BENCHMARK_JSON_PATH,
    CLASS_RULES_CLAIM_PATH,
    CLASS_RULES_RISK_PATH,
    FREQUENT_ITEMSETS_PATH,
    METRICS_JSON_PATH,
    RAW_SAMPLE_CSV,
    REPORTS_DIR,
)
from src.predictor import InsurancePredictor

DASHBOARD_HTML_PATH = REPORTS_DIR / "dashboard.html"


def _read_csv_rows(path: Path, limit: int = 300) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            if i >= limit:
                break
            rows.append(row)
    return rows


def build_dashboard_html(live_server_mode: bool = True) -> str:
    """Render a sleek 5-tab interactive HTML dashboard backed by Plotly.js and live APIs."""
    with open(METRICS_JSON_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(BENCHMARK_JSON_PATH, "r", encoding="utf-8") as f:
        benchmarks = json.load(f)

    risk_rules = _read_csv_rows(CLASS_RULES_RISK_PATH, 250)
    claim_rules = _read_csv_rows(CLASS_RULES_CLAIM_PATH, 250)
    addon_rules = _read_csv_rows(ADDON_RULES_PATH, 250)
    all_rules = _read_csv_rows(ASSOCIATION_RULES_PATH, 250)
    freq_itemsets = _read_csv_rows(FREQUENT_ITEMSETS_PATH, 100)

    payload_json = json.dumps(
        {
            "metrics": metrics,
            "benchmarks": benchmarks,
            "rules": {
                "risk": risk_rules,
                "claim": claim_rules,
                "addon": addon_rules,
                "all": all_rules,
            },
            "freq_itemsets": freq_itemsets,
            "live_server": live_server_mode,
        }
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Insurance Classification & Prediction — FP-Growth & Big Data</title>
<script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
<style>
  :root {{
    --bg: #0f172a;
    --card: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --teal: #14b8a6;
    --amber: #f59e0b;
    --rose: #f43f5e;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  header {{
    background: linear-gradient(135deg, #0f172a 0%, #1e3a5f 100%);
    padding: 20px 32px; border-bottom: 1px solid var(--border);
  }}
  header h1 {{ margin: 0 0 6px 0; font-size: 1.55rem; }}
  header p {{ margin: 0; color: var(--muted); font-size: 0.92rem; }}
  .tabs {{
    display: flex; gap: 8px; padding: 12px 32px; background: #0b1220;
    border-bottom: 1px solid var(--border); flex-wrap: wrap;
  }}
  .tab-btn {{
    background: var(--card); color: var(--muted); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600;
  }}
  .tab-btn.active {{ background: var(--accent); color: #0f172a; border-color: var(--accent); }}
  .container {{ padding: 24px 32px; max-width: 1400px; margin: 0 auto; }}
  .panel {{ display: none; }}
  .panel.active {{ display: block; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 20px;
  }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
  }}
  .kpi .label {{ color: var(--muted); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 1.6rem; font-weight: 700; margin-top: 4px; color: var(--accent); }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 18px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; margin-bottom: 18px;
  }}
  .card h3 {{ margin-top: 0; font-size: 1.05rem; color: #e2e8f0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.88rem; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid var(--border); }}
  th {{ color: var(--accent); font-weight: 600; background: #162033; position: sticky; top: 0; }}
  .scroll-tbl {{ max-height: 380px; overflow-y: auto; border: 1px solid var(--border); border-radius: 8px; }}
  .controls {{ display: flex; gap: 14px; flex-wrap: wrap; align-items: end; margin-bottom: 14px; }}
  label {{ display: flex; flex-direction: column; gap: 4px; font-size: 0.84rem; color: var(--muted); }}
  input, select {{
    background: #0f172a; color: var(--text); border: 1px solid var(--border);
    padding: 8px 10px; border-radius: 6px; font-size: 0.9rem;
  }}
  button.primary {{
    background: var(--teal); color: #042f2e; font-weight: 700; border: none;
    padding: 10px 18px; border-radius: 8px; cursor: pointer; font-size: 0.94rem;
  }}
  .form-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr)); gap: 12px; margin-bottom: 14px;
  }}
  .pill {{
    display: inline-block; background: #0f172a; border: 1px solid var(--border);
    padding: 4px 9px; border-radius: 999px; font-size: 0.78rem; margin: 3px; color: var(--accent);
  }}
</style>
</head>
<body>
<header>
  <h1>🛡️ Insurance Classification & Prediction using FP-Growth & Big Data Tools</h1>
  <p>Apache Arrow / Parquet Lakehouse • Dask Parallel DAG • Java 26 ForkJoinPool • Exact FP-Tree Rule Mining • Hybrid Classification</p>
</header>

<div class="tabs">
  <button class="tab-btn active" onclick="openTab('tab1', this)">📊 Big Data Overview</button>
  <button class="tab-btn" onclick="openTab('tab2', this)">🧬 FP-Growth Rule Explorer</button>
  <button class="tab-btn" onclick="openTab('tab3', this)">🎯 Model Evaluation</button>
  <button class="tab-btn" onclick="openTab('tab4', this)">🔮 Live Customer Predictor</button>
  <button class="tab-btn" onclick="openTab('tab5', this)">📦 Batch Scoring</button>
</div>

<div class="container">
  <div id="tab1" class="panel active">
    <div class="kpi-grid" id="overview-kpis"></div>
    <div class="grid-2">
      <div class="card"><h3>Big Data Processing Benchmarks</h3><div id="bench-table"></div><div id="chart-risk-pie" style="height:310px;"></div></div>
      <div class="card"><h3>Distributed Region × Risk Tier Aggregation</h3><div id="chart-region-bar" style="height:380px;"></div></div>
    </div>
  </div>

  <div id="tab2" class="panel">
    <div class="card">
      <h3>Filter Mined FP-Growth Association Rules</h3>
      <div class="controls">
        <label>Rule Category
          <select id="rule-cat" onchange="renderRules()">
            <option value="risk">Risk Tier Rules (RiskTier=...)</option>
            <option value="claim">Claim Likelihood Rules (Claim=...)</option>
            <option value="addon">Add-on Cross-Sell Rules (Addon=...)</option>
            <option value="all">All Top Association Rules</option>
          </select>
        </label>
        <label>Min Confidence <input id="min-conf" type="number" step="0.05" min="0" max="1" value="0.50" oninput="renderRules()"></label>
        <label>Min Lift <input id="min-lift" type="number" step="0.1" min="1" max="10" value="1.15" oninput="renderRules()"></label>
        <label>Search Token <input id="rule-search" type="text" placeholder="e.g. Smoker=Yes" oninput="renderRules()"></label>
      </div>
      <div id="chart-rules-scatter" style="height:340px;"></div>
    </div>
    <div class="card">
      <h3>Association Rules (<span id="rule-count">0</span> shown)</h3>
      <div class="scroll-tbl" id="rules-table"></div>
    </div>
    <div class="card">
      <h3>Top Frequent Itemsets</h3>
      <div class="scroll-tbl" id="itemsets-table"></div>
    </div>
  </div>

  <div id="tab3" class="panel">
    <div class="grid-2">
      <div class="card"><h3>Risk Tier Classification Comparison</h3><div id="risk-metrics-tbl"></div><div id="chart-model-comp" style="height:320px;"></div></div>
      <div class="card"><h3>Claim Prediction ROC Curve</h3><div id="claim-metrics-tbl"></div><div id="chart-roc" style="height:320px;"></div></div>
    </div>
    <div class="grid-2">
      <div class="card"><h3>Confusion Matrix (FP-Growth + HistRF Hybrid)</h3><div id="chart-cm" style="height:340px;"></div></div>
      <div class="card"><h3>Top Hybrid Predictors (Base + FP-Growth Patterns)</h3><div id="chart-imp" style="height:340px;"></div></div>
    </div>
    <div class="card"><h3>Add-on Cross-Sell Recommendation Metrics</h3><div id="addon-metrics-tbl"></div></div>
  </div>

  <div id="tab4" class="panel">
    <div class="card">
      <h3>Customer Profile Input</h3>
      <div id="live-mode-note"></div>
      <div class="form-grid">
        <label>Age <input id="f-age" type="number" value="48" min="19" max="75"></label>
        <label>Gender <select id="f-gender"><option>Male</option><option>Female</option></select></label>
        <label>Marital Status <select id="f-marital"><option>Single</option><option selected>Married</option><option>Divorced</option></select></label>
        <label>Dependents <input id="f-dep" type="number" value="2" min="0" max="5"></label>
        <label>Region <select id="f-region"><option>North</option><option>South</option><option>East</option><option>West</option><option>Central</option></select></label>
        <label>Area <select id="f-area"><option>Urban</option><option>Semi-Urban</option><option>Rural</option></select></label>
        <label>Education <select id="f-edu"><option>HighSchool</option><option selected>Bachelor</option><option>Master</option><option>PhD</option></select></label>
        <label>Occupation Risk <select id="f-occ"><option>Low</option><option>Moderate</option><option>High</option></select></label>
        <label>Annual Income ($) <input id="f-income" type="number" value="85000"></label>
        <label>Credit Score <input id="f-credit" type="number" value="710" min="350" max="850"></label>
        <label>BMI <input id="f-bmi" type="number" step="0.1" value="27.5"></label>
        <label>Smoker <select id="f-smoker"><option>No</option><option>Yes</option></select></label>
        <label>Pre-Existing <select id="f-precond"><option>None</option><option>Mild</option><option>Chronic</option></select></label>
        <label>Policy Type <select id="f-policy"><option>Health</option><option>Auto</option><option>Life</option><option>Home</option><option>Travel</option></select></label>
        <label>Tenure (Years) <input id="f-tenure" type="number" value="4" min="0" max="18"></label>
        <label>Active Policies <input id="f-active" type="number" value="2" min="1" max="4"></label>
        <label>Payment Freq <select id="f-payfreq"><option>Monthly</option><option>Quarterly</option><option>Annual</option></select></label>
        <label>Vehicle Age <input id="f-vehage" type="number" value="3" min="0" max="15"></label>
        <label>Driving Violations <input id="f-viol" type="number" value="0" min="0" max="6"></label>
        <label>Coverage ($) <input id="f-cov" type="number" value="180000"></label>
        <label>Deductible ($) <select id="f-ded"><option>250</option><option selected>500</option><option>1000</option><option>2000</option><option>5000</option></select></label>
        <label>Annual Premium ($) <input id="f-prem" type="number" value="2400"></label>
        <label>Past Claims Count <input id="f-claims" type="number" value="1" min="0" max="8"></label>
        <label>Past Claim Amount ($) <input id="f-claimamt" type="number" value="2500"></label>
      </div>
      <button class="primary" onclick="runLivePredict()">Classify & Predict</button>
    </div>
    <div id="live-result"></div>
  </div>

  <div id="tab5" class="panel">
    <div class="card">
      <h3>Batch Insurance Scoring (Sample Parquet Records)</h3>
      <p style="color:var(--muted);">Score a batch of 250 real sample records from the generated Parquet dataset using the live Hybrid + FP-Growth engine.</p>
      <button class="primary" onclick="runBatchScore()">Score 250 Sample Policies</button>
      <div id="batch-result" style="margin-top:16px;"></div>
    </div>
  </div>
</div>

<script>
const DATA = {payload_json};

function openTab(id, btn) {{
  document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  btn.classList.add('active');
}}

function makeTable(rows, cols) {{
  if (!rows || !rows.length) return '<p style="color:#94a3b8;">No rows found.</p>';
  const keys = cols || Object.keys(rows[0]);
  let html = '<table><thead><tr>' + keys.map(k => `<th>${{k}}</th>`).join('') + '</tr></thead><tbody>';
  for (const r of rows) {{
    html += '<tr>' + keys.map(k => `<td>${{r[k] ?? ''}}</td>`).join('') + '</tr>';
  }}
  return html + '</tbody></table>';
}}

function initOverview() {{
  const m = DATA.metrics, b = DATA.benchmarks;
  const kpis = [
    ['Total Policies', b.total_records.toLocaleString()],
    ['Parquet Partitions', b.parquet_partitions],
    ['Dask ETL Time', b.dask_parallel_etl_seconds + 's'],
    ['Frequent Itemsets', m.fp_growth.num_frequent_itemsets.toLocaleString()],
    ['Association Rules', m.fp_growth.num_association_rules.toLocaleString()],
    ['Best Risk Accuracy', (m.risk_tier_classification['FP-Growth + HistRF (Hybrid)'].accuracy * 100).toFixed(2) + '%'],
    ['Claim ROC-AUC', m.claim_prediction['FP-Growth + HistRF (Hybrid)'].roc_auc],
  ];
  document.getElementById('overview-kpis').innerHTML = kpis.map(([l, v]) =>
    `<div class="kpi"><div class="label">${{l}}</div><div class="val">${{v}}</div></div>`
  ).join('');

  const benchRows = [
    {{ Engine: 'Dask Parallel Partitioned Parquet', Time: b.dask_parallel_etl_seconds + 's', Notes: b.parquet_partitions + ' shards' }},
    {{ Engine: 'Apache PyArrow Acero Columnar', Time: b.pyarrow_acero_seconds + 's', Notes: 'In-memory C++ vector engine' }},
  ];
  if (b.java26_parallel_benchmark && b.java26_parallel_benchmark.available) {{
    benchRows.push({{
      Engine: 'Java 26 ForkJoinPool Parallel JVM',
      Time: b.java26_parallel_benchmark.wall_seconds + 's',
      Notes: 'JVM compute ' + b.java26_parallel_benchmark.jvm_compute_ms + ' ms'
    }});
  }}
  document.getElementById('bench-table').innerHTML = makeTable(benchRows);

  const rd = m.dataset.risk_distribution;
  Plotly.newPlot('chart-risk-pie', [{{
    type: 'pie', labels: Object.keys(rd), values: Object.values(rd), hole: 0.45
  }}], {{ paper_bgcolor: 'transparent', font: {{ color: '#e2e8f0' }}, margin: {{ t: 20, b: 20 }} }});

  const reg = b.region_risk_summary;
  const tiers = ['Low', 'Medium', 'High'];
  const regions = [...new Set(reg.map(r => r.region))];
  const traces = tiers.map(t => ({{
    type: 'bar', name: t, x: regions,
    y: regions.map(rg => (reg.find(x => x.region === rg && x.risk_tier === t) || {{ policy_count: 0 }}).policy_count)
  }}));
  Plotly.newPlot('chart-region-bar', traces, {{
    barmode: 'group', paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
    font: {{ color: '#e2e8f0' }}, margin: {{ t: 20 }}
  }});
}}

function renderRules() {{
  const cat = document.getElementById('rule-cat').value;
  const minConf = parseFloat(document.getElementById('min-conf').value || 0);
  const minLift = parseFloat(document.getElementById('min-lift').value || 1);
  const q = (document.getElementById('rule-search').value || '').toLowerCase();

  const rows = (DATA.rules[cat] || []).filter(r =>
    parseFloat(r.confidence) >= minConf &&
    parseFloat(r.lift) >= minLift &&
    (!q || r.antecedents_str.toLowerCase().includes(q) || r.consequents_str.toLowerCase().includes(q))
  );
  document.getElementById('rule-count').textContent = rows.length;
  document.getElementById('rules-table').innerHTML = makeTable(
    rows.slice(0, 150),
    ['antecedents_str', 'consequents_str', 'support', 'confidence', 'lift', 'conviction']
  );

  const top = rows.slice(0, 200);
  Plotly.newPlot('chart-rules-scatter', [{{
    type: 'scatter', mode: 'markers',
    x: top.map(r => parseFloat(r.support)),
    y: top.map(r => parseFloat(r.confidence)),
    text: top.map(r => `${{r.antecedents_str}} => ${{r.consequents_str}} (Lift: ${{r.lift}})`),
    marker: {{
      size: top.map(r => Math.min(26, Math.max(8, parseFloat(r.lift) * 6))),
      color: top.map(r => parseFloat(r.lift)),
      colorscale: 'Viridis', showscale: true
    }}
  }}], {{
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'Support' }}, yaxis: {{ title: 'Confidence' }}, margin: {{ t: 15 }}
  }});
}}

function initModels() {{
  const m = DATA.metrics;
  const toRows = obj => Object.entries(obj).map(([k, v]) => ({{ Model: k, ...v }}));
  document.getElementById('risk-metrics-tbl').innerHTML = makeTable(toRows(m.risk_tier_classification));
  document.getElementById('claim-metrics-tbl').innerHTML = makeTable(toRows(m.claim_prediction));
  document.getElementById('addon-metrics-tbl').innerHTML = makeTable(toRows(m.addon_recommendation));

  const rm = Object.entries(m.risk_tier_classification);
  Plotly.newPlot('chart-model-comp', [
    {{ type: 'bar', name: 'Accuracy', x: rm.map(x => x[0]), y: rm.map(x => x[1].accuracy) }},
    {{ type: 'bar', name: 'Weighted F1', x: rm.map(x => x[0]), y: rm.map(x => x[1].f1_weighted) }}
  ], {{
    barmode: 'group', paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
    font: {{ color: '#e2e8f0' }}, yaxis: {{ range: [0, 1.05] }}, margin: {{ t: 20, b: 85 }}
  }});

  const roc = m.roc_curve_points;
  Plotly.newPlot('chart-roc', [
    {{ type: 'scatter', mode: 'lines', name: 'Baseline HistRF', x: roc.base_fpr, y: roc.base_tpr }},
    {{ type: 'scatter', mode: 'lines', name: 'FP-Growth + HistRF (Hybrid)', x: roc.hybrid_fpr, y: roc.hybrid_tpr }},
    {{ type: 'scatter', mode: 'lines', name: 'Random', x: [0, 1], y: [0, 1], line: {{ dash: 'dash' }} }}
  ], {{
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'False Positive Rate' }}, yaxis: {{ title: 'True Positive Rate' }}, margin: {{ t: 20 }}
  }});

  const cm = m.confusion_matrix_risk;
  Plotly.newPlot('chart-cm', [{{
    type: 'heatmap', z: cm.matrix, x: cm.labels, y: cm.labels, colorscale: 'Blues',
    text: cm.matrix.map(r => r.map(String)), texttemplate: '%{{text}}'
  }}], {{
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {{ color: '#e2e8f0' }},
    xaxis: {{ title: 'Predicted' }}, yaxis: {{ title: 'Actual', autorange: 'reversed' }}, margin: {{ t: 20 }}
  }});

  const imp = [...m.top_hybrid_features].slice(0, 15).reverse();
  Plotly.newPlot('chart-imp', [{{
    type: 'bar', orientation: 'h',
    x: imp.map(i => i.importance), y: imp.map(i => i.feature),
    marker: {{ color: imp.map(i => i.feature.startsWith('fp_') ? '#f59e0b' : '#38bdf8') }}
  }}], {{
    paper_bgcolor: 'transparent', plot_bgcolor: 'transparent', font: {{ color: '#e2e8f0' }},
    margin: {{ t: 15, l: 190 }}
  }});
}}

async function runLivePredict() {{
  if (!DATA.live_server) {{
    document.getElementById('live-result').innerHTML =
      '<div class="card"><p style="color:#f59e0b;">Static HTML preview mode. Run <code>python server.py</code> to enable live predictions.</p></div>';
    return;
  }}
  const payload = {{
    age: +document.getElementById('f-age').value,
    gender: document.getElementById('f-gender').value,
    marital_status: document.getElementById('f-marital').value,
    dependents: +document.getElementById('f-dep').value,
    region: document.getElementById('f-region').value,
    urban_rural: document.getElementById('f-area').value,
    education_level: document.getElementById('f-edu').value,
    occupation_risk: document.getElementById('f-occ').value,
    annual_income: +document.getElementById('f-income').value,
    credit_score: +document.getElementById('f-credit').value,
    bmi: +document.getElementById('f-bmi').value,
    smoker: document.getElementById('f-smoker').value,
    pre_existing_conditions: document.getElementById('f-precond').value,
    policy_type: document.getElementById('f-policy').value,
    policy_tenure_years: +document.getElementById('f-tenure').value,
    num_active_policies: +document.getElementById('f-active').value,
    payment_frequency: document.getElementById('f-payfreq').value,
    vehicle_age: +document.getElementById('f-vehage').value,
    driving_violations: +document.getElementById('f-viol').value,
    coverage_amount: +document.getElementById('f-cov').value,
    deductible: +document.getElementById('f-ded').value,
    annual_premium: +document.getElementById('f-prem').value,
    past_claims_count: +document.getElementById('f-claims').value,
    past_claim_amount: +document.getElementById('f-claimamt').value,
  }};
  const resp = await fetch('/api/predict', {{
    method: 'POST', headers: {{ 'Content-Type': 'application/json' }}, body: JSON.stringify(payload)
  }});
  const res = await resp.json();
  const exp = res.fp_growth_explainability;
  document.getElementById('live-result').innerHTML = `
    <div class="kpi-grid">
      <div class="kpi"><div class="label">Predicted Risk Tier</div><div class="val">${{res.risk_tier}}</div></div>
      <div class="kpi"><div class="label">Claim Likelihood</div><div class="val">${{res.claim_prediction}} (${{(res.claim_probability * 100).toFixed(1)}}%)</div></div>
      <div class="kpi"><div class="label">Recommended Add-on</div><div class="val" style="font-size:1.15rem;">${{res.recommended_addon}}</div></div>
    </div>
    <div class="card">
      <h3>Discretized FP-Growth Customer Tokens</h3>
      <div>${{res.discretized_tokens.map(t => `<span class="pill">${{t}}</span>`).join('')}}</div>
    </div>
    <div class="card">
      <h3>Triggered FP-Growth Association Rules</h3>
      <h4>Risk Tier Rules</h4>${{makeTable(exp.risk_triggered_rules.map(r => ({{ Antecedents: r.antecedents.join(', '), Consequent: r.consequent, Support: r.support, Confidence: r.confidence, Lift: r.lift }})))}}
      <h4 style="margin-top:14px;">Claim Rules</h4>${{makeTable(exp.claim_triggered_rules.map(r => ({{ Antecedents: r.antecedents.join(', '), Consequent: r.consequent, Support: r.support, Confidence: r.confidence, Lift: r.lift }})))}}
      <h4 style="margin-top:14px;">Add-on Cross-Sell Rules</h4>${{makeTable(exp.addon_triggered_rules.map(r => ({{ Antecedents: r.antecedents.join(', '), Consequent: r.consequent, Support: r.support, Confidence: r.confidence, Lift: r.lift }})))}}
    </div>`;
}}

async function runBatchScore() {{
  if (!DATA.live_server) {{
    document.getElementById('batch-result').innerHTML = '<p style="color:#f59e0b;">Start <code>python server.py</code> to run live batch scoring.</p>';
    return;
  }}
  const resp = await fetch('/api/batch-sample');
  const data = await resp.json();
  document.getElementById('batch-result').innerHTML =
    `<p>Scored <b>${{data.count}}</b> records. Risk Match Rate on Sample: <b>${{(data.risk_match_rate * 100).toFixed(2)}}%</b></p>` +
    `<div class="scroll-tbl">${{makeTable(data.rows.slice(0, 60))}}</div>`;
}}

initOverview();
renderRules();
document.getElementById('itemsets-table').innerHTML = makeTable(DATA.freq_itemsets);
initModels();
if (!DATA.live_server) {{
  document.getElementById('live-mode-note').innerHTML = '<p style="color:#f59e0b;">Viewing static report. Run <code>python server.py</code> for live predictions.</p>';
}}
</script>
</body>
</html>"""


def write_static_dashboard() -> Path:
    html = build_dashboard_html(live_server_mode=False)
    DASHBOARD_HTML_PATH.write_text(html, encoding="utf-8")
    return DASHBOARD_HTML_PATH


def run_server(port: int = 8050) -> None:
    predictor = InsurancePredictor()
    html_bytes = build_dashboard_html(live_server_mode=True).encode("utf-8")

    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: Any, code: int = 200) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif parsed.path == "/api/health":
                self._send_json({"status": "ok"})
            elif parsed.path == "/api/batch-sample":
                sample_rows: list[dict[str, Any]] = []
                with open(RAW_SAMPLE_CSV, "r", encoding="utf-8") as f:
                    for i, row in enumerate(csv.DictReader(f)):
                        if i >= 250:
                            break
                        for num_k in (
                            "age", "dependents", "credit_score", "policy_tenure_years",
                            "num_active_policies", "vehicle_age", "driving_violations",
                            "deductible", "past_claims_count", "claim_status",
                        ):
                            row[num_k] = int(float(row[num_k]))
                        for flt_k in ("annual_income", "bmi", "coverage_amount", "annual_premium", "past_claim_amount"):
                            row[flt_k] = float(row[flt_k])
                        sample_rows.append(row)
                scored = predictor.predict_batch(sample_rows)
                matches = sum(1 for r in scored if r["risk_tier"] == r["predicted_risk_tier"])
                compact = [
                    {
                        "customer_id": r["customer_id"],
                        "age": r["age"],
                        "policy_type": r["policy_type"],
                        "actual_risk": r["risk_tier"],
                        "pred_risk": r["predicted_risk_tier"],
                        "pred_claim_prob": r["predicted_claim_prob"],
                        "pred_addon": r["predicted_recommended_addon"],
                    }
                    for r in scored
                ]
                self._send_json({"count": len(compact), "risk_match_rate": matches / max(len(compact), 1), "rows": compact})
            else:
                self._send_json({"error": "Not found"}, code=404)

        def do_POST(self) -> None:
            if self.path == "/api/predict":
                try:
                    length = int(self.headers.get("Content-Length", 0))
                    raw_body = self.rfile.read(length)
                    record = json.loads(raw_body.decode("utf-8"))
                    result = predictor.predict_single(record)
                    self._send_json(result)
                except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                    self._send_json({"error": f"Invalid prediction payload: {exc}"}, code=400)
            else:
                self._send_json({"error": "Not found"}, code=404)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", port), DashboardHandler)
    print(f"Dashboard server listening on http://127.0.0.1:{port}")
    server.serve_forever()


if __name__ == "__main__":
    run_server()
