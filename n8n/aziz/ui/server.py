#!/usr/bin/env python3
"""
Lightweight SQLite Log Viewer (Option A) for the Andrew Aziz n8n Screener.

Serves a filterable HTML dashboard (form + checkboxes by type and stock)
directly from `/workspace/logs/aziz/screener_logs.db` using Python 3 stdlib only.
"""

import html
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DEFAULT_DB_PATH = "/workspace/logs/aziz/screener_logs.db"
DEFAULT_PORT = 5680

PASS_TYPES = ["08:45 ET", "09:35 ET", "15:59 ET", "error"]
NODE_STATUSES = ["success", "error", "skipped"]
BIAS_OPTIONS = [
    "LONG (Buy)",
    "LONG",
    "SHORT",
    "EXTREME REVERSAL SHORT",
    "WATCH / WAIT",
    "FILTERED OUT",
    "SKIP (ATR Exhausted)",
    "SKIP (Doji)",
    "SKIP (Short Disabled)",
    "SKIP (Not Shortable)",
]
OUTCOME_OPTIONS = [("ai_kept", "AI Kept"), ("ordered", "Order Submitted/Dry-Run")]


def open_db(db_path: str) -> sqlite3.Connection:
    """Opens SQLite database in WAL mode and ensures log tables exist."""
    parent = os.path.dirname(os.path.abspath(db_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT NOT NULL,
            pass_type TEXT NOT NULL,
            execution_id TEXT,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            summary TEXT
        );

        CREATE TABLE IF NOT EXISTS node_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
            run_date TEXT NOT NULL,
            pass_type TEXT NOT NULL,
            node_name TEXT NOT NULL,
            status TEXT NOT NULL,
            item_count INTEGER DEFAULT 0,
            message TEXT,
            error_detail TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS stock_picks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
            run_date TEXT NOT NULL,
            pass_type TEXT NOT NULL,
            ticker TEXT NOT NULL,
            track TEXT,
            price REAL,
            gap_pct REAL,
            move_3d_pct REAL,
            pm_vol INTEGER,
            atr REAL,
            vwap REAL,
            vs_vwap TEXT,
            or_5m TEXT,
            bias TEXT,
            stop_info TEXT,
            size_info TEXT,
            targets_info TEXT,
            catalyst TEXT,
            notes TEXT,
            ai_decision TEXT,
            ai_note TEXT,
            order_action TEXT,
            order_id TEXT,
            order_detail TEXT,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_runs_date_pass ON runs(run_date, pass_type);
        CREATE INDEX IF NOT EXISTS idx_nodes_run_status ON node_events(run_id, status);
        CREATE INDEX IF NOT EXISTS idx_picks_date_ticker ON stock_picks(run_date, ticker);
        """
    )
    conn.commit()
    return conn


def parse_filters(query_string: str) -> dict:
    """Parses GET query string parameters into normalized filter values."""
    qs = parse_qs(query_string.lstrip("?"), keep_blank_values=False)
    return {
        "date_from": (qs.get("from") or [""])[0].strip(),
        "date_to": (qs.get("to") or [""])[0].strip(),
        "stock_q": (qs.get("stock_q") or [""])[0].strip().upper(),
        "stocks": sorted({s.strip().upper() for s in qs.get("stock", []) if s.strip()}),
        "pass_types": [p for p in qs.get("pass_type", []) if p in PASS_TYPES],
        "statuses": [s for s in qs.get("status", []) if s in NODE_STATUSES],
        "biases": [b for b in qs.get("bias", []) if b in BIAS_OPTIONS],
        "outcomes": [o for o in qs.get("outcome", []) if o in ("ai_kept", "ordered")],
    }


def _date_clauses(column: str, filters: dict) -> tuple[list[str], list]:
    clauses: list[str] = []
    params: list = []
    if filters["date_from"]:
        clauses.append(f"{column} >= ?")
        params.append(filters["date_from"])
    if filters["date_to"]:
        clauses.append(f"{column} <= ?")
        params.append(filters["date_to"])
    return clauses, params


def _in_clause(column: str, values: list[str]) -> tuple[str, list]:
    placeholders = ",".join("?" for _ in values)
    return f"{column} IN ({placeholders})", list(values)


def query_dashboard(conn: sqlite3.Connection, filters: dict) -> dict:
    """Queries SQLite for matching daily runs, node events, and stock picks."""
    conn.row_factory = sqlite3.Row
    available_tickers = [
        r["ticker"]
        for r in conn.execute(
            "SELECT DISTINCT ticker FROM stock_picks ORDER BY ticker"
        ).fetchall()
    ]

    totals = {
        "runs": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
        "picks": conn.execute("SELECT COUNT(*) FROM stock_picks").fetchone()[0],
        "orders": conn.execute(
            "SELECT COUNT(*) FROM stock_picks WHERE order_action IN ('submitted', 'dry_run')"
        ).fetchone()[0],
        "errors": conn.execute(
            "SELECT COUNT(*) FROM node_events WHERE status = 'error'"
        ).fetchone()[0],
    }

    node_where, node_params = _date_clauses("run_date", filters)
    if filters["pass_types"]:
        c, p = _in_clause("pass_type", filters["pass_types"])
        node_where.append(c)
        node_params.extend(p)
    if filters["statuses"]:
        c, p = _in_clause("status", filters["statuses"])
        node_where.append(c)
        node_params.extend(p)

    node_sql = "SELECT * FROM node_events"
    if node_where:
        node_sql += " WHERE " + " AND ".join(node_where)
    node_sql += " ORDER BY run_date DESC, id ASC"
    nodes = [dict(r) for r in conn.execute(node_sql, node_params).fetchall()]

    pick_where, pick_params = _date_clauses("run_date", filters)
    if filters["pass_types"]:
        c, p = _in_clause("pass_type", filters["pass_types"])
        pick_where.append(c)
        pick_params.extend(p)
    if filters["stocks"]:
        c, p = _in_clause("ticker", filters["stocks"])
        pick_where.append(c)
        pick_params.extend(p)
    if filters["stock_q"]:
        pick_where.append("ticker LIKE ?")
        pick_params.append(f"%{filters['stock_q']}%")
    if filters["biases"]:
        c, p = _in_clause("bias", filters["biases"])
        pick_where.append(c)
        pick_params.extend(p)
    if "ai_kept" in filters["outcomes"]:
        pick_where.append("ai_decision = 'kept'")
    if "ordered" in filters["outcomes"]:
        pick_where.append("order_action IN ('submitted', 'dry_run')")

    pick_sql = "SELECT * FROM stock_picks"
    if pick_where:
        pick_sql += " WHERE " + " AND ".join(pick_where)
    pick_sql += " ORDER BY run_date DESC, id ASC"
    picks = [dict(r) for r in conn.execute(pick_sql, pick_params).fetchall()]

    run_where, run_params = _date_clauses("run_date", filters)
    if filters["pass_types"]:
        c, p = _in_clause("pass_type", filters["pass_types"])
        run_where.append(c)
        run_params.extend(p)
    run_sql = "SELECT * FROM runs"
    if run_where:
        run_sql += " WHERE " + " AND ".join(run_where)
    run_sql += " ORDER BY run_date DESC, id ASC"
    runs = [dict(r) for r in conn.execute(run_sql, run_params).fetchall()]

    has_pick_filter = bool(
        filters["stocks"] or filters["stock_q"] or filters["biases"] or filters["outcomes"]
    )
    has_node_filter = bool(filters["statuses"])

    pick_dates = {p["run_date"] for p in picks}
    node_dates = {n["run_date"] for n in nodes}
    run_dates = {r["run_date"] for r in runs}

    if has_pick_filter and has_node_filter:
        active_dates = pick_dates & node_dates
    elif has_pick_filter:
        active_dates = pick_dates
    elif has_node_filter:
        active_dates = node_dates
    else:
        active_dates = run_dates | node_dates | pick_dates

    days = []
    for run_date in sorted(active_dates, reverse=True)[:60]:
        day_runs = [r for r in runs if r["run_date"] == run_date]
        day_nodes = [n for n in nodes if n["run_date"] == run_date]
        day_picks = [p for p in picks if p["run_date"] == run_date]
        pass_statuses = {}
        for r in day_runs:
            pass_statuses[r["pass_type"]] = r["status"]
        days.append(
            {
                "run_date": run_date,
                "runs": day_runs,
                "nodes": day_nodes,
                "picks": day_picks,
                "pass_statuses": pass_statuses,
            }
        )

    return {
        "available_tickers": available_tickers,
        "totals": totals,
        "days": days,
    }


def _esc(val) -> str:
    if val is None or val == "":
        return "-"
    return html.escape(str(val), quote=True)


def _attr_esc(val) -> str:
    return html.escape(str(val or ""), quote=True)


def _badge_class(status: str) -> str:
    if status in ("success", "kept", "submitted", "closed"):
        return "badge-ok"
    if status in ("error",):
        return "badge-err"
    if status in ("skipped", "discarded", "not_run", "dry_run"):
        return "badge-warn"
    return "badge-neutral"


def _checkbox_group(name: str, items: list[tuple[str, str]], selected: list[str]) -> str:
    parts = []
    selected_set = set(selected)
    for val, label in items:
        checked = " checked" if val in selected_set else ""
        parts.append(
            f'<label class="chk"><input type="checkbox" name="{_esc(name)}" '
            f'value="{_esc(val)}"{checked}> {_esc(label)}</label>'
        )
    return "\n".join(parts)


def render_page(data: dict, filters: dict) -> str:
    """Renders the Option A HTML filter form and unified daily run cards."""
    tickers_html = _checkbox_group(
        "stock", [(t, t) for t in data["available_tickers"]], filters["stocks"]
    )
    if not tickers_html:
        tickers_html = '<span class="muted">No stocks logged yet</span>'

    pass_html = _checkbox_group(
        "pass_type", [(p, p) for p in PASS_TYPES], filters["pass_types"]
    )
    status_html = _checkbox_group(
        "status", [(s, s) for s in NODE_STATUSES], filters["statuses"]
    )
    bias_html = _checkbox_group(
        "bias", [(b, b) for b in BIAS_OPTIONS], filters["biases"]
    )
    outcome_html = _checkbox_group("outcome", OUTCOME_OPTIONS, filters["outcomes"])

    cards_html = []
    for day in data["days"]:
        pills = []
        for pass_name, st in day["pass_statuses"].items():
            pills.append(
                f'<span class="badge {_badge_class(st)}">{_esc(pass_name)}: {_esc(st)}</span>'
            )
        if not pills:
            pills.append('<span class="badge badge-neutral">logged</span>')

        node_rows = []
        for n in day["nodes"]:
            msg_text = n["message"] or ""
            err_text = n["error_detail"] or ""
            if msg_text and err_text:
                detail_html = f"{_esc(msg_text)}<div class=\"sub\">{_esc(err_text)}</div>"
            else:
                detail_html = _esc(err_text or msg_text)
            node_rows.append(
                "<tr>"
                f"<td>{_esc(n['pass_type'])}</td>"
                f"<td><strong>{_esc(n['node_name'])}</strong></td>"
                f"<td><span class=\"badge {_badge_class(n['status'])}\">{_esc(n['status'])}</span></td>"
                f"<td>{_esc(n['item_count'])}</td>"
                f"<td class=\"wrap\">{detail_html}</td>"
                f"<td class=\"muted\">{_esc(n['created_at'])}</td>"
                "</tr>"
            )
        nodes_section = (
            "<table><thead><tr>"
            "<th>Pass</th><th>Node</th><th>Status</th><th>Items</th><th>Message / Error</th><th>Time (UTC)</th>"
            "</tr></thead><tbody>"
            + ("".join(node_rows) if node_rows else '<tr><td colspan="6" class="muted">No node events match filter</td></tr>')
            + "</tbody></table>"
        )

        pick_rows = []
        for p in day["picks"]:
            ai_col = _esc(p["ai_decision"] or "-")
            if p.get("ai_note"):
                ai_col += f"<div class=\"sub\">{_esc(p['ai_note'])}</div>"
            ord_col = _esc(p["order_action"] or "-")
            if p.get("order_id"):
                ord_col += f"<div class=\"sub\">ID: {_esc(p['order_id'])}</div>"
            elif p.get("order_detail"):
                ord_col += f"<div class=\"sub\">{_esc(p['order_detail'])}</div>"
            price_str = f"${p['price']:.2f}" if p["price"] is not None else "-"
            gap_str = f"{p['gap_pct']:+.2f}%" if p["gap_pct"] is not None else "-"
            move_str = f"{p['move_3d_pct']:+.2f}%" if p["move_3d_pct"] is not None else "-"
            note_text = p.get("notes") or ""
            if p.get("catalyst"):
                note_text = f"{note_text} | {p['catalyst']}" if note_text else p["catalyst"]

            pick_rows.append(
                "<tr>"
                f"<td><strong>{_esc(p['ticker'])}</strong></td>"
                f"<td>{_esc(p['pass_type'])}</td>"
                f"<td>{_esc(p['track'])}</td>"
                f"<td>{price_str}</td>"
                f"<td>{gap_str} / {move_str}</td>"
                f"<td>{_esc(p['bias'])}</td>"
                f"<td class=\"wrap\">{ai_col}</td>"
                f"<td>{_esc(p['stop_info'])}<div class=\"sub\">{_esc(p['size_info'])}</div><div class=\"sub\">{_esc(p['targets_info'])}</div></td>"
                f"<td class=\"wrap\">{ord_col}</td>"
                f"<td class=\"wrap\">{_esc(note_text)}</td>"
                "</tr>"
            )
        picks_section = (
            "<table><thead><tr>"
            "<th>Ticker</th><th>Pass</th><th>Track</th><th>Price</th><th>Gap / 3D</th>"
            "<th>Bias</th><th>AI Eval</th><th>Stop / Size / Targets</th><th>Order</th><th>Notes &amp; Catalyst</th>"
            "</tr></thead><tbody>"
            + ("".join(pick_rows) if pick_rows else '<tr><td colspan="10" class="muted">No stock picks match filter</td></tr>')
            + "</tbody></table>"
        )

        cards_html.append(
            f'<section class="card">'
            f'<div class="card-head">'
            f'<div><h2>{_esc(day["run_date"])}</h2></div>'
            f'<div class="pills">{"".join(pills)} '
            f'<span class="badge badge-neutral">Nodes: {len(day["nodes"])}</span> '
            f'<span class="badge badge-neutral">Picks: {len(day["picks"])}</span></div>'
            f'</div>'
            f'<h3>Node Execution Status</h3>{nodes_section}'
            f'<h3>Evaluated &amp; Picked Stocks</h3>{picks_section}'
            f'</section>'
        )

    body_cards = (
        "\n".join(cards_html)
        if cards_html
        else '<section class="card"><p class="muted">No matching runs recorded yet.</p></section>'
    )
    totals = data["totals"]

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Aziz Stock Screener Logs</title>
  <style>
    :root {{
      --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #e2e8f0;
      --muted: #94a3b8; --accent: #38bdf8; --ok: #14532d; --ok-t: #86efac;
      --err: #7f1d1d; --err-t: #fca5a5; --warn: #78350f; --warn-t: #fde68a;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }}
    .wrap-page {{ max-width: 1400px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; margin-bottom: 16px; gap: 12px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    h3 {{ margin: 14px 0 8px; font-size: 14px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }}
    .stats {{ display: flex; gap: 12px; font-size: 13px; color: var(--muted); }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
    .filter-row {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; font-size: 13px; }}
    .filter-group {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; font-size: 13px; }}
    .group-label {{ min-width: 78px; color: var(--muted); font-weight: 600; }}
    .chk {{ display: inline-flex; align-items: center; gap: 4px; background: #0f172a; border: 1px solid var(--border); padding: 3px 8px; border-radius: 4px; cursor: pointer; }}
    input[type="date"], input[type="text"] {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 5px 8px; font-size: 13px; }}
    .btn {{ background: var(--accent); color: #0f172a; font-weight: 600; border: 0; border-radius: 4px; padding: 6px 14px; cursor: pointer; text-decoration: none; font-size: 13px; }}
    .btn-sec {{ background: transparent; color: var(--text); border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 6px; }}
    th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; }}
    .wrap {{ max-width: 340px; word-break: break-word; }}
    .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .muted {{ color: var(--muted); }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .badge-ok {{ background: var(--ok); color: var(--ok-t); }}
    .badge-err {{ background: var(--err); color: var(--err-t); }}
    .badge-warn {{ background: var(--warn); color: var(--warn-t); }}
    .badge-neutral {{ background: #334155; color: var(--text); }}
  </style>
</head>
<body>
  <div class="wrap-page">
    <header>
      <h1>Aziz Stock Screener - Execution &amp; Pick Logs</h1>
      <div class="stats">
        <span>Runs: {totals["runs"]}</span>
        <span>Stock Rows: {totals["picks"]}</span>
        <span>Orders: {totals["orders"]}</span>
        <span>Errors: {totals["errors"]}</span>
      </div>
    </header>

    <form class="card" method="get" action="/">
      <div class="filter-row">
        <label>From <input type="date" name="from" value="{_attr_esc(filters['date_from'])}"></label>
        <label>To <input type="date" name="to" value="{_attr_esc(filters['date_to'])}"></label>
        <label>Stock Search <input type="text" name="stock_q" placeholder="e.g. MCHP" value="{_attr_esc(filters['stock_q'])}"></label>
        <button class="btn" type="submit">Apply Filters</button>
        <a class="btn btn-sec" href="/">Reset</a>
      </div>
      <div class="filter-group"><span class="group-label">Pass</span>{pass_html}</div>
      <div class="filter-group"><span class="group-label">Status</span>{status_html}</div>
      <div class="filter-group"><span class="group-label">Bias</span>{bias_html}</div>
      <div class="filter-group"><span class="group-label">Outcome</span>{outcome_html}</div>
      <div class="filter-group"><span class="group-label">Stocks</span>{tickers_html}</div>
    </form>

    {body_cards}
  </div>
</body>
</html>"""


def create_app_handler(db_path: str):
    """Creates an HTTP request handler bound to `db_path`."""

    class LogUIHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/health":
                payload = json.dumps({"ok": True}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if parsed.path != "/":
                self.send_error(404, "Not Found")
                return

            filters = parse_filters(parsed.query)
            if not os.path.exists(db_path):
                conn = open_db(db_path)
            else:
                conn = sqlite3.connect(db_path, timeout=10.0)
                conn.row_factory = sqlite3.Row
            try:
                try:
                    data = query_dashboard(conn, filters)
                except sqlite3.OperationalError:
                    conn.close()
                    conn = open_db(db_path)
                    data = query_dashboard(conn, filters)
                body = render_page(data, filters).encode("utf-8")
            finally:
                conn.close()

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return LogUIHandler


def main() -> None:
    db_path = os.environ.get("AZIZ_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    conn = open_db(db_path)
    conn.close()
    server = ThreadingHTTPServer(("0.0.0.0", port), create_app_handler(db_path))
    print(f"Screener Log UI listening on http://0.0.0.0:{port} (db={db_path})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
