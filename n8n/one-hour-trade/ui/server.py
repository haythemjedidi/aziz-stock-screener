#!/usr/bin/env python3
"""
Lightweight SQLite Log & Active Trades Dashboard for The 1-Hour Trade Pipeline.

Serves a filterable HTML dashboard (form + checkboxes by pass, node status,
qualification status, scan match, outcome, trade state, and ticker) directly
from `/workspace/logs/one-hour-trade/one_hour_logs.db` using Python 3 stdlib only.
"""

import html
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DEFAULT_DB_PATH = "/workspace/logs/one-hour-trade/one_hour_logs.db"
DEFAULT_PORT = 5681

PASS_TYPES = ["pre_or_scan", "orb_entry", "manage_loop", "error"]
NODE_STATUSES = ["success", "error", "skipped"]
QUALIFICATION_STATUSES = ["QUALIFIED", "FILTERED OUT"]
SCAN_MATCHES = [
    "PRIMARY+SECONDARY",
    "PRIMARY (30x RVOL)",
    "SECONDARY (+6%)",
    "MANUAL",
]
OUTCOME_OPTIONS = [("ai_kept", "AI Kept"), ("ordered", "Order Submitted/Dry-Run")]
TRADE_STATES = ["OPEN", "CLOSED", "CANCELED"]


def open_db(db_path: str) -> sqlite3.Connection:
    """Opens SQLite database in WAL mode and ensures log and trade tables exist."""
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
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
            scan_match TEXT,
            price REAL,
            gain_pct REAL,
            gap_pct REAL,
            today_vol INTEGER,
            tod_rvol REAL,
            or_ready INTEGER,
            hod_15m REAL,
            pullback_low REAL,
            entry_stop REAL,
            entry_limit REAL,
            stop_loss REAL,
            risk_per_share REAL,
            rr_ratio REAL,
            next_resistance REAL,
            green_flags TEXT,
            red_flags TEXT,
            candles TEXT,
            size_info TEXT,
            status TEXT,
            rejection_reasons TEXT,
            ai_decision TEXT,
            ai_note TEXT,
            order_action TEXT,
            order_id TEXT,
            order_detail TEXT,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_date TEXT NOT NULL,
            symbol TEXT NOT NULL,
            entry_order_id TEXT,
            stop_order_id TEXT,
            client_order_id TEXT,
            qty INTEGER,
            entry_price REAL,
            initial_stop REAL,
            current_stop REAL,
            be_moved INTEGER DEFAULT 0,
            highest_hod REAL,
            next_resistance REAL,
            state TEXT NOT NULL,
            last_action TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_runs_date_pass ON runs(run_date, pass_type);
        CREATE INDEX IF NOT EXISTS idx_nodes_run_status ON node_events(run_id, status);
        CREATE INDEX IF NOT EXISTS idx_picks_date_ticker ON stock_picks(run_date, ticker);
        CREATE INDEX IF NOT EXISTS idx_trades_date_symbol ON trades(run_date, symbol);
        """
    )
    conn.commit()
    return conn


def parse_filters(query_string: str) -> dict:
    """Parses GET query string parameters into normalized filter values."""
    qs = parse_qs(query_string.lstrip("?"), keep_blank_values=False)
    raw_passes = qs.get("pass", []) + qs.get("pass_type", [])
    raw_stocks = qs.get("stock", []) + qs.get("ticker", [])
    raw_quals = qs.get("qual", []) + qs.get("qual_status", [])
    stock_q = (qs.get("stock_q") or qs.get("ticker_q") or [""])[0].strip().upper()
    return {
        "date_from": (qs.get("from") or [""])[0].strip(),
        "date_to": (qs.get("to") or [""])[0].strip(),
        "stock_q": stock_q,
        "stocks": sorted({s.strip().upper() for s in raw_stocks if s.strip()}),
        "pass_types": [p for p in dict.fromkeys(raw_passes) if p in PASS_TYPES],
        "statuses": [s for s in qs.get("status", []) if s in NODE_STATUSES],
        "qual_statuses": [q for q in raw_quals if q in QUALIFICATION_STATUSES],
        "scan_matches": [m for m in qs.get("scan_match", []) if m in SCAN_MATCHES],
        "outcomes": [o for o in qs.get("outcome", []) if o in ("ai_kept", "ordered")],
        "trade_states": [
            t.upper() for t in qs.get("trade_state", []) if t.upper() in TRADE_STATES
        ],
    }


def _date_clauses(column: str, filters: dict) -> tuple[list[str], list]:
    clauses: list[str] = []
    params: list = []
    if filters.get("date_from"):
        clauses.append(f"{column} >= ?")
        params.append(filters["date_from"])
    if filters.get("date_to"):
        clauses.append(f"{column} <= ?")
        params.append(filters["date_to"])
    return clauses, params


def _in_clause(column: str, values: list[str]) -> tuple[str, list]:
    placeholders = ",".join("?" for _ in values)
    return f"{column} IN ({placeholders})", list(values)


def query_dashboard_data(conn: sqlite3.Connection, filters: dict | None) -> dict:
    """Queries SQLite for matching daily runs, node events, stock picks, and trades."""
    f = filters or {}
    conn.row_factory = sqlite3.Row

    pick_tickers = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT ticker FROM stock_picks WHERE ticker IS NOT NULL AND ticker != ''"
        ).fetchall()
    }
    trade_tickers = {
        r[0]
        for r in conn.execute(
            "SELECT DISTINCT symbol FROM trades WHERE symbol IS NOT NULL AND symbol != ''"
        ).fetchall()
    }
    available_tickers = sorted(pick_tickers | trade_tickers)

    totals = {
        "runs": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
        "picks": conn.execute("SELECT COUNT(*) FROM stock_picks").fetchone()[0],
        "orders": conn.execute(
            "SELECT COUNT(*) FROM stock_picks WHERE order_action IN ('submitted', 'dry_run')"
        ).fetchone()[0],
        "errors": conn.execute(
            "SELECT COUNT(*) FROM node_events WHERE status = 'error'"
        ).fetchone()[0],
        "active_trades": conn.execute(
            "SELECT COUNT(*) FROM trades WHERE state = 'OPEN'"
        ).fetchone()[0],
        "trades": conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0],
    }

    pass_types = f.get("pass_types") or []
    statuses = f.get("statuses") or []
    stocks = f.get("stocks") or []
    stock_q = f.get("stock_q") or ""
    qual_statuses = f.get("qual_statuses") or []
    scan_matches = f.get("scan_matches") or []
    outcomes = f.get("outcomes") or []
    trade_states = f.get("trade_states") or []

    node_where, node_params = _date_clauses("run_date", f)
    if pass_types:
        c, p = _in_clause("pass_type", pass_types)
        node_where.append(c)
        node_params.extend(p)
    if statuses:
        c, p = _in_clause("status", statuses)
        node_where.append(c)
        node_params.extend(p)

    node_sql = "SELECT * FROM node_events"
    if node_where:
        node_sql += " WHERE " + " AND ".join(node_where)
    node_sql += " ORDER BY run_date DESC, id ASC"
    nodes = [dict(r) for r in conn.execute(node_sql, node_params).fetchall()]

    pick_where, pick_params = _date_clauses("run_date", f)
    if pass_types:
        c, p = _in_clause("pass_type", pass_types)
        pick_where.append(c)
        pick_params.extend(p)
    if stocks:
        c, p = _in_clause("ticker", stocks)
        pick_where.append(c)
        pick_params.extend(p)
    if stock_q:
        pick_where.append("ticker LIKE ?")
        pick_params.append(f"%{stock_q}%")
    if qual_statuses:
        c, p = _in_clause("status", qual_statuses)
        pick_where.append(c)
        pick_params.extend(p)
    if scan_matches:
        c, p = _in_clause("scan_match", scan_matches)
        pick_where.append(c)
        pick_params.extend(p)
    if "ai_kept" in outcomes:
        pick_where.append("ai_decision = 'kept'")
    if "ordered" in outcomes:
        pick_where.append("order_action IN ('submitted', 'dry_run')")

    pick_sql = "SELECT * FROM stock_picks"
    if pick_where:
        pick_sql += " WHERE " + " AND ".join(pick_where)
    pick_sql += " ORDER BY run_date DESC, id ASC"
    picks = [dict(r) for r in conn.execute(pick_sql, pick_params).fetchall()]

    run_where, run_params = _date_clauses("run_date", f)
    if pass_types:
        c, p = _in_clause("pass_type", pass_types)
        run_where.append(c)
        run_params.extend(p)
    run_sql = "SELECT * FROM runs"
    if run_where:
        run_sql += " WHERE " + " AND ".join(run_where)
    run_sql += " ORDER BY run_date DESC, id ASC"
    runs = [dict(r) for r in conn.execute(run_sql, run_params).fetchall()]

    trade_where, trade_params = _date_clauses("run_date", f)
    if stocks:
        c, p = _in_clause("symbol", stocks)
        trade_where.append(c)
        trade_params.extend(p)
    if stock_q:
        trade_where.append("symbol LIKE ?")
        trade_params.append(f"%{stock_q}%")
    if trade_states:
        c, p = _in_clause("state", trade_states)
        trade_where.append(c)
        trade_params.extend(p)
    trade_sql = "SELECT * FROM trades"
    if trade_where:
        trade_sql += " WHERE " + " AND ".join(trade_where)
    trade_sql += " ORDER BY run_date DESC, id DESC"
    trades = [dict(r) for r in conn.execute(trade_sql, trade_params).fetchall()]

    pick_dates = {p["run_date"] for p in picks}
    node_dates = {n["run_date"] for n in nodes}
    run_dates = {r["run_date"] for r in runs}
    trade_dates = {t["run_date"] for t in trades}

    has_strict_pick_filter = bool(qual_statuses or scan_matches or outcomes)
    has_ticker_filter = bool(stocks or stock_q)
    has_node_filter = bool(statuses)
    has_trade_filter = bool(trade_states)

    active_sets: list[set[str]] = []
    if pass_types:
        active_sets.append(run_dates | node_dates | pick_dates)
    if has_strict_pick_filter:
        active_sets.append(pick_dates)
    elif has_ticker_filter:
        active_sets.append(pick_dates | trade_dates)
    if has_node_filter:
        active_sets.append(node_dates)
    if has_trade_filter:
        active_sets.append(trade_dates)

    if active_sets:
        active_dates = active_sets[0].copy()
        for s in active_sets[1:]:
            active_dates &= s
    else:
        active_dates = run_dates | node_dates | pick_dates | trade_dates

    days = []
    for run_date in sorted(active_dates, reverse=True)[:60]:
        day_runs = [r for r in runs if r["run_date"] == run_date]
        day_nodes = [n for n in nodes if n["run_date"] == run_date]
        day_picks = [p for p in picks if p["run_date"] == run_date]
        day_trades = [t for t in trades if t["run_date"] == run_date]
        pass_statuses = {}
        for r in day_runs:
            pass_statuses[r["pass_type"]] = r["status"]
        days.append(
            {
                "run_date": run_date,
                "runs": day_runs,
                "nodes": day_nodes,
                "picks": day_picks,
                "trades": day_trades,
                "pass_statuses": pass_statuses,
            }
        )

    return {
        "available_tickers": available_tickers,
        "totals": totals,
        "trades": trades,
        "days": days,
    }


def _esc(val) -> str:
    if val is None or val == "":
        return "-"
    return html.escape(str(val), quote=True)


def _attr_esc(val) -> str:
    return html.escape(str(val or ""), quote=True)


def _fmt_price(val) -> str:
    if val is None:
        return "-"
    return f"${val:.2f}"


def _fmt_pct(val) -> str:
    if val is None:
        return "-"
    return f"{val:+.2f}%"


def _fmt_num(val, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{val:.2f}{suffix}"


def _badge_class(status: str) -> str:
    upper = str(status or "").upper()
    if upper in ("SUCCESS", "KEPT", "SUBMITTED", "QUALIFIED", "OPEN"):
        return "badge-ok"
    if upper in ("ERROR", "FILTERED OUT", "CANCELED", "CANCELLED", "REJECTED"):
        return "badge-err"
    if upper in ("SKIPPED", "DISCARDED", "NOT_RUN", "DRY_RUN", "CLOSED", "EXPIRED"):
        return "badge-warn"
    return "badge-neutral"


def _checkbox_group(name: str, items: list[tuple[str, str]], selected: list[str]) -> str:
    parts = []
    selected_set = set(selected)
    for val, label in items:
        checked = " checked" if val in selected_set else ""
        parts.append(
            f'<label class="chk"><input type="checkbox" name="{_esc(name)}" '
            f'value="{_attr_esc(val)}"{checked}> {_esc(label)}</label>'
        )
    return "\n".join(parts)


def _render_trades_table(trades: list[dict]) -> str:
    trade_rows = []
    for t in trades:
        be_label = "Yes" if t.get("be_moved") else "No"
        order_ids = []
        if t.get("entry_order_id"):
            order_ids.append(f"Entry: {_esc(t['entry_order_id'])}")
        if t.get("stop_order_id"):
            order_ids.append(f"Stop: {_esc(t['stop_order_id'])}")
        if t.get("client_order_id"):
            order_ids.append(f"Client: {_esc(t['client_order_id'])}")
        order_ids_html = (
            order_ids[0] + "".join(f'<div class="sub">{oid}</div>' for oid in order_ids[1:])
            if order_ids
            else "-"
        )

        trade_rows.append(
            "<tr>"
            f"<td>{_esc(t.get('run_date'))}</td>"
            f"<td><strong>{_esc(t.get('symbol'))}</strong></td>"
            f"<td><span class=\"badge {_badge_class(t.get('state') or '')}\">{_esc(t.get('state'))}</span></td>"
            f"<td>{_esc(t.get('qty'))}</td>"
            f"<td>{_fmt_price(t.get('entry_price'))}</td>"
            f"<td>{_fmt_price(t.get('initial_stop'))}</td>"
            f"<td><strong>{_fmt_price(t.get('current_stop'))}</strong></td>"
            f"<td>{be_label}</td>"
            f"<td>{_fmt_price(t.get('highest_hod'))}</td>"
            f"<td>{_fmt_price(t.get('next_resistance'))}</td>"
            f"<td class=\"wrap\">{_esc(t.get('last_action'))}</td>"
            f"<td class=\"wrap\">{order_ids_html}</td>"
            f"<td class=\"muted\">{_esc(t.get('updated_at'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Date</th><th>Symbol</th><th>State</th><th>Qty</th><th>Entry</th>"
        "<th>Init Stop</th><th>Curr Stop</th><th>BE Moved</th><th>Highest HOD</th>"
        "<th>Next Res</th><th>Last Action</th><th>Order IDs</th><th>Updated (UTC)</th>"
        "</tr></thead><tbody>"
        + (
            "".join(trade_rows)
            if trade_rows
            else '<tr><td colspan="13" class="muted">No trades match filter</td></tr>'
        )
        + "</tbody></table>"
    )


def render_dashboard_html(data: dict, filters: dict | None = None) -> str:
    """Renders the filterable HTML dashboard for 1-hour trade runs, picks, and active trades."""
    f = filters or {}
    tickers_html = _checkbox_group(
        "stock", [(t, t) for t in data.get("available_tickers", [])], f.get("stocks", [])
    )
    if not tickers_html:
        tickers_html = '<span class="muted">No stocks logged yet</span>'

    pass_html = _checkbox_group(
        "pass", [(p, p) for p in PASS_TYPES], f.get("pass_types", [])
    )
    status_html = _checkbox_group(
        "status", [(s, s) for s in NODE_STATUSES], f.get("statuses", [])
    )
    qual_html = _checkbox_group(
        "qual", [(q, q) for q in QUALIFICATION_STATUSES], f.get("qual_statuses", [])
    )
    scan_html = _checkbox_group(
        "scan_match", [(m, m) for m in SCAN_MATCHES], f.get("scan_matches", [])
    )
    outcome_html = _checkbox_group("outcome", OUTCOME_OPTIONS, f.get("outcomes", []))
    trade_state_html = _checkbox_group(
        "trade_state", [(s, s) for s in TRADE_STATES], f.get("trade_states", [])
    )

    trades_table_html = _render_trades_table(data.get("trades", []))

    cards_html = []
    for day in data.get("days", []):
        pills = []
        for pass_name, st in day.get("pass_statuses", {}).items():
            pills.append(
                f'<span class="badge {_badge_class(st)}">{_esc(pass_name)}: {_esc(st)}</span>'
            )
        if not pills:
            pills.append('<span class="badge badge-neutral">logged</span>')

        node_rows = []
        for n in day.get("nodes", []):
            msg_text = n.get("message") or ""
            err_text = n.get("error_detail") or ""
            if msg_text and err_text:
                detail_html = f'{_esc(msg_text)}<div class="sub">{_esc(err_text)}</div>'
            else:
                detail_html = _esc(err_text or msg_text)
            node_rows.append(
                "<tr>"
                f"<td>{_esc(n.get('pass_type'))}</td>"
                f"<td><strong>{_esc(n.get('node_name'))}</strong></td>"
                f"<td><span class=\"badge {_badge_class(n.get('status') or '')}\">{_esc(n.get('status'))}</span></td>"
                f"<td>{_esc(n.get('item_count'))}</td>"
                f"<td class=\"wrap\">{detail_html}</td>"
                f"<td class=\"muted\">{_esc(n.get('created_at'))}</td>"
                "</tr>"
            )
        nodes_section = (
            "<table><thead><tr>"
            "<th>Pass</th><th>Node</th><th>Status</th><th>Items</th><th>Message / Error</th><th>Time (UTC)</th>"
            "</tr></thead><tbody>"
            + (
                "".join(node_rows)
                if node_rows
                else '<tr><td colspan="6" class="muted">No node events match filter</td></tr>'
            )
            + "</tbody></table>"
        )

        pick_rows = []
        for p in day.get("picks", []):
            ai_col = _esc(p.get("ai_decision") or "-")
            if p.get("ai_note"):
                ai_col += f'<div class="sub">{_esc(p["ai_note"])}</div>'

            ord_col = _esc(p.get("order_action") or "-")
            if p.get("order_id"):
                ord_col += f'<div class="sub">ID: {_esc(p["order_id"])}</div>'
            if p.get("order_detail"):
                ord_col += f'<div class="sub">{_esc(p["order_detail"])}</div>'

            or_label = (
                "OR Ready"
                if p.get("or_ready") == 1
                else ("Pre-OR" if p.get("or_ready") == 0 else "-")
            )
            vol_val = f"{p['today_vol']:,}" if p.get("today_vol") is not None else "-"
            rvol_val = _fmt_num(p.get("tod_rvol"), "x")

            levels_html = (
                f"HOD {_fmt_price(p.get('hod_15m'))} / PB {_fmt_price(p.get('pullback_low'))}"
                f"<div class=\"sub\">Entry {_fmt_price(p.get('entry_stop'))} - {_fmt_price(p.get('entry_limit'))}</div>"
                f"<div class=\"sub\">Stop {_fmt_price(p.get('stop_loss'))} | R:R {_fmt_num(p.get('rr_ratio'))} | Res {_fmt_price(p.get('next_resistance'))}</div>"
            )

            flags_parts = []
            if p.get("green_flags"):
                flags_parts.append(f"+ {_esc(p['green_flags'])}")
            if p.get("red_flags"):
                flags_parts.append(f"- {_esc(p['red_flags'])}")
            if p.get("candles"):
                flags_parts.append(f"Candles: {_esc(p['candles'])}")
            if p.get("rejection_reasons"):
                flags_parts.append(f"Reject: {_esc(p['rejection_reasons'])}")
            flags_html = (
                flags_parts[0] + "".join(f'<div class="sub">{part}</div>' for part in flags_parts[1:])
                if flags_parts
                else "-"
            )

            status_val = p.get("status") or "-"
            status_html = (
                f'<span class="badge {_badge_class(status_val)}">{_esc(status_val)}</span>'
                f'<div class="sub">{_esc(p.get("size_info"))}</div>'
            )

            pick_rows.append(
                "<tr>"
                f"<td><strong>{_esc(p.get('ticker'))}</strong></td>"
                f"<td>{_esc(p.get('pass_type'))}</td>"
                f"<td>{_esc(p.get('scan_match'))}</td>"
                f"<td>{_fmt_price(p.get('price'))}<div class=\"sub\">Gain {_fmt_pct(p.get('gain_pct'))} | Gap {_fmt_pct(p.get('gap_pct'))}</div></td>"
                f"<td>{vol_val}<div class=\"sub\">RVOL {rvol_val} | {or_label}</div></td>"
                f"<td class=\"wrap\">{levels_html}</td>"
                f"<td class=\"wrap\">{flags_html}</td>"
                f"<td>{status_html}</td>"
                f"<td class=\"wrap\">{ai_col}</td>"
                f"<td class=\"wrap\">{ord_col}</td>"
                "</tr>"
            )
        picks_section = (
            "<table><thead><tr>"
            "<th>Ticker</th><th>Pass</th><th>Scan Match</th><th>Price / Move</th>"
            "<th>Volume / OR</th><th>Trade Levels</th><th>Flags &amp; Notes</th>"
            "<th>Status / Size</th><th>AI Eval</th><th>Order</th>"
            "</tr></thead><tbody>"
            + (
                "".join(pick_rows)
                if pick_rows
                else '<tr><td colspan="10" class="muted">No stock picks match filter</td></tr>'
            )
            + "</tbody></table>"
        )

        cards_html.append(
            f'<section class="card">'
            f'<div class="card-head">'
            f'<div><h2>{_esc(day["run_date"])}</h2></div>'
            f'<div class="pills">{"".join(pills)} '
            f'<span class="badge badge-neutral">Nodes: {len(day.get("nodes", []))}</span> '
            f'<span class="badge badge-neutral">Picks: {len(day.get("picks", []))}</span> '
            f'<span class="badge badge-neutral">Trades: {len(day.get("trades", []))}</span></div>'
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
    totals = data.get("totals", {})

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>1-Hour Trade Pipeline Logs</title>
  <style>
    :root {{
      --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #e2e8f0;
      --muted: #94a3b8; --accent: #38bdf8; --ok: #14532d; --ok-t: #86efac;
      --err: #7f1d1d; --err-t: #fca5a5; --warn: #78350f; --warn-t: #fde68a;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }}
    .wrap-page {{ max-width: 1480px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; margin-bottom: 16px; gap: 12px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    h3 {{ margin: 14px 0 8px; font-size: 14px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }}
    .stats {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 13px; color: var(--muted); }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; }}
    .filter-row {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; font-size: 13px; }}
    .filter-group {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; font-size: 13px; }}
    .group-label {{ min-width: 110px; color: var(--muted); font-weight: 600; }}
    .chk {{ display: inline-flex; align-items: center; gap: 4px; background: #0f172a; border: 1px solid var(--border); padding: 3px 8px; border-radius: 4px; cursor: pointer; }}
    input[type="date"], input[type="text"] {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 5px 8px; font-size: 13px; }}
    .btn {{ background: var(--accent); color: #0f172a; font-weight: 600; border: 0; border-radius: 4px; padding: 6px 14px; cursor: pointer; text-decoration: none; font-size: 13px; }}
    .btn-sec {{ background: transparent; color: var(--text); border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 6px; }}
    th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; }}
    .wrap {{ max-width: 320px; word-break: break-word; }}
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
      <h1>The 1-Hour Trade - Execution &amp; Active Trades Dashboard</h1>
      <div class="stats">
        <span>Runs: {totals.get("runs", 0)}</span>
        <span>Stock Rows: {totals.get("picks", 0)}</span>
        <span>Orders: {totals.get("orders", 0)}</span>
        <span>Active Trades: {totals.get("active_trades", 0)}</span>
        <span>Errors: {totals.get("errors", 0)}</span>
      </div>
    </header>

    <form class="card" method="get" action="/">
      <div class="filter-row">
        <label>From <input type="date" name="from" value="{_attr_esc(f.get('date_from', ''))}"></label>
        <label>To <input type="date" name="to" value="{_attr_esc(f.get('date_to', ''))}"></label>
        <label>Stock Search <input type="text" name="stock_q" placeholder="e.g. NVDA" value="{_attr_esc(f.get('stock_q', ''))}"></label>
        <button class="btn" type="submit">Apply Filters</button>
        <a class="btn btn-sec" href="/">Reset</a>
      </div>
      <div class="filter-group"><span class="group-label">Pass</span>{pass_html}</div>
      <div class="filter-group"><span class="group-label">Node Status</span>{status_html}</div>
      <div class="filter-group"><span class="group-label">Qualification</span>{qual_html}</div>
      <div class="filter-group"><span class="group-label">Scan Match</span>{scan_html}</div>
      <div class="filter-group"><span class="group-label">Outcome</span>{outcome_html}</div>
      <div class="filter-group"><span class="group-label">Trade State</span>{trade_state_html}</div>
      <div class="filter-group"><span class="group-label">Tickers</span>{tickers_html}</div>
    </form>

    <section class="card">
      <div class="card-head">
        <div><h2>Active Trades &amp; Stop-Advance</h2></div>
        <div class="pills">
          <span class="badge badge-neutral">Matching Trades: {len(data.get("trades", []))}</span>
          <span class="badge badge-ok">Open: {totals.get("active_trades", 0)}</span>
        </div>
      </div>
      {trades_table_html}
    </section>

    {body_cards}
  </div>
</body>
</html>"""


def create_app_handler(db_path: str):
    """Creates an HTTP request handler bound to `db_path`."""

    class OneHourLogUIHandler(BaseHTTPRequestHandler):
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
                    data = query_dashboard_data(conn, filters)
                except sqlite3.OperationalError:
                    conn.close()
                    conn = open_db(db_path)
                    data = query_dashboard_data(conn, filters)
                body = render_dashboard_html(data, filters).encode("utf-8")
            finally:
                conn.close()

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return OneHourLogUIHandler


def create_server(db_path: str, port: int) -> ThreadingHTTPServer:
    """Initializes the SQLite schema if needed and returns a bound ThreadingHTTPServer."""
    if db_path != ":memory:":
        conn = open_db(db_path)
        conn.close()
    return ThreadingHTTPServer(("0.0.0.0", port), create_app_handler(db_path))


def main() -> None:
    db_path = os.environ.get("ONE_HOUR_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH
    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    server = create_server(db_path, port)
    print(f"1-Hour Trade UI listening on http://0.0.0.0:{port} (db={db_path})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
