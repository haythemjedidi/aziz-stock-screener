#!/usr/bin/env python3
"""
Lightweight SQLite Log & Positions Dashboard for the FBPA Swing n8n Pipeline.

Serves a filterable HTML dashboard (form + checkboxes by pass, node status,
evaluation role, action, order status, position state, date range, and ticker)
directly from `/workspace/logs/fbpa-swing/fbpa_logs.db` using Python 3.12 stdlib only.
"""

from __future__ import annotations

import html
import json
import os
import sqlite3
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

DEFAULT_DB_PATH = "/workspace/logs/fbpa-swing/fbpa_logs.db"
DEFAULT_PORT = 5682

PASS_TYPES = ["eval_1605", "exec_0931", "error"]
NODE_STATUSES = ["success", "error", "skipped"]
EVAL_ROLES = ["held", "candidate"]
EVAL_ACTIONS = ["Buy", "TopUp", "Hold", "Sell", "Wait"]
ORDER_STATUSES = ["PENDING", "DRY_RUN", "SUBMITTED", "FILLED", "EXPIRED", "ERROR"]
POSITION_STATES = ["OPEN", "CLOSED"]

_ACTION_BY_LOWER = {a.lower(): a for a in EVAL_ACTIONS}

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_date TEXT NOT NULL,
    pass_type TEXT NOT NULL,
    execution_id TEXT,
    mode TEXT,
    universe TEXT,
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

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
    run_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    role TEXT,
    rank INTEGER,
    close_px REAL,
    r_1d_pct REAL,
    r_spy_1d_pct REAL,
    rvol REAL,
    r_exc_5d REAL,
    ar_t REAL,
    q_t REAL,
    source_role TEXT,
    specificity REAL,
    p_mkt_t REAL,
    delta_misprice REAL,
    u_hat REAL,
    u_tilde REAL,
    e_hat REAL,
    e_min REAL,
    action TEXT,
    target_weight REAL,
    planned_shares INTEGER,
    days_held INTEGER,
    used_fallback INTEGER DEFAULT 0,
    rationale TEXT,
    claims_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    state TEXT NOT NULL,
    entry_date TEXT NOT NULL,
    shares INTEGER NOT NULL,
    entry_avg_price REAL NOT NULL,
    entry_cost_total REAL,
    entry_atr REAL,
    peak_close REAL,
    stop_order_id TEXT,
    current_stop REAL,
    stop_loss_pct REAL DEFAULT 0.0,
    stop_atr_mult REAL DEFAULT 0.0,
    trailing_stop INTEGER DEFAULT 0,
    days_held INTEGER DEFAULT 0,
    exit_date TEXT,
    exit_price REAL,
    exit_reason TEXT,
    net_pnl REAL,
    last_card_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS orders (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER REFERENCES runs(id) ON DELETE CASCADE,
    run_date TEXT NOT NULL,
    target_exec_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    action TEXT NOT NULL,
    side TEXT NOT NULL,
    rank INTEGER DEFAULT 0,
    planned_shares INTEGER NOT NULL,
    filled_shares INTEGER,
    fill_price REAL,
    stop_price REAL,
    trailing_stop INTEGER DEFAULT 0,
    stop_loss_pct REAL DEFAULT 0.0,
    stop_atr_mult REAL DEFAULT 0.0,
    client_order_id TEXT,
    alpaca_order_id TEXT,
    stop_order_id TEXT,
    status TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_date_pass ON runs(run_date, pass_type);
CREATE INDEX IF NOT EXISTS idx_nodes_run_status ON node_events(run_id, status);
CREATE INDEX IF NOT EXISTS idx_eval_date_symbol ON evaluations(run_date, symbol);
CREATE INDEX IF NOT EXISTS idx_positions_state_symbol ON positions(state, symbol);
CREATE INDEX IF NOT EXISTS idx_orders_status_target ON orders(status, target_exec_date);
CREATE INDEX IF NOT EXISTS idx_orders_date_symbol ON orders(run_date, symbol);
"""


def open_db(db_path: str) -> sqlite3.Connection:
    """Opens SQLite database in WAL mode and ensures FBPA log and position tables exist."""
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    conn.executescript(_SCHEMA_SQL)
    conn.commit()
    return conn


def _dedup_valid(values: list[str], allowed: list[str], normalize=None) -> list[str]:
    allowed_set = set(allowed)
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        val = normalize(raw) if normalize else raw.strip()
        if val in allowed_set and val not in seen:
            seen.add(val)
            result.append(val)
    return result


def parse_filters(query_string: str) -> dict:
    """Parses GET query string parameters into normalized FBPA dashboard filters."""
    qs = parse_qs(query_string.lstrip("?"), keep_blank_values=False)
    raw_passes = qs.get("pass", []) + qs.get("pass_type", [])
    raw_tickers = qs.get("ticker", []) + qs.get("stock", []) + qs.get("symbol", [])
    ticker_q = (qs.get("ticker_q") or qs.get("stock_q") or [""])[0].strip().upper()
    return {
        "date_from": (qs.get("from") or [""])[0].strip(),
        "date_to": (qs.get("to") or [""])[0].strip(),
        "ticker_q": ticker_q,
        "tickers": sorted({t.strip().upper() for t in raw_tickers if t.strip()}),
        "pass_types": _dedup_valid(raw_passes, PASS_TYPES),
        "statuses": _dedup_valid(qs.get("status", []), NODE_STATUSES, lambda s: s.strip().lower()),
        "roles": _dedup_valid(qs.get("role", []), EVAL_ROLES, lambda s: s.strip().lower()),
        "actions": _dedup_valid(
            qs.get("action", []),
            EVAL_ACTIONS,
            lambda s: _ACTION_BY_LOWER.get(s.strip().lower(), ""),
        ),
        "order_statuses": _dedup_valid(
            qs.get("order_status", []), ORDER_STATUSES, lambda s: s.strip().upper()
        ),
        "position_states": _dedup_valid(
            qs.get("position_state", []), POSITION_STATES, lambda s: s.strip().upper()
        ),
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


def _ticker_clauses(column: str, tickers: list[str], ticker_q: str) -> tuple[list[str], list]:
    clauses: list[str] = []
    params: list = []
    if tickers:
        c, p = _in_clause(column, tickers)
        clauses.append(c)
        params.extend(p)
    if ticker_q:
        clauses.append(f"{column} LIKE ?")
        params.append(f"%{ticker_q}%")
    return clauses, params


def _query_rows(conn: sqlite3.Connection, sql: str, where: list[str], params: list, order_by: str) -> list[dict]:
    if where:
        sql += " WHERE " + " AND ".join(where)
    sql += " " + order_by
    return [dict(r) for r in conn.execute(sql, params).fetchall()]


def query_dashboard(conn: sqlite3.Connection, filters: dict | None = None) -> dict:
    """Queries SQLite for KPI totals, positions, orders, evaluations, and daily node events."""
    f = filters or {}
    conn.row_factory = sqlite3.Row

    ticker_sets = [
        {
            r[0]
            for r in conn.execute(
                f"SELECT DISTINCT symbol FROM {tbl} WHERE symbol IS NOT NULL AND symbol != ''"
            ).fetchall()
        }
        for tbl in ("evaluations", "positions", "orders")
    ]
    available_tickers = sorted(set().union(*ticker_sets))

    totals = {
        "runs": conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0],
        "evaluations": conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0],
        "open_positions": conn.execute(
            "SELECT COUNT(*) FROM positions WHERE state = 'OPEN'"
        ).fetchone()[0],
        "closed_trades": conn.execute(
            "SELECT COUNT(*) FROM positions WHERE state = 'CLOSED'"
        ).fetchone()[0],
        "closed_net_pnl": float(
            conn.execute(
                "SELECT COALESCE(SUM(net_pnl), 0.0) FROM positions WHERE state = 'CLOSED'"
            ).fetchone()[0]
            or 0.0
        ),
        "errors": conn.execute(
            "SELECT COUNT(*) FROM node_events WHERE status = 'error'"
        ).fetchone()[0],
        "orders": conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0],
        "pending_orders": conn.execute(
            "SELECT COUNT(*) FROM orders WHERE status = 'PENDING'"
        ).fetchone()[0],
    }

    pass_types = f.get("pass_types") or []
    statuses = f.get("statuses") or []
    roles = f.get("roles") or []
    actions = f.get("actions") or []
    order_statuses = f.get("order_statuses") or []
    position_states = f.get("position_states") or []
    tickers = f.get("tickers") or []
    ticker_q = f.get("ticker_q") or ""

    # Runs
    run_where, run_params = _date_clauses("run_date", f)
    if pass_types:
        c, p = _in_clause("pass_type", pass_types)
        run_where.append(c)
        run_params.extend(p)
    if statuses:
        c, p = _in_clause("status", statuses)
        run_where.append(c)
        run_params.extend(p)
    runs = _query_rows(
        conn, "SELECT * FROM runs", run_where, run_params, "ORDER BY run_date DESC, id ASC"
    )

    # Node events
    node_where, node_params = _date_clauses("run_date", f)
    if pass_types:
        c, p = _in_clause("pass_type", pass_types)
        node_where.append(c)
        node_params.extend(p)
    if statuses:
        c, p = _in_clause("status", statuses)
        node_where.append(c)
        node_params.extend(p)
    node_events = _query_rows(
        conn,
        "SELECT * FROM node_events",
        node_where,
        node_params,
        "ORDER BY run_date DESC, id ASC",
    )

    # Evaluations (join runs when pass_types filter is set)
    eval_where, eval_params = _date_clauses("e.run_date", f)
    tc, tp = _ticker_clauses("e.symbol", tickers, ticker_q)
    eval_where.extend(tc)
    eval_params.extend(tp)
    if roles:
        c, p = _in_clause("e.role", roles)
        eval_where.append(c)
        eval_params.extend(p)
    if actions:
        c, p = _in_clause("e.action", actions)
        eval_where.append(c)
        eval_params.extend(p)
    if pass_types:
        c, p = _in_clause("r.pass_type", pass_types)
        eval_where.append(c)
        eval_params.extend(p)
    evaluations = _query_rows(
        conn,
        "SELECT e.* FROM evaluations e LEFT JOIN runs r ON e.run_id = r.id",
        eval_where,
        eval_params,
        "ORDER BY e.run_date DESC, CASE WHEN e.role = 'held' THEN 0 ELSE 1 END ASC, COALESCE(e.rank, 999999) ASC, e.id ASC",
    )

    # Orders
    ord_where, ord_params = _date_clauses("run_date", f)
    tc, tp = _ticker_clauses("symbol", tickers, ticker_q)
    ord_where.extend(tc)
    ord_params.extend(tp)
    if actions:
        c, p = _in_clause("action", actions)
        ord_where.append(c)
        ord_params.extend(p)
    if order_statuses:
        c, p = _in_clause("status", order_statuses)
        ord_where.append(c)
        ord_params.extend(p)
    orders = _query_rows(
        conn, "SELECT * FROM orders", ord_where, ord_params, "ORDER BY run_date DESC, id DESC"
    )

    # Positions
    pos_where: list[str] = []
    pos_params: list = []
    if f.get("date_from"):
        pos_where.append("(exit_date IS NULL OR exit_date >= ?)")
        pos_params.append(f["date_from"])
    if f.get("date_to"):
        pos_where.append("entry_date <= ?")
        pos_params.append(f["date_to"])
    tc, tp = _ticker_clauses("symbol", tickers, ticker_q)
    pos_where.extend(tc)
    pos_params.extend(tp)
    if position_states:
        c, p = _in_clause("state", position_states)
        pos_where.append(c)
        pos_params.extend(p)
    positions = _query_rows(
        conn,
        "SELECT * FROM positions",
        pos_where,
        pos_params,
        "ORDER BY CASE WHEN state = 'OPEN' THEN 0 ELSE 1 END ASC, entry_date DESC, id DESC",
    )

    run_dates = {r["run_date"] for r in runs}
    node_dates = {n["run_date"] for n in node_events}
    eval_dates = {e["run_date"] for e in evaluations}
    order_dates = {o["run_date"] for o in orders}

    active_sets: list[set[str]] = []
    if pass_types:
        active_sets.append(run_dates | node_dates)
    if statuses:
        active_sets.append(node_dates | run_dates)
    if roles or actions:
        active_sets.append(eval_dates)
    if tickers or ticker_q:
        active_sets.append(eval_dates | order_dates)

    if active_sets:
        active_dates = active_sets[0].copy()
        for s in active_sets[1:]:
            active_dates &= s
    else:
        active_dates = run_dates | node_dates | eval_dates

    days = []
    for run_date in sorted(active_dates, reverse=True)[:60]:
        day_runs = [r for r in runs if r["run_date"] == run_date]
        day_nodes = [n for n in node_events if n["run_date"] == run_date]
        day_evals = [e for e in evaluations if e["run_date"] == run_date]
        pass_statuses = {r["pass_type"]: r["status"] for r in day_runs}
        days.append(
            {
                "run_date": run_date,
                "runs": day_runs,
                "node_events": day_nodes,
                "evaluations": day_evals,
                "pass_statuses": pass_statuses,
            }
        )

    return {
        "available_tickers": available_tickers,
        "totals": totals,
        "positions": positions,
        "orders": orders,
        "evaluations": evaluations,
        "node_events": node_events,
        "runs": runs,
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
    return f"${float(val):.2f}"


def _fmt_signed_price(val) -> str:
    if val is None:
        return "-"
    num = float(val)
    sign = "+" if num >= 0 else "-"
    return f"{sign}${abs(num):.2f}"


def _fmt_pct(val) -> str:
    if val is None:
        return "-"
    return f"{float(val):+.2f}%"


def _fmt_num(val, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "-"
    return f"{float(val):.{decimals}f}{suffix}"


def _badge_class(status: str) -> str:
    upper = str(status or "").upper()
    if upper in ("SUCCESS", "OPEN", "FILLED", "BUY", "TOPUP"):
        return "badge-ok"
    if upper in ("ERROR", "SELL", "EXPIRED"):
        return "badge-err"
    if upper in ("SKIPPED", "WAIT", "DRY_RUN", "PENDING", "SUBMITTED", "CLOSED"):
        return "badge-warn"
    return "badge-neutral"


def _checkbox_group(name: str, items: list[tuple[str, str]], selected: list[str]) -> str:
    parts = []
    selected_set = set(selected)
    for val, label in items:
        checked = " checked" if val in selected_set else ""
        parts.append(
            f'<label class="chk"><input type="checkbox" name="{_attr_esc(name)}" '
            f'value="{_attr_esc(val)}"{checked}> {_esc(label)}</label>'
        )
    return "\n".join(parts)


def _render_positions_table(positions: list[dict]) -> str:
    rows = []
    for p in positions:
        stop_cfg_parts = []
        if p.get("stop_loss_pct"):
            stop_cfg_parts.append(f"{float(p['stop_loss_pct']):.1f}%")
        if p.get("stop_atr_mult"):
            stop_cfg_parts.append(f"{float(p['stop_atr_mult']):.1f}x ATR")
        if p.get("trailing_stop"):
            stop_cfg_parts.append("Trailing")
        stop_cfg = ", ".join(stop_cfg_parts) if stop_cfg_parts else "Off"

        pnl = p.get("net_pnl")
        pnl_cls = ""
        if pnl is not None:
            pnl_cls = "pos-num" if float(pnl) >= 0 else "neg-num"

        rows.append(
            "<tr>"
            f"<td><strong>{_esc(p.get('symbol'))}</strong></td>"
            f"<td><span class=\"badge {_badge_class(p.get('state') or '')}\">{_esc(p.get('state'))}</span></td>"
            f"<td>{_esc(p.get('entry_date'))}</td>"
            f"<td>{_esc(p.get('shares'))}</td>"
            f"<td>{_fmt_price(p.get('entry_avg_price'))}</td>"
            f"<td>{_fmt_price(p.get('peak_close'))}</td>"
            f"<td><strong>{_fmt_price(p.get('current_stop'))}</strong>"
            f"<div class=\"sub\">{_esc(stop_cfg)}</div></td>"
            f"<td>{_esc(p.get('days_held'))}</td>"
            f"<td>{_esc(p.get('exit_date'))}</td>"
            f"<td>{_fmt_price(p.get('exit_price'))}</td>"
            f"<td class=\"wrap\">{_esc(p.get('exit_reason'))}</td>"
            f"<td class=\"{pnl_cls}\"><strong>{_fmt_signed_price(pnl)}</strong></td>"
            f"<td class=\"muted\">{_esc(p.get('updated_at'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Symbol</th><th>State</th><th>Entry Date</th><th>Shares</th>"
        "<th>Entry Avg</th><th>Peak Close</th><th>Current Stop</th><th>Days Held</th>"
        "<th>Exit Date</th><th>Exit Price</th><th>Exit Reason</th><th>Net P&amp;L</th><th>Updated (UTC)</th>"
        "</tr></thead><tbody>"
        + (
            "".join(rows)
            if rows
            else '<tr><td colspan="13" class="muted">No positions match filter</td></tr>'
        )
        + "</tbody></table>"
    )


def _render_orders_table(orders: list[dict]) -> str:
    rows = []
    for o in orders:
        id_parts = []
        if o.get("client_order_id"):
            id_parts.append(f"Client: {_esc(o['client_order_id'])}")
        if o.get("alpaca_order_id"):
            id_parts.append(f"Alpaca: {_esc(o['alpaca_order_id'])}")
        if o.get("stop_order_id"):
            id_parts.append(f"Stop: {_esc(o['stop_order_id'])}")
        ids_html = (
            id_parts[0] + "".join(f'<div class="sub">{part}</div>' for part in id_parts[1:])
            if id_parts
            else "-"
        )
        filled_txt = str(o["filled_shares"]) if o.get("filled_shares") is not None else "-"
        rows.append(
            "<tr>"
            f"<td>{_esc(o.get('run_date'))}</td>"
            f"<td>{_esc(o.get('target_exec_date'))}</td>"
            f"<td><strong>{_esc(o.get('symbol'))}</strong></td>"
            f"<td><span class=\"badge {_badge_class(o.get('action') or '')}\">{_esc(o.get('action'))}</span></td>"
            f"<td>{_esc(o.get('side'))}</td>"
            f"<td>{_esc(o.get('rank'))}</td>"
            f"<td>{_esc(o.get('planned_shares'))} / {filled_txt}</td>"
            f"<td>{_fmt_price(o.get('fill_price'))}</td>"
            f"<td>{_fmt_price(o.get('stop_price'))}</td>"
            f"<td><span class=\"badge {_badge_class(o.get('status') or '')}\">{_esc(o.get('status'))}</span></td>"
            f"<td class=\"wrap\">{ids_html}</td>"
            f"<td class=\"wrap\">{_esc(o.get('detail'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Signal Date</th><th>Exec Date</th><th>Symbol</th><th>Action</th><th>Side</th>"
        "<th>Rank</th><th>Plan / Fill</th><th>Fill Price</th><th>Stop Price</th>"
        "<th>Status</th><th>Order IDs</th><th>Detail</th>"
        "</tr></thead><tbody>"
        + (
            "".join(rows)
            if rows
            else '<tr><td colspan="12" class="muted">No orders match filter</td></tr>'
        )
        + "</tbody></table>"
    )


def _render_evaluations_table(evaluations: list[dict]) -> str:
    rows = []
    for e in evaluations:
        fb_tag = '<div class="sub">fallback</div>' if e.get("used_fallback") else ""
        weight_txt = _fmt_num(e.get("target_weight"), 2)
        shares_txt = str(e["planned_shares"]) if e.get("planned_shares") is not None else "-"
        rows.append(
            "<tr>"
            f"<td><strong>{_esc(e.get('symbol'))}</strong></td>"
            f"<td>{_esc(e.get('role'))}</td>"
            f"<td>{_esc(e.get('rank'))}</td>"
            f"<td>{_fmt_price(e.get('close_px'))}"
            f"<div class=\"sub\">1D {_fmt_pct(e.get('r_1d_pct'))} | RVOL {_fmt_num(e.get('rvol'), 2, 'x')}</div></td>"
            f"<td>{_fmt_num(e.get('q_t'), 3)}</td>"
            f"<td>{_fmt_num(e.get('p_mkt_t'), 3)}</td>"
            f"<td>{_fmt_num(e.get('delta_misprice'), 3)}</td>"
            f"<td>{_fmt_num(e.get('u_tilde'), 3)}</td>"
            f"<td>{_fmt_num(e.get('e_hat'), 4)}<div class=\"sub\">min {_fmt_num(e.get('e_min'), 4)}</div></td>"
            f"<td><span class=\"badge {_badge_class(e.get('action') or '')}\">{_esc(e.get('action'))}</span>{fb_tag}</td>"
            f"<td>{weight_txt}<div class=\"sub\">{shares_txt} sh</div></td>"
            f"<td class=\"wrap\">{_esc(e.get('rationale'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Symbol</th><th>Role</th><th>Rank</th><th>Price / Flow</th>"
        "<th>q_t</th><th>p_mkt_t</th><th>delta</th><th>u_tilde</th>"
        "<th>e_hat / e_min</th><th>Action</th><th>Weight / Sh</th><th>Rationale</th>"
        "</tr></thead><tbody>"
        + (
            "".join(rows)
            if rows
            else '<tr><td colspan="12" class="muted">No evaluations match filter</td></tr>'
        )
        + "</tbody></table>"
    )


def _render_nodes_table(nodes: list[dict]) -> str:
    rows = []
    for n in nodes:
        msg_text = n.get("message") or ""
        err_text = n.get("error_detail") or ""
        if msg_text and err_text:
            detail_html = f'{_esc(msg_text)}<div class="sub">{_esc(err_text)}</div>'
        else:
            detail_html = _esc(err_text or msg_text)
        rows.append(
            "<tr>"
            f"<td>{_esc(n.get('pass_type'))}</td>"
            f"<td><strong>{_esc(n.get('node_name'))}</strong></td>"
            f"<td><span class=\"badge {_badge_class(n.get('status') or '')}\">{_esc(n.get('status'))}</span></td>"
            f"<td>{_esc(n.get('item_count'))}</td>"
            f"<td class=\"wrap\">{detail_html}</td>"
            f"<td class=\"muted\">{_esc(n.get('created_at'))}</td>"
            "</tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Pass</th><th>Node</th><th>Status</th><th>Items</th><th>Message / Error</th><th>Time (UTC)</th>"
        "</tr></thead><tbody>"
        + (
            "".join(rows)
            if rows
            else '<tr><td colspan="6" class="muted">No node events match filter</td></tr>'
        )
        + "</tbody></table>"
    )


def render_html(data: dict, filters: dict | None = None) -> str:
    """Renders the filterable HTML dashboard for FBPA Swing runs, evaluations, positions, and orders."""
    f = filters or {}
    tickers_html = _checkbox_group(
        "ticker", [(t, t) for t in data.get("available_tickers", [])], f.get("tickers", [])
    )
    if not tickers_html:
        tickers_html = '<span class="muted">No tickers logged yet</span>'

    pass_html = _checkbox_group(
        "pass", [(p, p) for p in PASS_TYPES], f.get("pass_types", [])
    )
    status_html = _checkbox_group(
        "status", [(s, s) for s in NODE_STATUSES], f.get("statuses", [])
    )
    role_html = _checkbox_group(
        "role", [(r, r) for r in EVAL_ROLES], f.get("roles", [])
    )
    action_html = _checkbox_group(
        "action", [(a, a) for a in EVAL_ACTIONS], f.get("actions", [])
    )
    order_status_html = _checkbox_group(
        "order_status", [(s, s) for s in ORDER_STATUSES], f.get("order_statuses", [])
    )
    position_state_html = _checkbox_group(
        "position_state", [(s, s) for s in POSITION_STATES], f.get("position_states", [])
    )

    positions_table_html = _render_positions_table(data.get("positions", []))
    orders_table_html = _render_orders_table(data.get("orders", []))

    cards_html = []
    for day in data.get("days", []):
        pills = [
            f'<span class="badge {_badge_class(st)}">{_esc(pass_name)}: {_esc(st)}</span>'
            for pass_name, st in day.get("pass_statuses", {}).items()
        ]
        if not pills:
            pills.append('<span class="badge badge-neutral">logged</span>')

        day_nodes = day.get("node_events", [])
        day_evals = day.get("evaluations", [])
        nodes_section = _render_nodes_table(day_nodes)
        evals_section = _render_evaluations_table(day_evals)

        run_summaries = [
            f"{_esc(r.get('pass_type'))}: {_esc(r.get('summary'))}"
            for r in day.get("runs", [])
            if r.get("summary")
        ]
        summary_html = (
            f'<p class="muted" style="margin:8px 0 4px;font-size:12.5px;">{" | ".join(run_summaries)}</p>'
            if run_summaries
            else ""
        )

        cards_html.append(
            f'<section class="card">'
            f'<div class="card-head">'
            f'<div><h2>{_esc(day["run_date"])}</h2></div>'
            f'<div class="pills">{"".join(pills)} '
            f'<span class="badge badge-neutral">Nodes: {len(day_nodes)}</span> '
            f'<span class="badge badge-neutral">Evaluations: {len(day_evals)}</span></div>'
            f'</div>'
            f'{summary_html}'
            f'<h3>Node Execution Events</h3>{nodes_section}'
            f'<h3>Daily Evaluations</h3>{evals_section}'
            f'</section>'
        )

    body_cards = (
        "\n".join(cards_html)
        if cards_html
        else '<section class="card"><p class="muted">No matching runs recorded yet.</p></section>'
    )
    totals = data.get("totals", {})
    closed_pnl_str = _fmt_signed_price(totals.get("closed_net_pnl", 0.0))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>FBPA Swing Pipeline Logs &amp; Positions</title>
  <style>
    :root {{
      --bg: #0f172a; --panel: #1e293b; --border: #334155; --text: #e2e8f0;
      --muted: #94a3b8; --accent: #38bdf8; --ok: #14532d; --ok-t: #86efac;
      --err: #7f1d1d; --err-t: #fca5a5; --warn: #78350f; --warn-t: #fde68a;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); padding: 20px; }}
    .wrap-page {{ max-width: 1520px; margin: 0 auto; }}
    header {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 12px; }}
    h1 {{ margin: 0; font-size: 22px; }}
    h2 {{ margin: 0; font-size: 18px; }}
    h3 {{ margin: 14px 0 8px; font-size: 14px; color: var(--accent); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px; margin-bottom: 16px; }}
    .kpi {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
    .kpi-label {{ font-size: 11.5px; text-transform: uppercase; color: var(--muted); letter-spacing: 0.04em; }}
    .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
    .card {{ background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 16px; margin-bottom: 16px; overflow-x: auto; }}
    .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 8px; border-bottom: 1px solid var(--border); padding-bottom: 10px; margin-bottom: 10px; }}
    .filter-row {{ display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin-bottom: 10px; font-size: 13px; }}
    .filter-group {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 8px; font-size: 13px; }}
    .group-label {{ min-width: 115px; color: var(--muted); font-weight: 600; }}
    .chk {{ display: inline-flex; align-items: center; gap: 4px; background: #0f172a; border: 1px solid var(--border); padding: 3px 8px; border-radius: 4px; cursor: pointer; }}
    input[type="date"], input[type="text"] {{ background: #0f172a; color: var(--text); border: 1px solid var(--border); border-radius: 4px; padding: 5px 8px; font-size: 13px; }}
    .btn {{ background: var(--accent); color: #0f172a; font-weight: 600; border: 0; border-radius: 4px; padding: 6px 14px; cursor: pointer; text-decoration: none; font-size: 13px; }}
    .btn-sec {{ background: transparent; color: var(--text); border: 1px solid var(--border); }}
    table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-bottom: 6px; }}
    th, td {{ text-align: left; padding: 7px 8px; border-bottom: 1px solid var(--border); vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 600; font-size: 11.5px; text-transform: uppercase; white-space: nowrap; }}
    .wrap {{ max-width: 320px; word-break: break-word; }}
    .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
    .muted {{ color: var(--muted); }}
    .pos-num {{ color: var(--ok-t); }}
    .neg-num {{ color: var(--err-t); }}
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
      <h1>FBPA Swing - Execution, Evaluations &amp; Positions Dashboard</h1>
      <div class="pills">
        <span class="badge badge-neutral">Pending Orders: {totals.get("pending_orders", 0)}</span>
        <span class="badge badge-neutral">Total Orders: {totals.get("orders", 0)}</span>
      </div>
    </header>

    <section class="kpis">
      <div class="kpi"><div class="kpi-label">Runs</div><div class="kpi-val">{totals.get("runs", 0)}</div></div>
      <div class="kpi"><div class="kpi-label">Evaluations</div><div class="kpi-val">{totals.get("evaluations", 0)}</div></div>
      <div class="kpi"><div class="kpi-label">Open Positions</div><div class="kpi-val">{totals.get("open_positions", 0)}</div></div>
      <div class="kpi"><div class="kpi-label">Closed Trades / Net P&amp;L</div><div class="kpi-val">{totals.get("closed_trades", 0)} ({closed_pnl_str})</div></div>
      <div class="kpi"><div class="kpi-label">Workflow Errors</div><div class="kpi-val">{totals.get("errors", 0)}</div></div>
    </section>

    <form class="card" method="get" action="/">
      <div class="filter-row">
        <label>From <input type="date" name="from" value="{_attr_esc(f.get('date_from', ''))}"></label>
        <label>To <input type="date" name="to" value="{_attr_esc(f.get('date_to', ''))}"></label>
        <label>Ticker Search <input type="text" name="ticker_q" placeholder="e.g. NVDA" value="{_attr_esc(f.get('ticker_q', ''))}"></label>
        <button class="btn" type="submit">Apply Filters</button>
        <a class="btn btn-sec" href="/">Reset</a>
      </div>
      <div class="filter-group"><span class="group-label">Pass</span>{pass_html}</div>
      <div class="filter-group"><span class="group-label">Node Status</span>{status_html}</div>
      <div class="filter-group"><span class="group-label">Role</span>{role_html}</div>
      <div class="filter-group"><span class="group-label">Action</span>{action_html}</div>
      <div class="filter-group"><span class="group-label">Order Status</span>{order_status_html}</div>
      <div class="filter-group"><span class="group-label">Position State</span>{position_state_html}</div>
      <div class="filter-group"><span class="group-label">Tickers</span>{tickers_html}</div>
    </form>

    <section class="card">
      <div class="card-head">
        <div><h2>Positions</h2></div>
        <div class="pills">
          <span class="badge badge-neutral">Matching: {len(data.get("positions", []))}</span>
          <span class="badge badge-ok">Open: {totals.get("open_positions", 0)}</span>
        </div>
      </div>
      {positions_table_html}
    </section>

    <section class="card">
      <div class="card-head">
        <div><h2>Orders</h2></div>
        <div class="pills">
          <span class="badge badge-neutral">Matching: {len(data.get("orders", []))}</span>
          <span class="badge badge-warn">Pending: {totals.get("pending_orders", 0)}</span>
        </div>
      </div>
      {orders_table_html}
    </section>

    {body_cards}
  </div>
</body>
</html>"""


def create_app_handler(db_path: str):
    """Creates an HTTP request handler bound to `db_path`."""

    class FbpaLogUIHandler(BaseHTTPRequestHandler):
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
                body = render_html(data, filters).encode("utf-8")
            finally:
                conn.close()

            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            return

    return FbpaLogUIHandler


def create_server(db_path: str, port: int) -> ThreadingHTTPServer:
    """Initializes the SQLite schema if needed and returns a bound ThreadingHTTPServer."""
    if db_path != ":memory:":
        conn = open_db(db_path)
        conn.close()
    return ThreadingHTTPServer(("0.0.0.0", port), create_app_handler(db_path))


def resolve_db_path() -> str:
    """Resolves the SQLite database path from environment variables or default."""
    return os.environ.get("FBPA_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH


def resolve_port() -> int:
    """Resolves the HTTP listen port from PORT environment variable or default."""
    return int(os.environ.get("PORT", str(DEFAULT_PORT)))


def main() -> None:
    db_path = resolve_db_path()
    port = resolve_port()
    server = create_server(db_path, port)
    print(f"FBPA Swing UI listening on http://0.0.0.0:{port} (db={db_path})", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
