#!/usr/bin/env python3
"""
SQLite WAL Schema & Run Logger for the FBPA Swing n8n Pipeline.

Stores daily pass execution records (`runs`, `node_events`, `evaluations`),
persistent position state (`positions`), and queued/executed order history
(`orders`) in SQLite WAL mode.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

DEFAULT_DB_PATH = "/workspace/logs/fbpa-swing/fbpa_logs.db"
CLIENT_ORDER_PREFIX = "fbpa_"
ET_TZ = ZoneInfo("America/New_York")

PASS_EVAL = "eval_1605"
PASS_EXEC = "exec_0931"
PASS_ERROR = "error"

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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _today_et() -> str:
    return datetime.now(ET_TZ).strftime("%Y-%m-%d")


def _as_float(val) -> float | None:
    if val is None or val == "" or val == "-":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def _as_int(val) -> int | None:
    if val is None or val == "" or val == "-":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _as_bool_int(val) -> int | None:
    if val is None or val == "" or val == "-":
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        return 1 if val else 0
    text = str(val).strip().lower()
    if text in ("true", "1", "yes"):
        return 1
    if text in ("false", "0", "no"):
        return 0
    return None


def _as_json_text(val) -> str | None:
    if val is None or val == "":
        return None
    if isinstance(val, (dict, list)):
        return json.dumps(val)
    return str(val)


def _pick_val(row: dict, *keys):
    for key in keys:
        if key in row and row[key] is not None:
            return row[key]
    return None


def _coerce_rows_with_error(raw_rows) -> tuple[list[dict], str]:
    if raw_rows is None:
        return [], ""
    if isinstance(raw_rows, list):
        return [r for r in raw_rows if isinstance(r, dict)], ""
    if isinstance(raw_rows, str):
        stripped = raw_rows.strip()
        if not stripped:
            return [], ""
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            return [], f"Invalid JSON rows payload: {exc}"
        if isinstance(parsed, list):
            return [r for r in parsed if isinstance(r, dict)], ""
        return [], "Rows payload JSON is not a list"
    return [], f"Unsupported rows payload type: {type(raw_rows).__name__}"


def init_db(db_path: str) -> sqlite3.Connection:
    """Initializes the SQLite database schema in WAL mode and returns an open connection."""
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


def fetch_open_positions(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Returns all currently OPEN positions ordered by entry date and id."""
    cur = conn.cursor()
    cur.row_factory = sqlite3.Row
    return cur.execute(
        "SELECT * FROM positions WHERE state = 'OPEN' ORDER BY entry_date ASC, id ASC"
    ).fetchall()


def upsert_position_open(
    conn: sqlite3.Connection,
    symbol: str,
    entry_date: str,
    shares: int | float,
    entry_avg_price: float,
    entry_cost_total: float | None = None,
    entry_atr: float | None = None,
    peak_close: float | None = None,
    stop_order_id: str | None = None,
    current_stop: float | None = None,
    stop_loss_pct: float | None = None,
    stop_atr_mult: float | None = None,
    trailing_stop: bool | int | None = None,
    days_held: int = 0,
    last_card_json: str | dict | None = None,
) -> int:
    """Creates an OPEN position or updates an existing OPEN position without resetting entry_date/days_held."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")

    now_iso = _now_iso()
    cost_total = (
        float(entry_cost_total)
        if entry_cost_total is not None
        else float(shares) * float(entry_avg_price)
    )
    card_text = _as_json_text(last_card_json)
    trailing_val = _as_bool_int(trailing_stop)

    existing = conn.execute(
        "SELECT id, peak_close FROM positions WHERE symbol = ? AND state = 'OPEN' ORDER BY id DESC LIMIT 1",
        (sym,),
    ).fetchone()

    if existing is not None:
        pos_id = int(existing[0])
        prev_peak = _as_float(existing[1])
        next_peak = prev_peak
        if peak_close is not None:
            peak_f = float(peak_close)
            next_peak = peak_f if prev_peak is None else max(prev_peak, peak_f)
        conn.execute(
            """
            UPDATE positions
            SET shares = ?,
                entry_avg_price = ?,
                entry_cost_total = ?,
                entry_atr = COALESCE(?, entry_atr),
                peak_close = ?,
                stop_order_id = COALESCE(?, stop_order_id),
                current_stop = COALESCE(?, current_stop),
                stop_loss_pct = COALESCE(?, stop_loss_pct),
                stop_atr_mult = COALESCE(?, stop_atr_mult),
                trailing_stop = COALESCE(?, trailing_stop),
                last_card_json = COALESCE(?, last_card_json),
                updated_at = ?
            WHERE id = ?
            """,
            (
                int(shares),
                float(entry_avg_price),
                cost_total,
                _as_float(entry_atr),
                next_peak,
                str(stop_order_id) if stop_order_id else None,
                _as_float(current_stop),
                _as_float(stop_loss_pct),
                _as_float(stop_atr_mult),
                trailing_val,
                card_text,
                now_iso,
                pos_id,
            ),
        )
        return pos_id

    initial_peak = float(peak_close) if peak_close is not None else float(entry_avg_price)
    cur = conn.execute(
        """
        INSERT INTO positions (
            symbol, state, entry_date, shares, entry_avg_price, entry_cost_total,
            entry_atr, peak_close, stop_order_id, current_stop, stop_loss_pct,
            stop_atr_mult, trailing_stop, days_held, last_card_json, created_at, updated_at
        ) VALUES (?, 'OPEN', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sym,
            entry_date,
            int(shares),
            float(entry_avg_price),
            cost_total,
            _as_float(entry_atr),
            initial_peak,
            str(stop_order_id) if stop_order_id else None,
            _as_float(current_stop),
            float(stop_loss_pct) if stop_loss_pct is not None else 0.0,
            float(stop_atr_mult) if stop_atr_mult is not None else 0.0,
            trailing_val if trailing_val is not None else 0,
            int(days_held),
            card_text,
            now_iso,
            now_iso,
        ),
    )
    return int(cur.lastrowid)


def close_position(
    conn: sqlite3.Connection,
    symbol: str | None = None,
    exit_date: str | None = None,
    exit_price: float | None = None,
    exit_reason: str = "",
    net_pnl: float | None = None,
    days_held: int | None = None,
    position_id: int | None = None,
) -> None:
    """Marks an OPEN position as CLOSED with exit metadata and realized P&L."""
    if position_id is None and not (symbol and symbol.strip()):
        raise ValueError("Either symbol or position_id must be provided")

    now_iso = _now_iso()
    eff_exit_date = exit_date or _today_et()
    if position_id is not None:
        row = conn.execute(
            "SELECT id, shares, entry_cost_total FROM positions WHERE id = ? AND state = 'OPEN'",
            (int(position_id),),
        ).fetchone()
    else:
        sym = symbol.strip().upper()
        row = conn.execute(
            "SELECT id, shares, entry_cost_total FROM positions WHERE symbol = ? AND state = 'OPEN' ORDER BY id DESC LIMIT 1",
            (sym,),
        ).fetchone()

    if row is None:
        return

    pos_id = int(row[0])
    shares = float(row[1])
    cost_total = _as_float(row[2])
    resolved_pnl = _as_float(net_pnl)
    if resolved_pnl is None and exit_price is not None and cost_total is not None:
        resolved_pnl = round(float(exit_price) * shares - cost_total, 6)

    conn.execute(
        """
        UPDATE positions
        SET state = 'CLOSED',
            exit_date = ?,
            exit_price = ?,
            exit_reason = ?,
            net_pnl = ?,
            days_held = COALESCE(?, days_held),
            updated_at = ?
        WHERE id = ?
        """,
        (
            eff_exit_date,
            _as_float(exit_price),
            exit_reason,
            resolved_pnl,
            _as_int(days_held),
            now_iso,
            pos_id,
        ),
    )


def insert_pending_order(
    conn: sqlite3.Connection,
    run_date: str,
    target_exec_date: str,
    symbol: str,
    action: str,
    side: str,
    planned_shares: int | float,
    rank: int = 0,
    run_id: int | None = None,
    stop_price: float | None = None,
    trailing_stop: bool | int = False,
    stop_loss_pct: float = 0.0,
    stop_atr_mult: float = 0.0,
    client_order_id: str | None = None,
    detail: str = "",
) -> int:
    """Inserts a PENDING order queued for next-open execution."""
    sym = symbol.strip().upper()
    if not sym:
        raise ValueError("symbol must be non-empty")

    now_iso = _now_iso()
    trailing_val = _as_bool_int(trailing_stop)
    cur = conn.execute(
        """
        INSERT INTO orders (
            run_id, run_date, target_exec_date, symbol, action, side, rank,
            planned_shares, stop_price, trailing_stop, stop_loss_pct, stop_atr_mult,
            client_order_id, status, detail, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', ?, ?, ?)
        """,
        (
            run_id,
            run_date,
            target_exec_date,
            sym,
            action,
            side.lower(),
            int(rank),
            int(planned_shares),
            _as_float(stop_price),
            trailing_val if trailing_val is not None else 0,
            float(stop_loss_pct),
            float(stop_atr_mult),
            client_order_id,
            detail,
            now_iso,
            now_iso,
        ),
    )
    return int(cur.lastrowid)


def expire_stale_orders(
    conn: sqlite3.Connection, current_date: str, strict: bool = True
) -> int:
    """Expires stale PENDING orders when strict=True; returns count of expired rows."""
    if not strict:
        return 0

    now_iso = _now_iso()
    reason = f"Expired: missed target_exec_date (today={current_date})"
    cur = conn.execute(
        """
        UPDATE orders
        SET status = 'EXPIRED',
            detail = CASE
                WHEN detail IS NULL OR detail = '' THEN ?
                ELSE detail || ' | ' || ?
            END,
            updated_at = ?
        WHERE status = 'PENDING'
          AND (target_exec_date IS NULL OR target_exec_date != ?)
        """,
        (reason, reason, now_iso, current_date),
    )
    return int(cur.rowcount)


def _insert_run(
    conn: sqlite3.Connection,
    run_date: str,
    pass_type: str,
    execution_id: str | None,
    mode: str | None,
    universe: str | None,
    status: str,
    summary: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO runs (run_date, pass_type, execution_id, mode, universe, status, started_at, summary)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (run_date, pass_type, execution_id, mode, universe, status, _now_iso(), summary),
    )
    return int(cur.lastrowid)


def _insert_node_event(
    conn: sqlite3.Connection,
    run_id: int,
    run_date: str,
    pass_type: str,
    node_name: str,
    status: str,
    item_count: int = 0,
    message: str = "",
    error_detail: str = "",
) -> None:
    conn.execute(
        """
        INSERT INTO node_events (
            run_id, run_date, pass_type, node_name, status,
            item_count, message, error_detail, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            run_date,
            pass_type,
            node_name,
            status,
            item_count,
            message,
            error_detail,
            _now_iso(),
        ),
    )


def _insert_evaluations(
    conn: sqlite3.Connection,
    run_id: int,
    run_date: str,
    rows: list[dict],
) -> None:
    now_iso = _now_iso()
    for row in rows:
        sym = str(_pick_val(row, "symbol", "Symbol", "ticker", "Ticker") or "").strip().upper()
        if not sym:
            continue
        used_fb = _as_bool_int(_pick_val(row, "used_fallback"))
        claims_text = _as_json_text(_pick_val(row, "claims_json", "claims"))
        conn.execute(
            """
            INSERT INTO evaluations (
                run_id, run_date, symbol, role, rank, close_px, r_1d_pct, r_spy_1d_pct,
                rvol, r_exc_5d, ar_t, q_t, source_role, specificity, p_mkt_t,
                delta_misprice, u_hat, u_tilde, e_hat, e_min, action, target_weight,
                planned_shares, days_held, used_fallback, rationale, claims_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_date,
                sym,
                _pick_val(row, "role"),
                _as_int(_pick_val(row, "rank")),
                _as_float(_pick_val(row, "close_px", "close")),
                _as_float(_pick_val(row, "r_1d_pct")),
                _as_float(_pick_val(row, "r_spy_1d_pct")),
                _as_float(_pick_val(row, "rvol")),
                _as_float(_pick_val(row, "r_exc_5d")),
                _as_float(_pick_val(row, "ar_t")),
                _as_float(_pick_val(row, "q_t")),
                _pick_val(row, "source_role"),
                _as_float(_pick_val(row, "specificity")),
                _as_float(_pick_val(row, "p_mkt_t")),
                _as_float(_pick_val(row, "delta_misprice")),
                _as_float(_pick_val(row, "u_hat")),
                _as_float(_pick_val(row, "u_tilde")),
                _as_float(_pick_val(row, "e_hat")),
                _as_float(_pick_val(row, "e_min")),
                _pick_val(row, "action"),
                _as_float(_pick_val(row, "target_weight")),
                _as_int(_pick_val(row, "planned_shares")),
                _as_int(_pick_val(row, "days_held")),
                used_fb if used_fb is not None else 0,
                _pick_val(row, "rationale"),
                claims_text,
                now_iso,
            ),
        )


def _handle_eval(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_EVAL).strip() or PASS_EVAL
    mode = str(payload.get("mode") or "").strip() or None
    universe = str(payload.get("universe") or "").strip() or None
    raw_rows = payload.get("rows") if "rows" in payload else payload.get("all_rows")
    rows, rows_err = _coerce_rows_with_error(raw_rows)
    skipped = bool(payload.get("skipped"))
    parse_error = bool(payload.get("parse_error")) or bool(rows_err)
    summary = str(payload.get("summary") or "")
    stderr_parts = [str(payload.get("stderr") or "").strip(), rows_err]
    error_detail = " | ".join(part for part in stderr_parts if part)

    if parse_error:
        run_status = "error"
    elif skipped:
        run_status = "skipped"
    else:
        run_status = str(payload.get("status") or "success").strip() or "success"

    run_id = _insert_run(
        conn, run_date, pass_type, execution_id, mode, universe, run_status, summary
    )

    if skipped and not parse_error:
        reason = str(payload.get("reason") or summary or "Market closed")
        _insert_node_event(
            conn, run_id, run_date, pass_type, "Evaluate FBPA Daily", "skipped", 0, reason[:500]
        )
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "Market Day?",
            "skipped",
            0,
            "False branch (market closed)",
        )
        return run_id

    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Evaluate FBPA Daily",
        "error" if parse_error else "success",
        len(rows),
        (summary or f"Evaluated {len(rows)} row(s)")[:500],
        error_detail if parse_error else "",
    )

    has_pending = bool(
        payload.get("has_pending_orders")
        or payload.get("has_actionable")
        or any(str(r.get("action") or "") in ("Buy", "TopUp", "Sell") for r in rows)
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Has Pending Orders?",
        "skipped" if parse_error else "success",
        1 if has_pending else 0,
        "True branch (pending orders queued)"
        if has_pending
        else "False branch (0 pending orders)",
    )

    telegram_node = str(payload.get("telegram_node") or "Send Post-Close Summary (Telegram)")
    telegram_status = str(payload.get("telegram_status") or ("skipped" if parse_error else "success"))
    telegram_msg = str(payload.get("telegram_message") or summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        telegram_node,
        telegram_status,
        1 if telegram_status == "success" else 0,
        telegram_msg[:500],
    )

    _insert_evaluations(conn, run_id, run_date, rows)
    conn.execute(
        "UPDATE orders SET run_id = ? WHERE run_date = ? AND run_id IS NULL",
        (run_id, run_date),
    )
    return run_id


def _apply_order_updates(conn: sqlite3.Connection, payload: dict) -> None:
    raw_updates = payload.get("order_updates")
    if not isinstance(raw_updates, list):
        raw_updates = payload.get("results")
    if not isinstance(raw_updates, list):
        return

    now_iso = _now_iso()
    for item in raw_updates:
        if not isinstance(item, dict):
            continue
        order_id = _as_int(_pick_val(item, "order_id", "id"))
        if order_id is None:
            continue
        status = _pick_val(item, "status")
        conn.execute(
            """
            UPDATE orders
            SET status = COALESCE(?, status),
                filled_shares = COALESCE(?, filled_shares),
                fill_price = COALESCE(?, fill_price),
                alpaca_order_id = COALESCE(?, alpaca_order_id),
                stop_order_id = COALESCE(?, stop_order_id),
                detail = COALESCE(?, detail),
                updated_at = ?
            WHERE id = ?
            """,
            (
                str(status).upper() if status else None,
                _as_int(_pick_val(item, "filled_shares")),
                _as_float(_pick_val(item, "fill_price")),
                _pick_val(item, "alpaca_order_id"),
                _pick_val(item, "stop_order_id"),
                _pick_val(item, "detail"),
                now_iso,
                order_id,
            ),
        )


def _handle_exec(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_EXEC).strip() or PASS_EXEC
    mode = str(payload.get("mode") or "").strip() or None
    universe = str(payload.get("universe") or "").strip() or None
    errors = payload.get("errors") if isinstance(payload.get("errors"), list) else []
    parse_error = bool(payload.get("parse_error"))
    has_errors = parse_error or bool(errors)
    skipped = bool(payload.get("skipped"))
    summary = str(payload.get("summary") or "")

    error_parts = [str(payload.get("stderr") or "").strip()]
    if errors:
        error_parts.append(json.dumps(errors)[:500])
    error_detail = " | ".join(part for part in error_parts if part)

    if has_errors:
        run_status = "error"
    elif skipped:
        run_status = "skipped"
    else:
        run_status = str(payload.get("status") or "success").strip() or "success"

    run_id = _insert_run(
        conn, run_date, pass_type, execution_id, mode, universe, run_status, summary
    )

    executed_count = _as_int(payload.get("executed_count"))
    if executed_count is None:
        raw_results = payload.get("results") or payload.get("orders") or []
        executed_count = len(raw_results) if isinstance(raw_results, list) else 0

    exec_status = "error" if has_errors else ("skipped" if skipped else "success")
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Execute Pending FBPA Orders",
        exec_status,
        executed_count,
        summary[:500],
        error_detail if has_errors else "",
    )

    telegram_node = str(payload.get("telegram_node") or "Send Open Execution Summary (Telegram)")
    telegram_status = str(payload.get("telegram_status") or ("skipped" if has_errors else "success"))
    telegram_msg = str(payload.get("telegram_message") or summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        telegram_node,
        telegram_status,
        1 if telegram_status == "success" else 0,
        telegram_msg[:500],
    )

    _apply_order_updates(conn, payload)
    return run_id


def _handle_error(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_ERROR).strip() or PASS_ERROR
    mode = str(payload.get("mode") or "").strip() or None
    universe = str(payload.get("universe") or "").strip() or None
    node_name = str(payload.get("node_name") or "Unknown Node")
    error_message = str(payload.get("error_message") or "Unknown workflow error")

    run_id = _insert_run(
        conn,
        run_date,
        pass_type,
        execution_id,
        mode,
        universe,
        "error",
        f"{node_name}: {error_message[:200]}",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        node_name,
        "error",
        0,
        "",
        error_message,
    )
    return run_id


def handle_event(db_path: str, command: str, payload: dict) -> int:
    """Processes one logging command (`log-eval`, `log-exec`, `log-error`) and writes to SQLite."""
    run_date = str(payload.get("run_date") or "").strip() or _today_et()
    raw_exec = payload.get("execution_id")
    execution_id = str(raw_exec) if raw_exec is not None and str(raw_exec) != "" else None

    conn = init_db(db_path)
    try:
        if command == "log-eval":
            run_id = _handle_eval(conn, run_date, execution_id, payload)
        elif command == "log-exec":
            run_id = _handle_exec(conn, run_date, execution_id, payload)
        elif command == "log-error":
            run_id = _handle_error(conn, run_date, execution_id, payload)
        else:
            raise ValueError(f"Unsupported log command: {command}")
        conn.commit()
        return run_id
    finally:
        conn.close()


def _load_payload(args: argparse.Namespace) -> dict:
    errors: list[str] = []
    payload: dict = {}

    try:
        if args.payload_b64:
            raw = base64.b64decode(args.payload_b64).decode("utf-8")
        elif args.payload_file:
            with open(args.payload_file, "r", encoding="utf-8") as fh:
                raw = fh.read()
        elif not sys.stdin.isatty():
            raw = sys.stdin.read()
        else:
            raw = ""

        if raw.strip():
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                payload = parsed
            else:
                errors.append("Top-level payload JSON must be an object")
    except Exception as exc:
        errors.append(f"Failed to load payload: {exc}")

    rows_file = getattr(args, "rows_file", "")
    if rows_file:
        if not os.path.exists(rows_file):
            errors.append(f"Rows file not found: {rows_file}")
        else:
            try:
                with open(rows_file, "r", encoding="utf-8") as fh:
                    parsed_rows = json.loads(fh.read())
                if isinstance(parsed_rows, list):
                    payload["rows"] = parsed_rows
                else:
                    errors.append("Rows file JSON is not a list")
            except Exception as exc:
                errors.append(f"Invalid JSON in rows file {rows_file}: {exc}")

    if errors:
        payload["parse_error"] = True
        existing_stderr = str(payload.get("stderr") or "").strip()
        joined = " | ".join(part for part in [existing_stderr, *errors] if part)
        payload["stderr"] = joined
        if not payload.get("error_message"):
            payload["error_message"] = joined

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SQLite logger for the FBPA Swing n8n pipeline")
    parser.add_argument(
        "command",
        choices=["log-eval", "log-exec", "log-error"],
        help="Logging checkpoint type",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("FBPA_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH,
        help="Path to SQLite database file",
    )
    parser.add_argument("--payload-b64", default="", help="Base64-encoded JSON payload")
    parser.add_argument("--payload-file", default="", help="Path to JSON payload file")
    parser.add_argument("--rows-file", default="", help="Optional path to JSON rows array file")
    args = parser.parse_args()

    payload = _load_payload(args)
    try:
        run_id = handle_event(args.db, args.command, payload)
        print(json.dumps({"ok": True, "run_id": run_id, "command": args.command}))
    except Exception as exc:
        fallback_payload = {
            "run_date": str(payload.get("run_date") or "").strip() or _today_et(),
            "execution_id": payload.get("execution_id"),
            "pass_type": payload.get("pass_type") or PASS_ERROR,
            "node_name": f"log_run ({args.command})",
            "error_message": str(exc),
        }
        run_id = handle_event(args.db, "log-error", fallback_payload)
        print(json.dumps({"ok": False, "run_id": run_id, "command": args.command, "error": str(exc)}))


if __name__ == "__main__":
    main()
