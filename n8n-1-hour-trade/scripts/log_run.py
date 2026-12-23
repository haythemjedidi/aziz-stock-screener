#!/usr/bin/env python3
"""
SQLite Run & Trade Logger for The 1-Hour Trade n8n Pipeline.

Stores unified daily execution records (`runs`, `node_events`, `stock_picks`,
`trades`) in SQLite (WAL mode) across `pre_or_scan`, `orb_entry`, `manage_loop`,
and `error` passes.
"""

import argparse
import base64
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

DEFAULT_DB_PATH = "/workspace/logs/one_hour_logs.db"
ET_TZ = ZoneInfo("America/New_York")

PASS_PRE_OR_SCAN = "pre_or_scan"
PASS_ORB_ENTRY = "orb_entry"
PASS_MANAGE_LOOP = "manage_loop"
PASS_ERROR = "error"

_INACTIVE_DB_STATES = {
    "CLOSED",
    "CANCELED",
    "CANCELLED",
    "EXPIRED",
    "REJECTED",
}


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
    """Initializes SQLite database schema in WAL mode and returns an open connection."""
    if db_path != ":memory:":
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=10.0)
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


def _find_line_for_ticker(text: str, ticker: str) -> str:
    pattern = re.compile(rf"\b{re.escape(ticker)}\b")
    for line in text.splitlines():
        if pattern.search(line):
            return line.strip()[:300]
    return ""


def parse_ai_decisions(ai_text: str, tickers: list[str]) -> dict[str, tuple[str, str]]:
    """Classifies each ticker as kept, discarded, or not_run from AI evaluator output."""
    cleaned = (ai_text or "").strip()
    if not cleaned:
        return {t: ("not_run", "") for t in tickers}

    match = re.search(r"(?im)^\s*(?:[*#_>-]+\s*)*discarded\b.*$", cleaned)
    if match:
        kept_text = cleaned[: match.start()]
        discarded_text = cleaned[match.start() :]
    else:
        kept_text = cleaned
        discarded_text = ""

    results: dict[str, tuple[str, str]] = {}
    matched_any = False
    for ticker in tickers:
        pat = re.compile(rf"\b{re.escape(ticker)}\b")
        if pat.search(kept_text):
            matched_any = True
            results[ticker] = ("kept", _find_line_for_ticker(kept_text, ticker))
        elif pat.search(discarded_text):
            matched_any = True
            results[ticker] = ("discarded", _find_line_for_ticker(discarded_text, ticker))
        else:
            results[ticker] = ("discarded", "Not selected in AI summary")
    if not matched_any:
        return {t: ("not_run", "Unparsed AI output") for t in tickers}
    return results


def _insert_run(
    conn: sqlite3.Connection,
    run_date: str,
    pass_type: str,
    execution_id: str | None,
    status: str,
    summary: str,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO runs (run_date, pass_type, execution_id, status, started_at, summary)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (run_date, pass_type, execution_id, status, _now_iso(), summary),
    )
    return int(cur.lastrowid)


def _find_latest_run(
    conn: sqlite3.Connection, run_date: str, pass_type: str, execution_id: str | None
) -> int | None:
    if execution_id:
        row = conn.execute(
            """
            SELECT id FROM runs
            WHERE run_date = ? AND pass_type = ? AND execution_id = ?
            ORDER BY id DESC LIMIT 1
            """,
            (run_date, pass_type, execution_id),
        ).fetchone()
        return int(row[0]) if row else None
    row = conn.execute(
        """
        SELECT id FROM runs
        WHERE run_date = ? AND pass_type = ?
        ORDER BY id DESC LIMIT 1
        """,
        (run_date, pass_type),
    ).fetchone()
    return int(row[0]) if row else None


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


def _insert_stock_picks(
    conn: sqlite3.Connection,
    run_id: int,
    run_date: str,
    pass_type: str,
    rows: list[dict],
) -> None:
    now = _now_iso()
    for row in rows:
        ticker = str(_pick_val(row, "Ticker", "ticker", "Symbol", "symbol") or "").strip().upper()
        if not ticker:
            continue
        conn.execute(
            """
            INSERT INTO stock_picks (
                run_id, run_date, pass_type, ticker, scan_match, price, gain_pct,
                gap_pct, today_vol, tod_rvol, or_ready, hod_15m, pullback_low,
                entry_stop, entry_limit, stop_loss, risk_per_share, rr_ratio,
                next_resistance, green_flags, red_flags, candles, size_info,
                status, rejection_reasons, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_date,
                pass_type,
                ticker,
                _pick_val(row, "Scan Match", "scan_match"),
                _as_float(_pick_val(row, "Price", "price")),
                _as_float(_pick_val(row, "Gain %", "gain_pct")),
                _as_float(_pick_val(row, "Gap %", "gap_pct")),
                _as_int(_pick_val(row, "Today Vol", "today_vol")),
                _as_float(_pick_val(row, "TOD RVOL", "tod_rvol")),
                _as_bool_int(_pick_val(row, "OR Ready", "or_ready")),
                _as_float(_pick_val(row, "15m HOD", "hod_15m")),
                _as_float(_pick_val(row, "Pullback Low", "pullback_low")),
                _as_float(_pick_val(row, "Entry Stop", "entry_stop")),
                _as_float(_pick_val(row, "Entry Limit", "entry_limit")),
                _as_float(_pick_val(row, "Stop Loss", "stop_loss")),
                _as_float(_pick_val(row, "Risk/Share", "risk_per_share")),
                _as_float(_pick_val(row, "R:R", "rr_ratio")),
                _as_float(_pick_val(row, "Next Resistance", "next_resistance")),
                _pick_val(row, "Green Flags", "green_flags"),
                _pick_val(row, "Red Flags", "red_flags"),
                _pick_val(row, "Candles", "candles"),
                _pick_val(row, "Size", "size_info"),
                _pick_val(row, "Status", "status"),
                _pick_val(row, "Rejection Reasons", "rejection_reasons"),
                now,
            ),
        )


def _handle_scan(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_PRE_OR_SCAN).strip() or PASS_PRE_OR_SCAN
    raw_rows = payload.get("rows") if "rows" in payload else payload.get("all_rows")
    rows, rows_err = _coerce_rows_with_error(raw_rows)
    parse_error = bool(payload.get("parse_error")) or bool(rows_err)
    has_candidates = bool(payload.get("has_candidates"))
    summary = str(payload.get("summary") or "")
    stderr_parts = [str(payload.get("stderr") or "").strip(), rows_err]
    error_detail = " | ".join(part for part in stderr_parts if part)
    run_status = "error" if parse_error else "success"

    run_id = _insert_run(conn, run_date, pass_type, execution_id, run_status, summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Run 1-Hour Runner Scan",
        "error" if parse_error else "success",
        len(rows),
        f"Returned {len(rows)} row(s)",
        error_detail if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Parse Runner Candidates",
        "error" if parse_error else "success",
        len(rows),
        summary[:500],
        error_detail if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Qualified / Actionable Candidates?",
        "skipped" if parse_error else "success",
        1 if has_candidates else 0,
        "True branch (qualified candidates found)"
        if has_candidates
        else "False branch (0 qualified candidates)",
    )
    _insert_stock_picks(conn, run_id, run_date, pass_type, rows)
    return run_id


def _handle_ai(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_ORB_ENTRY).strip() or PASS_ORB_ENTRY
    run_id = _find_latest_run(conn, run_date, pass_type, execution_id)
    if run_id is None:
        run_id = _insert_run(conn, run_date, pass_type, execution_id, "success", "AI follow-up")

    ai_output = str(payload.get("ai_output") or "")
    has_candidates = payload.get("has_candidates")
    telegram_node = str(payload.get("telegram_node") or "")
    telegram_status = str(payload.get("telegram_status") or "success")
    telegram_msg = str(payload.get("telegram_message") or "")

    if payload.get("parse_error"):
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "AI Flag & Catalyst Sanity Check (Optional)",
            "error",
            0,
            "AI log payload parse error",
            str(payload.get("stderr") or payload.get("error_message") or "Parse error"),
        )
        return run_id

    if has_candidates is False:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "AI Flag & Catalyst Sanity Check (Optional)",
            "skipped",
            0,
            "Skipped (0 qualified candidates)",
        )
    else:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "AI Flag & Catalyst Sanity Check (Optional)",
            "success" if ai_output.strip() else "skipped",
            1 if ai_output.strip() else 0,
            ai_output[:500] if ai_output.strip() else "No AI output",
        )
        evaluated_raw = payload.get("evaluated_tickers")
        evaluated_set = (
            {str(t).upper() for t in evaluated_raw if str(t).strip()}
            if isinstance(evaluated_raw, (list, tuple, set))
            else None
        )
        rows = conn.execute(
            "SELECT id, ticker, status FROM stock_picks WHERE run_id = ?", (run_id,)
        ).fetchall()
        actionable_tickers = [
            r[1]
            for r in rows
            if not str(r[2] or "").upper().startswith(("FILTERED", "SKIP"))
            and (evaluated_set is None or r[1].upper() in evaluated_set)
        ]
        decisions = parse_ai_decisions(ai_output, actionable_tickers)
        for pick_id, ticker, pick_status in rows:
            if ticker in decisions:
                dec, note = decisions[ticker]
            elif str(pick_status or "").upper().startswith(("FILTERED", "SKIP")):
                dec, note = ("not_run", "Filtered prior to AI")
            else:
                dec, note = ("not_run", "")
            conn.execute(
                "UPDATE stock_picks SET ai_decision = ?, ai_note = ? WHERE id = ?",
                (dec, note, pick_id),
            )

    if telegram_node or telegram_msg:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            telegram_node or "Send ORB Alert (Telegram)",
            telegram_status,
            1,
            telegram_msg[:500],
        )
    return run_id


def _handle_order(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_ORB_ENTRY).strip() or PASS_ORB_ENTRY
    run_id = _find_latest_run(conn, run_date, pass_type, execution_id)
    if run_id is None:
        run_id = _insert_run(conn, run_date, pass_type, execution_id, "success", "ORB order")

    ticker = str(_pick_val(payload, "ticker", "symbol", "Ticker", "Symbol") or "").strip().upper()
    order_detail = str(payload.get("order_detail") or "")
    order_action = str(payload.get("order_action") or "")
    if payload.get("parse_error") and not ticker and not order_detail:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "Execute Paper OTO Order",
            "error",
            0,
            "Order log payload parse error",
            str(payload.get("stderr") or payload.get("error_message") or "Parse error"),
        )
        return run_id

    if not order_action:
        if (
            "PAPER OTO ORDER SUBMITTED" in order_detail
            or "PAPER ORDER SUBMITTED" in order_detail
            or payload.get("executed") is True
        ):
            order_action = "submitted"
        elif "DRY-RUN MODE" in order_detail or str(payload.get("status") or "").lower() == "dry_run":
            order_action = "dry_run"
        elif payload.get("has_actionable") is False:
            order_action = "skipped"
        else:
            order_action = "error"

    order_id = str(payload.get("order_id") or "")
    if not order_id and order_detail:
        m = re.search(r"Order ID:\s*([A-Za-z0-9-]+)", order_detail)
        if m:
            order_id = m.group(1)

    order_node_status = (
        "skipped"
        if order_action == "skipped"
        else ("error" if order_action == "error" else "success")
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Execute Paper OTO Order",
        order_node_status,
        1 if ticker else 0,
        order_detail[:500],
        str(payload.get("error_detail") or ""),
    )

    if ticker:
        conn.execute(
            """
            UPDATE stock_picks
            SET order_action = ?, order_id = ?, order_detail = ?
            WHERE run_id = ? AND ticker = ?
            """,
            (order_action, order_id or None, order_detail[:500], run_id, ticker),
        )

    telegram_node = str(
        payload.get("telegram_node")
        or (
            "Send ORB Execution (Telegram)"
            if order_action != "skipped"
            else "Send No Actionable Setup Found"
        )
    )
    telegram_status = str(payload.get("telegram_status") or "success")
    telegram_msg = str(payload.get("telegram_message") or "")
    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        telegram_node,
        telegram_status,
        1,
        telegram_msg[:500],
    )
    return run_id


def _find_active_trade_id(
    conn: sqlite3.Connection,
    run_date: str,
    symbol: str,
    client_order_id: str | None = None,
    entry_order_id: str | None = None,
) -> int | None:
    if client_order_id:
        row = conn.execute(
            "SELECT id, state FROM trades WHERE client_order_id = ? ORDER BY id DESC LIMIT 1",
            (client_order_id,),
        ).fetchone()
        if row and str(row[1] or "").upper() not in _INACTIVE_DB_STATES:
            return int(row[0])

    if entry_order_id:
        row = conn.execute(
            "SELECT id, state FROM trades WHERE entry_order_id = ? ORDER BY id DESC LIMIT 1",
            (entry_order_id,),
        ).fetchone()
        if row and str(row[1] or "").upper() not in _INACTIVE_DB_STATES:
            return int(row[0])

    rows = conn.execute(
        "SELECT id, state FROM trades WHERE run_date = ? AND symbol = ? ORDER BY id DESC",
        (run_date, symbol),
    ).fetchall()
    for row in rows:
        if str(row[1] or "").upper() not in _INACTIVE_DB_STATES:
            return int(row[0])

    fallback_rows = conn.execute(
        "SELECT id, state FROM trades WHERE symbol = ? ORDER BY id DESC",
        (symbol,),
    ).fetchall()
    for row in fallback_rows:
        if str(row[1] or "").upper() not in _INACTIVE_DB_STATES:
            return int(row[0])
    return None


def _handle_register_trade(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_ORB_ENTRY).strip() or PASS_ORB_ENTRY
    run_id = _find_latest_run(conn, run_date, pass_type, execution_id)
    if run_id is None:
        run_id = _insert_run(conn, run_date, pass_type, execution_id, "success", "Register trade")

    symbol = str(_pick_val(payload, "symbol", "ticker", "Symbol", "Ticker") or "").strip().upper()
    if payload.get("parse_error") and not symbol:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "Register Active Trade",
            "error",
            0,
            "Trade registration payload parse error",
            str(payload.get("stderr") or payload.get("error_message") or "Parse error"),
        )
        return run_id

    if payload.get("executed") is False or not symbol:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            "Register Active Trade",
            "skipped",
            0,
            "Dry-run or missing symbol; trade row not registered",
        )
        return run_id

    entry_order_id = _pick_val(payload, "entry_order_id", "order_id")
    entry_order_id_str = str(entry_order_id) if entry_order_id else None
    stop_order_id = payload.get("stop_order_id")
    stop_order_id_str = str(stop_order_id) if stop_order_id else None
    client_order_id = payload.get("client_order_id")
    client_order_id_str = str(client_order_id) if client_order_id else None

    qty = _as_int(payload.get("qty"))
    entry_price = _as_float(_pick_val(payload, "entry_price", "entry_stop", "entry_limit"))
    initial_stop = _as_float(_pick_val(payload, "initial_stop", "stop_loss"))
    current_stop = _as_float(payload.get("current_stop"))
    if current_stop is None:
        current_stop = initial_stop
    be_moved = _as_bool_int(payload.get("be_moved"))
    if be_moved is None:
        be_moved = 0
    highest_hod = _as_float(_pick_val(payload, "highest_hod", "hod_15m"))
    if highest_hod is None:
        highest_hod = entry_price
    next_resistance = _as_float(payload.get("next_resistance"))
    state = str(payload.get("state") or "OPEN").strip().upper()
    last_action = str(payload.get("last_action") or "entry_submitted").strip()
    now_iso = _now_iso()

    existing_id = _find_active_trade_id(
        conn, run_date, symbol, client_order_id=client_order_id_str, entry_order_id=entry_order_id_str
    )
    if existing_id is not None:
        conn.execute(
            """
            UPDATE trades
            SET entry_order_id = COALESCE(?, entry_order_id),
                stop_order_id = COALESCE(?, stop_order_id),
                client_order_id = COALESCE(?, client_order_id),
                qty = COALESCE(?, qty),
                entry_price = COALESCE(?, entry_price),
                initial_stop = COALESCE(?, initial_stop),
                current_stop = COALESCE(?, current_stop),
                be_moved = ?,
                highest_hod = COALESCE(?, highest_hod),
                next_resistance = COALESCE(?, next_resistance),
                state = ?,
                last_action = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                entry_order_id_str,
                stop_order_id_str,
                client_order_id_str,
                qty,
                entry_price,
                initial_stop,
                current_stop,
                be_moved,
                highest_hod,
                next_resistance,
                state,
                last_action,
                now_iso,
                existing_id,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO trades (
                run_date, symbol, entry_order_id, stop_order_id, client_order_id,
                qty, entry_price, initial_stop, current_stop, be_moved,
                highest_hod, next_resistance, state, last_action, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_date,
                symbol,
                entry_order_id_str,
                stop_order_id_str,
                client_order_id_str,
                qty,
                entry_price,
                initial_stop,
                current_stop,
                be_moved,
                highest_hod,
                next_resistance,
                state,
                last_action,
                now_iso,
                now_iso,
            ),
        )

    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Register Active Trade",
        "success",
        1,
        f"Registered {symbol} ({client_order_id_str or entry_order_id_str or 'no-id'})",
    )
    return run_id


def _apply_trade_action(
    conn: sqlite3.Connection, run_date: str, action_item: dict, cycle_execute: object
) -> None:
    if action_item.get("executed") is False:
        return
    if "executed" not in action_item and cycle_execute is False:
        return

    symbol = str(_pick_val(action_item, "symbol", "ticker") or "").strip().upper()
    action_name = str(action_item.get("action") or "").strip()
    if not symbol or not action_name:
        return

    trade_id = _find_active_trade_id(conn, run_date, symbol)
    if trade_id is None:
        return

    now_iso = _now_iso()
    new_stop = _as_float(action_item.get("new_stop"))
    highest_hod = _as_float(action_item.get("highest_hod"))
    stop_order_id = action_item.get("order_id")
    stop_order_id_str = str(stop_order_id) if stop_order_id else None

    if action_name in ("move_breakeven", "trail_hod", "tighten_resistance"):
        be_val = _as_bool_int(action_item.get("be_moved"))
        if be_val is None:
            be_val = 1 if action_name == "move_breakeven" else None
        conn.execute(
            """
            UPDATE trades
            SET current_stop = COALESCE(?, current_stop),
                be_moved = COALESCE(?, be_moved),
                highest_hod = COALESCE(?, highest_hod),
                stop_order_id = COALESCE(?, stop_order_id),
                state = 'OPEN',
                last_action = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (new_stop, be_val, highest_hod, stop_order_id_str, action_name, now_iso, trade_id),
        )
    elif action_name == "cancel_stale_entry":
        conn.execute(
            "UPDATE trades SET state = 'CANCELED', last_action = ?, updated_at = ? WHERE id = ?",
            (action_name, now_iso, trade_id),
        )
    elif action_name == "exit_resistance":
        conn.execute(
            """
            UPDATE trades
            SET highest_hod = COALESCE(?, highest_hod),
                state = 'CLOSED',
                last_action = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (highest_hod, action_name, now_iso, trade_id),
        )


def _handle_manage(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    pass_type = str(payload.get("pass_type") or PASS_MANAGE_LOOP).strip() or PASS_MANAGE_LOOP
    actions_raw = payload.get("actions")
    if isinstance(actions_raw, list):
        actions = [a for a in actions_raw if isinstance(a, dict)]
    elif payload.get("action") and _pick_val(payload, "symbol", "ticker"):
        actions = [payload]
    else:
        actions = []

    unchanged = payload.get("unchanged") if isinstance(payload.get("unchanged"), list) else []
    skipped = payload.get("skipped") if isinstance(payload.get("skipped"), list) else []
    errors = payload.get("errors") if isinstance(payload.get("errors"), list) else []
    parse_error = bool(payload.get("parse_error")) or bool(errors)
    run_status = "error" if parse_error else "success"

    summary = str(
        payload.get("summary")
        or f"Actions: {len(actions)}, Unchanged: {len(unchanged)}, Skipped: {len(skipped)}, Errors: {len(errors)}"
    )
    run_id = _insert_run(conn, run_date, pass_type, execution_id, run_status, summary)

    error_detail_parts = [str(payload.get("stderr") or "").strip()]
    if errors:
        error_detail_parts.append(json.dumps(errors)[:500])
    error_detail = " | ".join(p for p in error_detail_parts if p)

    _insert_node_event(
        conn,
        run_id,
        run_date,
        pass_type,
        "Manage Open Positions",
        "error" if parse_error else "success",
        len(actions) + len(unchanged),
        summary[:500],
        error_detail if parse_error else "",
    )

    cycle_execute = payload.get("execute")
    for act in actions:
        _apply_trade_action(conn, run_date, act, cycle_execute)

    if cycle_execute is not False:
        now_iso = _now_iso()
        for item in unchanged:
            if not isinstance(item, dict):
                continue
            sym = str(_pick_val(item, "symbol", "ticker") or "").strip().upper()
            hod = _as_float(item.get("highest_hod"))
            if not sym or hod is None:
                continue
            trade_id = _find_active_trade_id(conn, run_date, sym)
            if trade_id is not None:
                conn.execute(
                    """
                    UPDATE trades
                    SET highest_hod = CASE
                        WHEN highest_hod IS NULL OR ? > highest_hod THEN ?
                        ELSE highest_hod
                    END,
                    updated_at = ?
                    WHERE id = ?
                    """,
                    (hod, hod, now_iso, trade_id),
                )

    telegram_node = str(payload.get("telegram_node") or "")
    telegram_msg = str(payload.get("telegram_message") or "")
    if telegram_node or telegram_msg:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            pass_type,
            telegram_node or "Send Position Update (Telegram)",
            str(payload.get("telegram_status") or "success"),
            1,
            telegram_msg[:500],
        )

    return run_id


def _handle_error(
    conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict
) -> int:
    node_name = str(payload.get("node_name") or "Unknown Node")
    error_message = str(payload.get("error_message") or "Unknown workflow error")
    pass_type = str(payload.get("pass_type") or PASS_ERROR).strip() or PASS_ERROR
    run_id = _insert_run(
        conn, run_date, pass_type, execution_id, "error", f"{node_name}: {error_message[:200]}"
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
    """Processes one logging command and writes rows to SQLite."""
    run_date = str(payload.get("run_date") or "").strip() or _today_et()
    raw_exec = payload.get("execution_id")
    execution_id = str(raw_exec) if raw_exec is not None and str(raw_exec) != "" else None

    conn = init_db(db_path)
    try:
        if command == "log-scan":
            run_id = _handle_scan(conn, run_date, execution_id, payload)
        elif command == "log-ai":
            run_id = _handle_ai(conn, run_date, execution_id, payload)
        elif command == "log-order":
            run_id = _handle_order(conn, run_date, execution_id, payload)
        elif command == "register-trade":
            run_id = _handle_register_trade(conn, run_date, execution_id, payload)
        elif command == "log-manage":
            run_id = _handle_manage(conn, run_date, execution_id, payload)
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
                    rows_raw = fh.read()
                parsed_rows = json.loads(rows_raw)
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
    parser = argparse.ArgumentParser(description="SQLite logger for The 1-Hour Trade n8n pipeline")
    parser.add_argument(
        "command",
        choices=["log-scan", "log-ai", "log-order", "register-trade", "log-manage", "log-error"],
        help="Logging checkpoint type",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("LOG_DB_PATH", DEFAULT_DB_PATH),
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
