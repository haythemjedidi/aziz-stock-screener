#!/usr/bin/env python3
"""
SQLite Run & Stock Pick Logger for the Andrew Aziz n8n Screener.

Stores unified daily execution records (`runs`, `node_events`, `stock_picks`)
in SQLite (WAL mode) so `08:45 ET` and `09:35 ET` passes can be inspected
together via the HTML log viewer.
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

DEFAULT_DB_PATH = "/workspace/logs/aziz/screener_logs.db"
ET_TZ = ZoneInfo("America/New_York")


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


def _coerce_rows(raw_rows) -> list[dict]:
    if isinstance(raw_rows, list):
        return [r for r in raw_rows if isinstance(r, dict)]
    if isinstance(raw_rows, str) and raw_rows.strip():
        try:
            parsed = json.loads(raw_rows)
            if isinstance(parsed, list):
                return [r for r in parsed if isinstance(r, dict)]
        except json.JSONDecodeError:
            return []
    return []


def init_db(db_path: str) -> sqlite3.Connection:
    """Initializes SQLite database schema in WAL mode and returns an open connection."""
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
        ticker = str(row.get("Ticker") or "").strip().upper()
        if not ticker:
            continue
        conn.execute(
            """
            INSERT INTO stock_picks (
                run_id, run_date, pass_type, ticker, track, price, gap_pct,
                move_3d_pct, pm_vol, atr, vwap, vs_vwap, or_5m, bias,
                stop_info, size_info, targets_info, catalyst, notes, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_date,
                pass_type,
                ticker,
                row.get("Track"),
                _as_float(row.get("Price")),
                _as_float(row.get("Gap %")),
                _as_float(row.get("3D Move %")),
                _as_int(row.get("PM Vol")),
                _as_float(row.get("ATR")),
                _as_float(row.get("VWAP")),
                row.get("vs VWAP"),
                row.get("5m OR"),
                row.get("Bias"),
                row.get("VWAP Stop (Risk/sh)"),
                row.get("Size"),
                row.get("2:1 / 3:1 Targets"),
                row.get("72h Catalyst Headlines"),
                row.get("Notes"),
                now,
            ),
        )


def _handle_premarket(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    rows = _coerce_rows(payload.get("rows") or payload.get("all_rows"))
    parse_error = bool(payload.get("parse_error"))
    has_candidates = bool(payload.get("has_candidates"))
    summary = str(payload.get("summary") or "")
    stderr = str(payload.get("stderr") or "")
    run_status = "error" if parse_error else "success"

    run_id = _insert_run(conn, run_date, "08:45 ET", execution_id, run_status, summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "08:45 ET",
        "Run Pre-Market Scan",
        "error" if parse_error else "success",
        len(rows),
        f"Returned {len(rows)} row(s)",
        stderr if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "08:45 ET",
        "Parse Pre-Market Candidates",
        "error" if parse_error else "success",
        len(rows),
        summary,
        stderr if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "08:45 ET",
        "Has Pre-Market Candidates?",
        "success",
        1 if has_candidates else 0,
        "True branch (candidates found)" if has_candidates else "False branch (0 actionable candidates)",
    )
    _insert_stock_picks(conn, run_id, run_date, "08:45 ET", rows)
    return run_id


def _handle_ai(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    run_id = _find_latest_run(conn, run_date, "08:45 ET", execution_id)
    if run_id is None:
        run_id = _insert_run(conn, run_date, "08:45 ET", execution_id, "success", "AI follow-up")

    ai_output = str(payload.get("ai_output") or "")
    watchlist_tickers = str(payload.get("watchlist_tickers") or "")
    telegram_node = str(payload.get("telegram_node") or "Send Pre-Market Watchlist (Telegram)")
    telegram_status = str(payload.get("telegram_status") or "success")
    telegram_msg = str(payload.get("telegram_message") or "")
    has_candidates = payload.get("has_candidates")

    if has_candidates is False:
        _insert_node_event(
            conn, run_id, run_date, "08:45 ET", "Save Watchlist", "skipped", 0, "No candidates"
        )
        _insert_node_event(
            conn,
            run_id,
            run_date,
            "08:45 ET",
            "AI Catalyst Evaluator (Optional)",
            "skipped",
            0,
            "Skipped (0 pre-market candidates)",
        )
    else:
        _insert_node_event(
            conn,
            run_id,
            run_date,
            "08:45 ET",
            "Save Watchlist",
            "success",
            len(watchlist_tickers.split()) if watchlist_tickers else 0,
            watchlist_tickers,
        )
        _insert_node_event(
            conn,
            run_id,
            run_date,
            "08:45 ET",
            "AI Catalyst Evaluator (Optional)",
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
            "SELECT id, ticker, bias FROM stock_picks WHERE run_id = ?", (run_id,)
        ).fetchall()
        actionable_tickers = [
            r[1]
            for r in rows
            if r[2] not in ("FILTERED OUT", "SKIP (ATR Exhausted)")
            and (evaluated_set is None or r[1].upper() in evaluated_set)
        ]
        decisions = parse_ai_decisions(ai_output, actionable_tickers)
        for pick_id, ticker, bias in rows:
            if ticker in decisions:
                dec, note = decisions[ticker]
            elif bias in ("FILTERED OUT", "SKIP (ATR Exhausted)"):
                dec, note = ("not_run", "Filtered prior to AI")
            else:
                dec, note = ("not_run", "")
            conn.execute(
                "UPDATE stock_picks SET ai_decision = ?, ai_note = ? WHERE id = ?",
                (dec, note, pick_id),
            )

    _insert_node_event(
        conn,
        run_id,
        run_date,
        "08:45 ET",
        telegram_node,
        telegram_status,
        1,
        telegram_msg[:500],
    )
    return run_id


def _handle_open(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    rows = _coerce_rows(payload.get("rows") or payload.get("all_rows"))
    has_actionable = bool(payload.get("has_actionable"))
    summary = str(payload.get("summary") or "")
    top_ticker = str(payload.get("top_ticker") or "")
    stderr = str(payload.get("stderr") or "")
    parse_error = bool(payload.get("parse_error"))
    run_status = "error" if parse_error else "success"

    run_id = _insert_run(conn, run_date, "09:35 ET", execution_id, run_status, summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "09:35 ET",
        "Refresh Finalists (5m OR & ATR Check)",
        "error" if parse_error else "success",
        len(rows),
        f"Refreshed {len(rows)} row(s)",
        stderr if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "09:35 ET",
        "Evaluate 9:35 Setups",
        "error" if parse_error else "success",
        len(rows),
        summary[:500],
        stderr if parse_error else "",
    )
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "09:35 ET",
        "Actionable Setup Found?",
        "success",
        1 if has_actionable else 0,
        f"Top setup: {top_ticker}" if has_actionable else "No actionable setup",
    )
    _insert_stock_picks(conn, run_id, run_date, "09:35 ET", rows)
    return run_id


def _handle_order(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    run_id = _find_latest_run(conn, run_date, "09:35 ET", execution_id)
    if run_id is None:
        run_id = _insert_run(conn, run_date, "09:35 ET", execution_id, "success", "09:35 ET order")

    batch_orders = payload.get("orders")
    if isinstance(batch_orders, list):
        submitted_cnt = 0
        dry_cnt = 0
        err_cnt = 0
        for item in batch_orders:
            if not isinstance(item, dict):
                continue
            sym = str(item.get("ticker") or "").strip().upper()
            act = str(item.get("order_action") or "skipped")
            oid = str(item.get("order_id") or "")
            det = str(item.get("order_detail") or "")
            if act == "submitted":
                submitted_cnt += 1
            elif act == "dry_run":
                dry_cnt += 1
            elif act == "error":
                err_cnt += 1
            if sym:
                conn.execute(
                    """
                    UPDATE stock_picks
                    SET order_action = ?, order_id = ?, order_detail = ?
                    WHERE run_id = ? AND ticker = ?
                    """,
                    (act, oid or None, det[:500], run_id, sym),
                )
        summary_msg = str(
            payload.get("summary")
            or f"Processed {len(batch_orders)} ORB order(s): submitted={submitted_cnt} dry_run={dry_cnt} errors={err_cnt}"
        )
        node_status = "error" if (err_cnt > 0 and submitted_cnt == 0 and dry_cnt == 0) else (
            "skipped" if len(batch_orders) == 0 else "success"
        )
        _insert_node_event(
            conn,
            run_id,
            run_date,
            "09:35 ET",
            "Execute Paper OTO Orders",
            node_status,
            len(batch_orders),
            summary_msg[:500],
            str(payload.get("error_detail") or ""),
        )
        telegram_node = str(payload.get("telegram_node") or "Send 9:35 Setup & Execution (Telegram)")
        telegram_status = str(payload.get("telegram_status") or "success")
        telegram_msg = str(payload.get("telegram_message") or "")
        _insert_node_event(
            conn, run_id, run_date, "09:35 ET", telegram_node, telegram_status, 1, telegram_msg[:500]
        )
        return run_id

    ticker = str(payload.get("ticker") or "").strip().upper()
    order_detail = str(payload.get("order_detail") or "")
    order_action = str(payload.get("order_action") or "")
    if not order_action:
        if "PAPER ORDER SUBMITTED!" in order_detail:
            order_action = "submitted"
        elif "DRY-RUN MODE" in order_detail:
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
        "09:35 ET",
        "Execute Paper Bracket Order",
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
            "Send 9:35 Setup & Execution (Telegram)"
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
        "09:35 ET",
        telegram_node,
        telegram_status,
        1,
        telegram_msg[:500],
    )
    return run_id


def _handle_eod(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    errors = payload.get("errors") or []
    summary = str(payload.get("summary") or "EoD Close 15:59 ET")
    run_status = "error" if errors else "success"
    run_id = _insert_run(conn, run_date, "15:59 ET", execution_id, run_status, summary[:300])

    closed_positions = payload.get("closed_positions") or []
    cancelled_orders = payload.get("cancelled_orders") or []
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "15:59 ET",
        "Run EoD Close (15:59 ET)",
        "error" if errors else "success",
        len(closed_positions),
        summary[:500],
        "; ".join(str(e) for e in errors)[:500],
    )

    now = _now_iso()
    mode = str(payload.get("mode") or "dry_run")
    for pos in closed_positions:
        if not isinstance(pos, dict):
            continue
        sym = str(pos.get("symbol") or "").strip().upper()
        if not sym:
            continue
        side_str = str(pos.get("side") or "").upper()
        bias = "LONG" if side_str == "LONG" else ("SHORT" if side_str == "SHORT" else side_str or "-")
        pnl_val = _as_float(pos.get("pnl")) or 0.0
        exit_px = _as_float(pos.get("exit_price"))
        qty_val = _as_float(pos.get("qty")) or 0.0
        order_id = str(pos.get("order_id") or "")
        order_action = "closed" if mode == "executed" and pos.get("status") != "error" else (
            "error" if pos.get("status") == "error" else "dry_run"
        )
        conn.execute(
            """
            INSERT INTO stock_picks (
                run_id, run_date, pass_type, ticker, track, price,
                bias, size_info, notes, order_action, order_id, order_detail, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                run_date,
                "15:59 ET",
                sym,
                "EoD Close",
                exit_px,
                bias,
                f"{qty_val:g} sh",
                f"Cancelled open orders: {len(cancelled_orders)}",
                order_action,
                order_id or None,
                f"EoD P&L: ${pnl_val:+,.2f} ({mode})",
                now,
            ),
        )

    telegram_node = str(payload.get("telegram_node") or "Send EoD Summary (Telegram)")
    telegram_status = str(payload.get("telegram_status") or "success")
    telegram_msg = str(payload.get("telegram_message") or summary)
    _insert_node_event(
        conn,
        run_id,
        run_date,
        "15:59 ET",
        telegram_node,
        telegram_status,
        1,
        telegram_msg[:500],
    )
    return run_id


def _handle_error(conn: sqlite3.Connection, run_date: str, execution_id: str | None, payload: dict) -> int:
    node_name = str(payload.get("node_name") or "Unknown Node")
    error_message = str(payload.get("error_message") or "Unknown workflow error")
    pass_type = str(payload.get("pass_type") or "error")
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
        if command == "log-premarket":
            run_id = _handle_premarket(conn, run_date, execution_id, payload)
        elif command == "log-ai":
            run_id = _handle_ai(conn, run_date, execution_id, payload)
        elif command == "log-open":
            run_id = _handle_open(conn, run_date, execution_id, payload)
        elif command == "log-order":
            run_id = _handle_order(conn, run_date, execution_id, payload)
        elif command == "log-eod":
            run_id = _handle_eod(conn, run_date, execution_id, payload)
        elif command == "log-error":
            run_id = _handle_error(conn, run_date, execution_id, payload)
        else:
            raise ValueError(f"Unsupported log command: {command}")
        conn.commit()
        return run_id
    finally:
        conn.close()


def _load_payload(args: argparse.Namespace) -> dict:
    if args.payload_b64:
        raw = base64.b64decode(args.payload_b64).decode("utf-8")
    elif args.payload_file:
        with open(args.payload_file, "r", encoding="utf-8") as fh:
            raw = fh.read()
    else:
        raw = sys.stdin.read()
    payload = json.loads(raw) if raw.strip() else {}
    if getattr(args, "rows_file", "") and os.path.exists(args.rows_file):
        with open(args.rows_file, "r", encoding="utf-8") as fh:
            payload["rows"] = fh.read()
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="SQLite logger for Andrew Aziz n8n screener")
    parser.add_argument(
        "command",
        choices=["log-premarket", "log-ai", "log-open", "log-order", "log-eod", "log-error"],
        help="Logging checkpoint type",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("AZIZ_DB_PATH") or os.environ.get("LOG_DB_PATH") or DEFAULT_DB_PATH,
        help="Path to SQLite database file",
    )
    parser.add_argument("--payload-b64", default="", help="Base64-encoded JSON payload")
    parser.add_argument("--payload-file", default="", help="Path to JSON payload file")
    parser.add_argument("--rows-file", default="", help="Optional path to JSON rows array file")
    args = parser.parse_args()

    payload = _load_payload(args)
    run_id = handle_event(args.db, args.command, payload)
    print(json.dumps({"ok": True, "run_id": run_id, "command": args.command}))


if __name__ == "__main__":
    main()
