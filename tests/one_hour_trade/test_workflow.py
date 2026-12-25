import json
import os
import re
import shutil
import subprocess
import unittest
import uuid
from pathlib import Path

WORKFLOW_PATH = Path("n8n/one-hour-trade/One_Hour_Trade.json")
COMPOSE_PATH = Path("n8n/docker-compose.yml")
README_PATH = Path("n8n/one-hour-trade/README.md")
PROJECT_DIR = Path("n8n/one-hour-trade")
TEXT_SUFFIXES = {".py", ".json", ".yml", ".yaml", ".md", ".txt", ".example", ""}

EMOJI_RE = re.compile(
    "["
    "\U0001F1E6-\U0001F1FF"  # flags
    "\U0001F300-\U0001F5FF"  # misc symbols & pictographs
    "\U0001F600-\U0001F64F"  # emoticons
    "\U0001F680-\U0001F6FF"  # transport & map
    "\U0001F700-\U0001F77F"  # alchemical symbols
    "\U0001F780-\U0001F7FF"  # geometric extended
    "\U0001F800-\U0001F8FF"  # supplemental arrows-C
    "\U0001F900-\U0001F9FF"  # supplemental symbols & pictographs
    "\U0001FA00-\U0001FAFF"  # symbols & pictographs ext-A
    "\u2600-\u26FF"          # misc symbols
    "\u2700-\u27BF"          # dingbats
    "\uFE0F"                 # emoji variation selector
    "]+"
)


class TestOneHourWorkflow(unittest.TestCase):
    def test_workflow_structure_schedules_and_connections(self):
        with WORKFLOW_PATH.open("r", encoding="utf-8") as fh:
            wf = json.load(fh)

        settings = wf.get("settings", {})
        self.assertEqual(settings.get("timezone"), "America/New_York")
        self.assertEqual(settings.get("errorWorkflow"), wf["id"])

        nodes = wf["nodes"]
        nodes_by_name = {n["name"]: n for n in nodes}
        self.assertEqual(len(nodes_by_name), len(nodes), "Duplicate node names found")

        seen_ids = set()
        for node in nodes:
            parsed_uuid = uuid.UUID(node["id"])
            self.assertEqual(str(parsed_uuid), node["id"])
            self.assertNotIn(node["id"], seen_ids)
            seen_ids.add(node["id"])

        cron_expressions = []
        for node in nodes:
            if node["type"] == "n8n-nodes-base.scheduleTrigger":
                for interval in node["parameters"]["rule"]["interval"]:
                    if interval.get("field") == "cronExpression":
                        cron_expressions.append(interval["expression"])
        self.assertIn("35,40 9 * * 1-5", cron_expressions)
        self.assertIn("45,47,50 9 * * 1-5", cron_expressions)
        self.assertIn("46-59 9 * * 1-5", cron_expressions)
        self.assertIn("0-30 10 * * 1-5", cron_expressions)

        conns = wf["connections"]
        for src, outputs in conns.items():
            self.assertIn(src, nodes_by_name, f"Unknown connection source: {src}")
            for branch_list in outputs.values():
                for targets in branch_list:
                    for target in targets:
                        self.assertIn(
                            target["node"],
                            nodes_by_name,
                            f"Unknown connection target: {target['node']}",
                        )

        self.assertIn("Error Trigger", nodes_by_name)
        self.assertEqual(nodes_by_name["Error Trigger"]["type"], "n8n-nodes-base.errorTrigger")
        self.assertEqual(
            [t["node"] for t in conns["Error Trigger"]["main"][0]],
            ["Log Workflow Error"],
        )

        # Scan scripts
        for scan_node_name in ("Run Pre-ORB Runner Scan", "Run 1-Hour Runner Scan"):
            self.assertIn(scan_node_name, nodes_by_name)
            cmd = nodes_by_name[scan_node_name]["parameters"]["command"]
            self.assertIn(
                "/workspace/aziz-stock-screener/n8n/one-hour-trade/scripts/scan_runners.py", cmd
            )
            self.assertIn("--all", cmd)
            self.assertIn("--json", cmd)

        # Entry execution order node
        order_node = nodes_by_name["Place Stop-Limit OTO Order"]
        self.assertEqual(order_node.get("onError"), "continueRegularOutput")
        order_cmd = order_node["parameters"]["command"]
        self.assertIn(
            "/workspace/aziz-stock-screener/n8n/one-hour-trade/scripts/place_oto_order.py",
            order_cmd,
        )
        self.assertIn("--hod-15m", order_cmd)
        self.assertIn("--pullback-low", order_cmd)
        self.assertIn("--next-resistance", order_cmd)
        self.assertIn("--execute", order_cmd)
        self.assertIn("--json", order_cmd)

        # Order Placed? gates Register Trade in SQLite
        self.assertEqual(
            [t["node"] for t in conns["Place Stop-Limit OTO Order"]["main"][0]],
            ["Order Placed?"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Order Placed?"]["main"][0]],
            ["Register Trade in SQLite"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Order Placed?"]["main"][1]],
            ["Send Entry & OTO Summary (Telegram)"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Register Trade in SQLite"]["main"][0]],
            ["Send Entry & OTO Summary (Telegram)"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Send Entry & OTO Summary (Telegram)"]["main"][0]],
            ["Log Order & Telegram"],
        )

        # Optional AI node wiring and error handling
        ai_node = nodes_by_name["AI Flag & Catalyst Sanity Check (Optional)"]
        self.assertEqual(ai_node["type"], "@n8n/n8n-nodes-langchain.agent")
        self.assertEqual(ai_node.get("onError"), "continueRegularOutput")
        self.assertEqual(
            [t["node"] for t in conns["Has Qualified Setups?"]["main"][0]],
            ["AI Flag & Catalyst Sanity Check (Optional)"],
        )
        self.assertEqual(
            [t["node"] for t in conns["AI Flag & Catalyst Sanity Check (Optional)"]["main"][0]],
            ["Parse AI Selection"],
        )
        self.assertEqual(
            [t["node"] for t in conns["DeepSeek Chat Model"]["ai_languageModel"][0]],
            ["AI Flag & Catalyst Sanity Check (Optional)"],
        )
        self.assertEqual(
            [t["node"] for t in conns["SearXNG Web Search"]["ai_tool"][0]],
            ["AI Flag & Catalyst Sanity Check (Optional)"],
        )
        self.assertIn(
            "isExecuted",
            nodes_by_name["Log AI Evaluation"]["parameters"]["command"],
        )

        # Management branch avoids Telegram spam on false branch
        manage_node = nodes_by_name["Manage Positions"]
        self.assertIn(
            "/workspace/aziz-stock-screener/n8n/one-hour-trade/scripts/manage_position.py",
            manage_node["parameters"]["command"],
        )
        self.assertIn("--execute", manage_node["parameters"]["command"])
        self.assertIn("--json", manage_node["parameters"]["command"])
        self.assertEqual(
            [t["node"] for t in conns["Has Stop Updates or Exits?"]["main"][0]],
            ["Send Stop Update (Telegram)"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Send Stop Update (Telegram)"]["main"][0]],
            ["Log Manage Tick"],
        )
        self.assertEqual(
            [t["node"] for t in conns["Has Stop Updates or Exits?"]["main"][1]],
            ["Log Manage Tick"],
        )

        # All logging nodes use log_run.py + --payload-b64 + continueRegularOutput
        log_nodes = [
            "Log Pre-ORB Scan",
            "Log ORB Scan",
            "Log AI Evaluation",
            "Register Trade in SQLite",
            "Log Order & Telegram",
            "Log Manage Tick",
            "Log Workflow Error",
        ]
        for name in log_nodes:
            self.assertIn(name, nodes_by_name)
            node = nodes_by_name[name]
            self.assertEqual(node.get("onError"), "continueRegularOutput")
            cmd = node["parameters"]["command"]
            self.assertIn(
                "/workspace/aziz-stock-screener/n8n/one-hour-trade/scripts/log_run.py", cmd
            )
            self.assertIn("--payload-b64", cmd)

        self.assertIn(
            "log-scan --rows-file /tmp/one_hour_pre_or_rows.json",
            nodes_by_name["Log Pre-ORB Scan"]["parameters"]["command"],
        )
        self.assertIn(
            "log-scan --rows-file /tmp/one_hour_orb_rows.json",
            nodes_by_name["Log ORB Scan"]["parameters"]["command"],
        )

        # All Telegram nodes use env var chat ID; upstream Telegram nodes continue on error
        telegram_nodes = [n for n in nodes if n["type"] == "n8n-nodes-base.telegram"]
        self.assertGreaterEqual(len(telegram_nodes), 4)
        for tn in telegram_nodes:
            self.assertEqual(
                tn["parameters"].get("chatId"), "={{ $env.TELEGRAM_CHAT_ID }}"
            )

        upstream_telegram_nodes = [
            "Send Entry & OTO Summary (Telegram)",
            "Send AI Discarded Alert (Telegram)",
            "Send No Qualified Setups (Telegram)",
            "Send Stop Update (Telegram)",
        ]
        for tg_name in upstream_telegram_nodes:
            self.assertEqual(
                nodes_by_name[tg_name].get("onError"),
                "continueRegularOutput",
                f"{tg_name} must set onError=continueRegularOutput so downstream log_run.py executes",
            )

        # Every Telegram node that feeds a downstream node must continue on error
        for tn in telegram_nodes:
            if tn["name"] in conns:
                self.assertEqual(
                    tn.get("onError"),
                    "continueRegularOutput",
                    f"{tn['name']} feeds downstream node(s) and must set onError=continueRegularOutput",
                )

    def test_code_nodes_runtime_with_node(self):
        node_bin = "/usr/local/bin/node" if os.path.exists("/usr/local/bin/node") else shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available")

        with WORKFLOW_PATH.open("r", encoding="utf-8") as fh:
            wf = json.load(fh)
        nodes_by_name = {n["name"]: n for n in wf["nodes"]}

        parse_runners_js = nodes_by_name["Parse Runner Candidates"]["parameters"]["jsCode"]
        parse_ai_js = nodes_by_name["Parse AI Selection"]["parameters"]["jsCode"]
        parse_manage_js = nodes_by_name["Parse Management Actions"]["parameters"]["jsCode"]

        driver = """
const assert = require('assert');
const [runnersCode, aiCode, manageCode] = JSON.parse(process.argv[1]);

const runRunners = (stdout, exitCode = 0, stderr = '') => {
  const fn = new Function('$input', runnersCode);
  return fn({ first: () => ({ json: { stdout, stderr, exitCode } }) })[0].json;
};

const runAi = (inputJson, scanJson) => {
  const fn = new Function('$input', '$', aiCode);
  return fn(
    { first: () => ({ json: inputJson }) },
    (name) => {
      assert.strictEqual(name, 'Parse Runner Candidates');
      return { item: { json: scanJson } };
    }
  )[0].json;
};

const runManage = (stdout, exitCode = 0, stderr = '') => {
  const fn = new Function('$input', manageCode);
  return fn({ first: () => ({ json: { stdout, stderr, exitCode } }) })[0].json;
};

// 1. OR Ready === false prevents order branch even if Status === QUALIFIED
const preOrRows = [
  {
    Ticker: 'DGLY',
    'Scan Match': 'PRIMARY (30x RVOL)',
    Price: 5.10,
    'Gain %': 8.5,
    'Gap %': 4.0,
    'Today Vol': 450000,
    'TOD RVOL': 36.2,
    'OR Ready': false,
    '15m HOD': 5.20,
    'Pullback Low': 4.90,
    'Entry Stop': 5.21,
    'Entry Limit': 5.21,
    'Stop Loss': 4.89,
    'Risk/Share': 0.32,
    'Next Resistance': 7.50,
    'R:R': 7.16,
    'Green Flags': 'Break above 50-SMA',
    'Red Flags': '',
    Candles: '5m: Hammer',
    Size: '1,000 sh',
    Status: 'QUALIFIED',
    'Rejection Reasons': ''
  }
];
const preOrRes = runRunners(JSON.stringify(preOrRows));
assert.strictEqual(preOrRes.hasQualified, false);
assert.strictEqual(preOrRes.count, 0);
assert.strictEqual(preOrRes.parseError, false);

// 2. Malformed scan JSON sets parseError and prevents order branch
const badScanRes = runRunners('not-json', 1, 'traceback line');
assert.strictEqual(badScanRes.hasQualified, false);
assert.strictEqual(badScanRes.parseError, true);

// 3. OR Ready === true + QUALIFIED rows pass through, FILTERED OUT excluded
const orbRows = [
  {
    Ticker: 'DGLY',
    'Scan Match': 'PRIMARY+SECONDARY',
    Price: 5.10,
    'Gain %': 10.2,
    'Gap %': 5.0,
    'Today Vol': 600000,
    'TOD RVOL': 41.0,
    'OR Ready': true,
    '15m HOD': 5.20,
    'Pullback Low': 4.90,
    'Entry Stop': 5.21,
    'Entry Limit': 5.21,
    'Stop Loss': 4.89,
    'Risk/Share': 0.32,
    'Next Resistance': 7.50,
    'R:R': 7.16,
    'Green Flags': 'Support below ($4.95); Break above 50-SMA',
    'Red Flags': '',
    Candles: '5m: Hammer',
    Size: '1,000 sh',
    Status: 'QUALIFIED',
    'Rejection Reasons': ''
  },
  {
    Ticker: 'ON',
    'Scan Match': 'SECONDARY (+6%)',
    Price: 6.40,
    'Gain %': 7.1,
    'Gap %': 3.2,
    'Today Vol': 250000,
    'TOD RVOL': 18.0,
    'OR Ready': true,
    '15m HOD': 6.50,
    'Pullback Low': 6.10,
    'Entry Stop': 6.51,
    'Entry Limit': 6.51,
    'Stop Loss': 6.09,
    'Risk/Share': 0.42,
    'Next Resistance': null,
    'R:R': 99.0,
    'Green Flags': 'New long-term high',
    'Red Flags': '',
    Candles: '',
    Size: '800 sh',
    Status: 'QUALIFIED',
    'Rejection Reasons': ''
  },
  {
    Ticker: 'FAIL',
    'Scan Match': 'SECONDARY (+6%)',
    Price: 3.10,
    'Gain %': 6.2,
    'Gap %': 26.0,
    'Today Vol': 100000,
    'TOD RVOL': 5.0,
    'OR Ready': true,
    '15m HOD': 3.20,
    'Pullback Low': 3.00,
    'Entry Stop': 3.21,
    'Entry Limit': 3.21,
    'Stop Loss': 2.99,
    'Risk/Share': 0.22,
    'Next Resistance': 3.50,
    'R:R': 1.32,
    'Green Flags': '',
    'Red Flags': 'Large gap up',
    Candles: '',
    Size: '0 sh',
    Status: 'FILTERED OUT',
    'Rejection Reasons': 'Missing Green Flags'
  }
];
const orbRes = runRunners(JSON.stringify(orbRows));
assert.strictEqual(orbRes.hasQualified, true);
assert.strictEqual(orbRes.count, 2);
assert.deepStrictEqual(orbRes.candidateTickers, ['DGLY', 'ON']);

// 4. AI error / empty / whitespace / null / bypass disconnect -> deterministic fallback to #1 QUALIFIED
for (const badAi of [{ error: { message: 'timeout' } }, { output: '' }, { output: '   ' }, { output: null }, orbRes]) {
  const res = runAi(badAi, orbRes);
  assert.strictEqual(res.hasSelection, true);
  assert.strictEqual(res.usedFallback, true);
  assert.strictEqual(res.selectedTicker, 'DGLY');
  assert.strictEqual(res.hod15m, 5.20);
  assert.strictEqual(res.pullbackLow, 4.90);
  assert.strictEqual(res.nextResistance, 7.50);
  assert.strictEqual(res.hasNextResistance, true);
  assert.strictEqual(res.aiOutput, '');
}

// 5. AI unparseable prose -> deterministic fallback
const proseRes = runAi({ output: 'Unable to reach web search at this time.' }, orbRes);
assert.strictEqual(proseRes.hasSelection, true);
assert.strictEqual(proseRes.usedFallback, true);
assert.strictEqual(proseRes.selectedTicker, 'DGLY');

// 6. AI picks #2 ticker with null next resistance (and lowercase "on" must not falsely match)
const pickSecond = runAi(
  { output: 'ON - clean contract win on volume\\nDiscarded:\\n- DGLY: dilution rumor' },
  orbRes
);
assert.strictEqual(pickSecond.hasSelection, true);
assert.strictEqual(pickSecond.usedFallback, false);
assert.strictEqual(pickSecond.selectedTicker, 'ON');
assert.strictEqual(pickSecond.hod15m, 6.50);
assert.strictEqual(pickSecond.pullbackLow, 6.10);
assert.strictEqual(pickSecond.nextResistance, null);
assert.strictEqual(pickSecond.hasNextResistance, false);

// 7. AI discarding all picks -> hasSelection === false (single-line and multiline)
for (const discOut of [
  'No clean setups today.\\n**Discarded:** DGLY, ON',
  'No clean setups today.\\nDiscarded:\\n- DGLY: offering\\n- ON: rumor on desk',
]) {
  const res = runAi({ output: discOut }, orbRes);
  assert.strictEqual(res.hasSelection, false);
  assert.strictEqual(res.usedFallback, false);
  assert.strictEqual(res.selectedTicker, '');
  assert.strictEqual(res.telegramMessage, discOut);
}

// 8. Manage Positions: zero actions -> hasUpdates === false (no Telegram spam)
const quietManage = runManage(JSON.stringify({
  timestamp_et: '2026-12-23T09:50:00-05:00',
  execute: true,
  actions: [],
  unchanged: [{ symbol: 'DGLY', current_stop: 4.89, highest_hod: 5.30, reason: 'No adjustment' }],
  skipped: [],
  errors: [],
  has_updates: false
}));
assert.strictEqual(quietManage.hasUpdates, false);
assert.strictEqual(quietManage.parseError, false);
assert.strictEqual(quietManage.actions.length, 0);

// 9. Manage Positions: move_breakeven / trail_hod -> hasUpdates === true
for (const actType of ['move_breakeven', 'trail_hod']) {
  const updManage = runManage(JSON.stringify({
    timestamp_et: '2026-12-23T09:55:00-05:00',
    execute: true,
    actions: [{
      symbol: 'DGLY',
      action: actType,
      order_id: 'ord-123',
      old_stop: 4.89,
      new_stop: 5.21,
      highest_hod: 5.60,
      be_moved: true,
      executed: true,
      reason: 'Stop advanced'
    }],
    unchanged: [],
    skipped: [],
    errors: [],
    has_updates: true
  }));
  assert.strictEqual(updManage.hasUpdates, true);
  assert.strictEqual(updManage.parseError, false);
  assert.ok(updManage.telegramMessage.includes('DGLY'));
  assert.ok(updManage.telegramMessage.includes(actType));
}

// 10. Manage Positions: invalid JSON -> parseError === true, hasUpdates === false
const badManage = runManage('broken', 1, 'alpaca error');
assert.strictEqual(badManage.parseError, true);
assert.strictEqual(badManage.hasUpdates, false);
"""
        proc = subprocess.run(
            [node_bin, "-e", driver, json.dumps([parse_runners_js, parse_ai_js, parse_manage_js])],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_log_order_payload_forwards_dry_run_status_and_handles_telegram_error(self):
        node_bin = "/usr/local/bin/node" if os.path.exists("/usr/local/bin/node") else shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available")

        with WORKFLOW_PATH.open("r", encoding="utf-8") as fh:
            wf = json.load(fh)
        nodes_by_name = {n["name"]: n for n in wf["nodes"]}
        cmd = nodes_by_name["Log Order & Telegram"]["parameters"]["command"]
        match = re.search(r"\{\{([\s\S]+)\}\}", cmd)
        self.assertIsNotNone(match, "Expected n8n expression in Log Order & Telegram command")
        expr = match.group(1).strip()

        driver = """
const assert = require('assert');
const expr = process.argv[1];
const evalPayload = (orderJson, tgJson = {}) => {
  const saved = String.prototype.base64Encode;
  String.prototype.base64Encode = function() {
    return Buffer.from(this.valueOf(), 'utf8').toString('base64');
  };
  try {
    const fn = new Function('$execution', '$', '$input', `return (${expr});`);
    const b64 = fn(
      { id: 'exec-1' },
      (name) => {
        if (name === 'Parse AI Selection') {
          return { item: { json: { selectedTicker: 'DGLY', telegramMessage: 'summary' } } };
        }
        if (name === 'Place Stop-Limit OTO Order') {
          return { item: { json: orderJson } };
        }
        throw new Error('Unexpected node ref: ' + name);
      },
      { first: () => ({ json: tgJson }) }
    );
    return JSON.parse(Buffer.from(b64, 'base64').toString('utf8'));
  } finally {
    if (saved === undefined) delete String.prototype.base64Encode;
    else String.prototype.base64Encode = saved;
  }
};

// 1. Dry-run JSON output preserves status: 'dry_run' and executed: false
const dryRunPayload = evalPayload({
  stdout: JSON.stringify({ order_id: null, symbol: 'DGLY', executed: false, status: 'dry_run' }, null, 2),
  stderr: '',
  exitCode: 0,
});
assert.strictEqual(dryRunPayload.executed, false);
assert.strictEqual(dryRunPayload.status, 'dry_run');
assert.strictEqual(dryRunPayload.order_id, '');
assert.strictEqual(dryRunPayload.telegram_status, 'success');

// 2. Submitted order with upstream Telegram failure logs submitted + telegram_status='error'
const submittedPayload = evalPayload(
  {
    stdout: JSON.stringify({ order_id: 'ord-999', symbol: 'DGLY', executed: true, status: 'accepted' }, null, 2),
    stderr: '',
    exitCode: 0,
  },
  { error: { message: 'chat not found' } }
);
assert.strictEqual(submittedPayload.executed, true);
assert.strictEqual(submittedPayload.status, 'accepted');
assert.strictEqual(submittedPayload.order_id, 'ord-999');
assert.strictEqual(submittedPayload.telegram_status, 'error');

// 3. Error exit clears status/order_id and preserves stderr
const errPayload = evalPayload({ stdout: '', stderr: 'Error: Already extended', exitCode: 1 });
assert.strictEqual(errPayload.executed, false);
assert.strictEqual(errPayload.status, '');
assert.strictEqual(errPayload.order_id, '');
assert.strictEqual(errPayload.error_detail, 'Error: Already extended');
console.log(JSON.stringify(dryRunPayload));
"""
        proc = subprocess.run([node_bin, "-e", driver, expr], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        dry_run_payload = json.loads(proc.stdout.strip())
        self.assertEqual(dry_run_payload["status"], "dry_run")

        # Verify end-to-end compatibility with log_run.py
        import importlib.util
        import sqlite3
        import tempfile

        spec = importlib.util.spec_from_file_location(
            "one_hour_log_run", Path("n8n/one-hour-trade/scripts/log_run.py")
        )
        log_run = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(log_run)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "test.db")
            dry_run_payload["run_date"] = "2026-12-23"
            log_run.handle_event(
                db_path,
                "log-scan",
                {
                    "run_date": "2026-12-23",
                    "execution_id": dry_run_payload["execution_id"],
                    "pass_type": "orb_entry",
                    "has_candidates": True,
                    "rows": [{"Ticker": "DGLY", "Status": "QUALIFIED", "OR Ready": True}],
                },
            )
            log_run.handle_event(db_path, "log-order", dry_run_payload)
            conn = sqlite3.connect(db_path)
            try:
                row = conn.execute(
                    "SELECT order_action FROM stock_picks WHERE ticker = 'DGLY'"
                ).fetchone()
                node_row = conn.execute(
                    "SELECT status FROM node_events WHERE node_name = 'Execute Paper OTO Order'"
                ).fetchone()
            finally:
                conn.close()
            self.assertEqual(row[0], "dry_run")
            self.assertEqual(node_row[0], "success")

    def test_docker_compose_ports_and_no_emojis_across_project(self):
        compose_text = COMPOSE_PATH.read_text(encoding="utf-8")
        self.assertIn("5678:5678", compose_text)
        self.assertIn("5680:5680", compose_text)
        self.assertIn("5681:5681", compose_text)
        self.assertIn("127.0.0.1:8080:8080", compose_text)
        self.assertIn(":/workspace/aziz-stock-screener", compose_text)

        readme_text = README_PATH.read_text(encoding="utf-8")
        self.assertIn("Parse AI Selection", readme_text)
        self.assertIn("AI Flag & Catalyst Sanity Check (Optional)", readme_text)
        self.assertIn("n8n/", readme_text)

        gitignore_text = Path(".gitignore").read_text(encoding="utf-8")
        self.assertIn("n8n/one-hour-trade/logs/", gitignore_text)
        self.assertIn("n8n/aziz/logs/", gitignore_text)
        self.assertIn("n8n/.env", gitignore_text)

        offenders = []
        for path in sorted(PROJECT_DIR.rglob("*")):
            if not path.is_file():
                continue
            if "__pycache__" in path.parts or "logs" in path.parts:
                continue
            if path.suffix.lower() not in TEXT_SUFFIXES:
                continue
            if path.name.startswith(".") and path.name != ".env.example":
                continue
            content = path.read_text(encoding="utf-8")
            match = EMOJI_RE.search(content)
            if match:
                offenders.append(f"{path}: {match.group(0)!r}")

        test_content = Path(__file__).read_text(encoding="utf-8")
        # Only verify this test file itself has no literal emojis outside regex escapes
        self.assertIsNone(EMOJI_RE.search(test_content))
        self.assertEqual(offenders, [], f"Emoji codepoints found: {offenders}")

    def test_telegram_messages_truncated_and_all_expressions_parse(self):
        node_bin = "/usr/local/bin/node" if os.path.exists("/usr/local/bin/node") else shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available")

        with WORKFLOW_PATH.open("r", encoding="utf-8") as fh:
            wf = json.load(fh)

        expected_tg_names = {
            "Send Pre-ORB Preview (Telegram)",
            "Send Entry & OTO Summary (Telegram)",
            "Send AI Discarded Alert (Telegram)",
            "Send No Qualified Setups (Telegram)",
            "Send Stop Update (Telegram)",
        }
        tg_nodes = {n["name"]: n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.telegram"}
        self.assertEqual(set(tg_nodes.keys()), expected_tg_names)

        tg_exprs = {}
        for name, node in tg_nodes.items():
            text_val = node["parameters"]["text"]
            self.assertTrue(text_val.startswith("={{"), f"{name} text must start with ={{")
            self.assertTrue(text_val.endswith("}}"), f"{name} text must end with }}")
            self.assertIn(".slice(0, 4000)", text_val, f"{name} text must slice to <= 4000 chars")
            tg_exprs[name] = text_val[3:-2].strip()

        all_exprs = []

        def collect_exprs(obj, path):
            if isinstance(obj, str) and obj.startswith("="):
                for m in re.finditer(r"\{\{([\s\S]*?)\}\}", obj):
                    all_exprs.append({"path": path, "expr": m.group(1).strip()})
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    collect_exprs(v, f"{path}.{k}")
            elif isinstance(obj, list):
                for i, v in enumerate(obj):
                    collect_exprs(v, f"{path}[{i}]")

        for node in wf["nodes"]:
            collect_exprs(node.get("parameters", {}), node["name"])
        self.assertGreaterEqual(len(all_exprs), 23)

        driver = """
const assert = require('assert');
const { tgExprs, allExprs } = JSON.parse(process.argv[1]);

// 1. Every {{ ... }} expression across all workflow nodes compiles as valid JS
for (const item of allExprs) {
  try {
    new Function('$input', '$', '$json', '$env', '$execution', `return (${item.expr});`);
  } catch (err) {
    throw new Error(`Invalid JS expression at ${item.path}: ${err.message}`);
  }
}

// 2. Oversized (>5000-char) payloads evaluate to <= 4000 chars on all 5 Telegram nodes
const big = 'X'.repeat(5500);
const nodeData = {
  'Parse Pre-ORB Preview': { previewSummary: big },
  'Parse AI Selection': { telegramMessage: big },
  'Place Stop-Limit OTO Order': { stdout: 'Y'.repeat(5500), stderr: '' },
  'Parse Runner Candidates': { deterministicSummary: big },
  'Parse Management Actions': { telegramMessage: big },
};
const mockDollar = (name) => ({ item: { json: nodeData[name] || {} } });

for (const [name, expr] of Object.entries(tgExprs)) {
  const fn = new Function('$', `return (${expr});`);
  const result = fn(mockDollar);
  assert.strictEqual(typeof result, 'string', `${name} must return a string`);
  assert.strictEqual(result.length, 4000, `${name} must truncate >5000-char payload to 4000 chars`);
}

// 3. Null/empty fields do not throw
const emptyDollar = () => ({ item: { json: {} } });
for (const [name, expr] of Object.entries(tgExprs)) {
  const fn = new Function('$', `return (${expr});`);
  const result = fn(emptyDollar);
  assert.strictEqual(typeof result, 'string', `${name} must return a string on empty input`);
  assert.ok(result.length <= 4000, `${name} exceeded 4000 chars on empty input`);
}
"""
        proc = subprocess.run(
            [node_bin, "-e", driver, json.dumps({"tgExprs": tg_exprs, "allExprs": all_exprs})],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
