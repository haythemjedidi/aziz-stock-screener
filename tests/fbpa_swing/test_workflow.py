import json
import os
import re
import shutil
import subprocess
import unittest
import uuid

_WORKTREE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_WORKFLOW_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing", "FBPA_Swing.json")
_COMPOSE_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "docker-compose.yml")
_FBPA_DIR = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing")
_ROOT_N8N_README_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "README.md")
_FBPA_README_PATH = os.path.join(_WORKTREE_ROOT, "n8n", "fbpa-swing", "README.md")

EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0F]")
_TEXT_EXTS = (".py", ".json", ".md", ".ipynb", ".yml", ".yaml", ".txt")


def _assert_uuid_v4(testcase: unittest.TestCase, value: object, label: str) -> None:
    testcase.assertIsInstance(value, str, f"{label} must be a string UUID v4")
    parsed = uuid.UUID(str(value))
    testcase.assertEqual(parsed.version, 4, f"{label}={value!r} is not UUID v4")
    testcase.assertEqual(str(parsed), str(value).lower(), f"{label}={value!r} is not canonical UUID")


class TestFbpaWorkflow(unittest.TestCase):
    def _load_workflow(self) -> dict:
        with open(_WORKFLOW_PATH, "r", encoding="utf-8") as fh:
            return json.load(fh)

    def test_workflow_structure_schedules_commands_and_connections(self):
        wf = self._load_workflow()

        _assert_uuid_v4(self, wf.get("id"), "workflow.id")
        _assert_uuid_v4(self, wf.get("versionId"), "workflow.versionId")
        self.assertFalse(wf.get("active", False))

        settings = wf.get("settings", {})
        self.assertEqual(settings.get("timezone"), "America/New_York")
        self.assertEqual(settings.get("errorWorkflow"), wf["id"])

        nodes = wf.get("nodes", [])
        self.assertGreater(len(nodes), 0)

        seen_ids: set[str] = {wf["id"]}
        seen_names: set[str] = set()
        nodes_by_name: dict[str, dict] = {}
        for node in nodes:
            name = node.get("name", "")
            self.assertTrue(name, "Node must have a non-empty name")
            self.assertNotIn(name, seen_names, f"Duplicate node name: {name}")
            seen_names.add(name)

            nid = node.get("id")
            _assert_uuid_v4(self, nid, f"node[{name}].id")
            self.assertNotIn(nid, seen_ids, f"Duplicate UUID: {nid}")
            seen_ids.add(nid)
            nodes_by_name[name] = node

        # Pass 1 and Pass 2 schedule crons
        pass1_sched = nodes_by_name["Post-Close Schedule (16:05 ET)"]
        self.assertEqual(pass1_sched["type"], "n8n-nodes-base.scheduleTrigger")
        self.assertEqual(
            pass1_sched["parameters"]["rule"]["interval"][0]["expression"],
            "5 16 * * 1-5",
        )

        pass2_sched = nodes_by_name["Market Open Schedule (09:31 ET)"]
        self.assertEqual(pass2_sched["type"], "n8n-nodes-base.scheduleTrigger")
        self.assertEqual(
            pass2_sched["parameters"]["rule"]["interval"][0]["expression"],
            "31 9 * * 1-5",
        )

        # CLI commands
        eval_cmd = nodes_by_name["Evaluate FBPA Daily"]["parameters"]["command"]
        self.assertIn(
            "python3 /workspace/aziz-stock-screener/n8n/fbpa-swing/scripts/evaluate_daily.py "
            "--check spus --mode fbpa --feed iex --stop-loss-pct 15.0 --json",
            eval_cmd,
        )
        self.assertIn("/tmp/fbpa_eval_rows.json", eval_cmd)

        exec_cmd = nodes_by_name["Execute Pending FBPA Orders"]["parameters"]["command"]
        self.assertEqual(
            exec_cmd,
            "python3 /workspace/aziz-stock-screener/n8n/fbpa-swing/scripts/execute_orders.py "
            "--execute --feed iex --json",
        )

        # Error Trigger & log_run.py checkpoints
        self.assertEqual(
            nodes_by_name["Error Trigger"]["type"],
            "n8n-nodes-base.errorTrigger",
        )
        log_expectations = {
            "Log Skipped Market Day": "log-eval",
            "Log Daily Evaluation": "log-eval",
            "Log Open Execution": "log-exec",
            "Log Workflow Error": "log-error",
        }
        for name, subcmd in log_expectations.items():
            node = nodes_by_name[name]
            self.assertEqual(node.get("onError"), "continueRegularOutput", name)
            cmd = node["parameters"]["command"]
            self.assertIn(
                f"python3 /workspace/aziz-stock-screener/n8n/fbpa-swing/scripts/log_run.py {subcmd}",
                cmd,
            )
            self.assertIn("--payload-b64", cmd)

        self.assertIn(
            "--rows-file /tmp/fbpa_eval_rows.json",
            nodes_by_name["Log Daily Evaluation"]["parameters"]["command"],
        )

        # Telegram env placeholders and webhook UUIDs
        telegram_nodes = [n for n in nodes if n["type"] == "n8n-nodes-base.telegram"]
        self.assertEqual(len(telegram_nodes), 4)
        for tn in telegram_nodes:
            self.assertEqual(tn["parameters"].get("chatId"), "={{ $env.TELEGRAM_CHAT_ID }}")
            self.assertEqual(
                tn.get("credentials", {}).get("telegramApi", {}).get("id"),
                "={{ $env.TELEGRAM_CREDENTIAL_ID }}",
            )
            self.assertEqual(tn.get("onError"), "continueRegularOutput")
            _assert_uuid_v4(self, tn.get("webhookId"), f"node[{tn['name']}].webhookId")
            self.assertNotIn(tn["webhookId"], seen_ids)
            seen_ids.add(tn["webhookId"])

        # Connections sanity & exact pass topology
        conns = wf.get("connections", {})
        for src, outputs in conns.items():
            self.assertIn(src, nodes_by_name)
            for branch_list in outputs.values():
                for targets in branch_list:
                    for tgt in targets:
                        self.assertIn(tgt["node"], nodes_by_name)

        def _main_targets(src_name: str, branch: int = 0) -> list[str]:
            return [t["node"] for t in conns[src_name]["main"][branch]]

        # Pass 1
        self.assertEqual(_main_targets("Post-Close Schedule (16:05 ET)"), ["Evaluate FBPA Daily"])
        self.assertEqual(_main_targets("Evaluate FBPA Daily"), ["Parse Daily Evaluation"])
        self.assertEqual(_main_targets("Parse Daily Evaluation"), ["Market Day?"])
        self.assertEqual(_main_targets("Market Day?", 0), ["Has Pending Orders?"])
        self.assertEqual(_main_targets("Market Day?", 1), ["Log Skipped Market Day"])
        self.assertEqual(_main_targets("Has Pending Orders?", 0), ["Send Post-Close Plan (Telegram)"])
        self.assertEqual(_main_targets("Has Pending Orders?", 1), ["Send Post-Close Hold/Wait (Telegram)"])
        self.assertEqual(_main_targets("Send Post-Close Plan (Telegram)"), ["Log Daily Evaluation"])
        self.assertEqual(_main_targets("Send Post-Close Hold/Wait (Telegram)"), ["Log Daily Evaluation"])

        # Pass 2
        self.assertEqual(_main_targets("Market Open Schedule (09:31 ET)"), ["Execute Pending FBPA Orders"])
        self.assertEqual(_main_targets("Execute Pending FBPA Orders"), ["Parse Open Execution"])
        self.assertEqual(_main_targets("Parse Open Execution"), ["Has Execution Activity?"])
        self.assertEqual(_main_targets("Has Execution Activity?", 0), ["Send Open Execution (Telegram)"])
        self.assertEqual(_main_targets("Has Execution Activity?", 1), ["Send No Pending Orders (Telegram)"])
        self.assertEqual(_main_targets("Send Open Execution (Telegram)"), ["Log Open Execution"])
        self.assertEqual(_main_targets("Send No Pending Orders (Telegram)"), ["Log Open Execution"])

        # Error Trigger
        self.assertEqual(_main_targets("Error Trigger"), ["Log Workflow Error"])

    def test_code_nodes_runtime_edge_cases(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available")

        wf = self._load_workflow()
        nodes_by_name = {n["name"]: n for n in wf["nodes"]}
        eval_js = nodes_by_name["Parse Daily Evaluation"]["parameters"]["jsCode"]
        exec_js = nodes_by_name["Parse Open Execution"]["parameters"]["jsCode"]

        driver = """
const assert = require('assert');
const [evalCode, execCode] = JSON.parse(process.argv[1]);
const runCode = (code, stdout, exitCode = 0, stderr = '') => {
  const fn = new Function('$input', code);
  return fn({ first: () => ({ json: { stdout, stderr, exitCode } }) })[0].json;
};

// Pass 1: pending orders
const evalPending = runCode(evalCode, JSON.stringify({
  skipped: false,
  run_date: '2026-12-28',
  target_exec_date: '2026-12-29',
  mode: 'fbpa',
  universe: 'spus',
  has_pending_orders: true,
  pending_orders: [{ symbol: 'AAPL', action: 'Buy', planned_shares: 10 }],
  rows: [{ symbol: 'AAPL', action: 'Buy' }],
  summary: 'Evaluated 1 candidate; queued 1 pending order.',
  telegram_text: 'FBPA Swing Post-Close: Buy AAPL x10'
}));
assert.strictEqual(evalPending.isMarketDay, true);
assert.strictEqual(evalPending.hasPendingOrders, true);
assert.strictEqual(evalPending.skipped, false);
assert.strictEqual(evalPending.parse_error, false);
assert.strictEqual(evalPending.runDate, '2026-12-28');
assert.strictEqual(evalPending.mode, 'fbpa');
assert.strictEqual(evalPending.universe, 'spus');

// Pass 1: hold/wait (0 pending orders)
const evalQuiet = runCode(evalCode, JSON.stringify({
  skipped: false,
  run_date: '2026-12-28',
  mode: 'fbpa',
  universe: 'spus',
  has_pending_orders: false,
  pending_orders: [],
  rows: [{ symbol: 'MSFT', action: 'Hold' }],
  summary: 'No pending orders.',
  telegram_text: 'FBPA Swing Post-Close: Hold MSFT'
}));
assert.strictEqual(evalQuiet.isMarketDay, true);
assert.strictEqual(evalQuiet.hasPendingOrders, false);
assert.strictEqual(evalQuiet.parse_error, false);

// Pass 1: market closed skip
const evalSkip = runCode(evalCode, JSON.stringify({
  skipped: true,
  reason: 'market_closed',
  run_date: '2026-12-25',
  mode: 'fbpa',
  universe: 'spus',
  rows: [],
  summary: 'Skipped 2026-12-25: market_closed.',
  telegram_text: 'Skipped market closed'
}));
assert.strictEqual(evalSkip.isMarketDay, false);
assert.strictEqual(evalSkip.skipped, true);
assert.strictEqual(evalSkip.parse_error, false);
assert.strictEqual(evalSkip.reason, 'market_closed');

// Pass 1: malformed stdout and non-zero exit code
const evalBadJson = runCode(evalCode, 'not-json', 0, 'boom');
assert.strictEqual(evalBadJson.isMarketDay, false);
assert.strictEqual(evalBadJson.parse_error, true);
assert.strictEqual(evalBadJson.skipped, false);
const evalBadExit = runCode(evalCode, JSON.stringify({ skipped: false, pending_orders: [] }), 2, 'fatal');
assert.strictEqual(evalBadExit.isMarketDay, false);
assert.strictEqual(evalBadExit.parse_error, true);

// Pass 2: executed order activity
const execActive = runCode(execCode, JSON.stringify({
  skipped: false,
  run_date: '2026-12-29',
  dry_run: false,
  executed_count: 1,
  expired_count: 0,
  trailing_updates: [],
  orders: [{ symbol: 'AAPL', status: 'FILLED' }],
  errors: [],
  summary: 'EXECUTE 2026-12-29: executed 1.',
  telegram_text: 'Filled Buy AAPL x10'
}));
assert.strictEqual(execActive.hasActivity, true);
assert.strictEqual(execActive.executedCount, 1);
assert.strictEqual(execActive.parse_error, false);

// Pass 2: quiet open (no pending orders)
const execQuiet = runCode(execCode, JSON.stringify({
  skipped: false,
  run_date: '2026-12-29',
  dry_run: false,
  executed_count: 0,
  expired_count: 0,
  trailing_updates: [],
  orders: [],
  errors: [],
  summary: 'EXECUTE 2026-12-29: executed 0.',
  telegram_text: 'No pending orders or trailing stop updates.'
}));
assert.strictEqual(execQuiet.hasActivity, false);
assert.strictEqual(execQuiet.skipped, false);
assert.strictEqual(execQuiet.parse_error, false);

// Pass 2: trailing update only triggers activity
const execTrail = runCode(execCode, JSON.stringify({
  skipped: false,
  run_date: '2026-12-29',
  executed_count: 0,
  expired_count: 0,
  trailing_updates: [{ symbol: 'AAPL', old_stop: 170, new_stop: 175 }],
  orders: [],
  errors: [],
  summary: 'Trailing update 1.',
  telegram_text: 'Trail AAPL 170 -> 175'
}));
assert.strictEqual(execTrail.hasActivity, true);

// Pass 2: market closed skip
const execSkip = runCode(execCode, JSON.stringify({
  skipped: true,
  reason: 'market_closed',
  run_date: '2026-12-25',
  executed_count: 0,
  expired_count: 0,
  trailing_updates: [],
  orders: [],
  errors: [],
  summary: 'Skipped market_closed.',
  telegram_text: 'Skipped market closed.'
}));
assert.strictEqual(execSkip.hasActivity, false);
assert.strictEqual(execSkip.skipped, true);

// Pass 2: malformed stdout triggers activity and parse_error
const execBad = runCode(execCode, '{bad', 1, 'traceback');
assert.strictEqual(execBad.hasActivity, true);
assert.strictEqual(execBad.parse_error, true);
"""
        proc = subprocess.run(
            [node_bin, "-e", driver, json.dumps([eval_js, exec_js])],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_docker_compose_has_fbpa_ui_and_env_and_no_emojis_anywhere(self):
        with open(_COMPOSE_PATH, "r", encoding="utf-8") as fh:
            compose_text = fh.read()

        self.assertIn("FBPA_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db", compose_text)
        self.assertIn("fbpa-ui:", compose_text)
        self.assertIn("container_name: fbpa-swing-ui", compose_text)
        self.assertIn('"5682:5682"', compose_text)
        self.assertIn("LOG_DB_PATH=/workspace/logs/fbpa-swing/fbpa_logs.db", compose_text)
        self.assertIn("PORT=5682", compose_text)
        self.assertIn("./fbpa-swing/ui:/app:ro", compose_text)
        self.assertIn("./fbpa-swing/logs:/workspace/logs/fbpa-swing:rw", compose_text)
        self.assertIn("http://127.0.0.1:5682/health", compose_text)

        # Verify README updates mention workflow, UI port, and DB path
        with open(_ROOT_N8N_README_PATH, "r", encoding="utf-8") as fh:
            root_readme = fh.read()
        self.assertIn("FBPA_Swing.json", root_readme)
        self.assertIn("5682", root_readme)
        self.assertIn("fbpa_logs.db", root_readme)

        with open(_FBPA_README_PATH, "r", encoding="utf-8") as fh:
            fbpa_readme = fh.read()
        self.assertIn("FBPA_Swing.json", fbpa_readme)
        self.assertIn("evaluate_daily.py", fbpa_readme)
        self.assertIn("execute_orders.py", fbpa_readme)
        self.assertIn("log_run.py", fbpa_readme)
        self.assertIn("5682", fbpa_readme)
        self.assertIn("fbpa_logs.db", fbpa_readme)

        # Scan all text files in n8n/fbpa-swing/, compose, root README, and this test for emojis
        offenders: list[str] = []
        for root, dirs, files in os.walk(_FBPA_DIR):
            dirs[:] = [d for d in dirs if d != "__pycache__"]
            for fname in files:
                if fname.endswith(_TEXT_EXTS):
                    fpath = os.path.join(root, fname)
                    with open(fpath, "r", encoding="utf-8") as fh:
                        content = fh.read()
                    match = EMOJI_RE.search(content)
                    if match:
                        offenders.append(f"{fpath}: {match.group(0)!r}")

        for extra_path in (_COMPOSE_PATH, _ROOT_N8N_README_PATH, os.path.abspath(__file__)):
            with open(extra_path, "r", encoding="utf-8") as fh:
                content = fh.read()
            match = EMOJI_RE.search(content)
            if match:
                offenders.append(f"{extra_path}: {match.group(0)!r}")

        self.assertEqual(offenders, [], f"Emoji characters found: {offenders}")


if __name__ == "__main__":
    unittest.main()
