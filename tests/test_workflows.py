import json
import shutil
import subprocess
import unittest


class TestWorkflows(unittest.TestCase):
    WORKFLOW_FILES = [
        ("n8n/aziz/Aziz_Stock_Screener.json", False),
        ("n8n/aziz/aziz-screener-workflow.json", True),
    ]

    def test_workflows_have_logging_all_flag_error_trigger_and_clean_chat_id(self):
        for path, is_template in self.WORKFLOW_FILES:
            with self.subTest(path=path):
                with open(path, "r", encoding="utf-8") as fh:
                    wf = json.load(fh)

                settings = wf.get("settings", {})
                self.assertEqual(settings.get("timezone"), "America/New_York")
                expected_err_wf = "REPLACE_WITH_WORKFLOW_ID" if is_template else wf["id"]
                self.assertEqual(settings.get("errorWorkflow"), expected_err_wf)

                nodes_by_name = {n["name"]: n for n in wf["nodes"]}
                self.assertIn("--all", nodes_by_name["Run Pre-Market Scan"]["parameters"]["command"])
                self.assertIn(
                    "--all",
                    nodes_by_name["Refresh Finalists (5m OR & ATR Check)"]["parameters"]["command"],
                )

                eval_code = nodes_by_name["Evaluate 9:35 Setups"]["parameters"]["jsCode"]
                self.assertIn("FILTERED OUT", eval_code)

                self.assertIn("Error Trigger", nodes_by_name)
                self.assertEqual(
                    nodes_by_name["Error Trigger"]["type"], "n8n-nodes-base.errorTrigger"
                )

                log_nodes = [
                    "Log Pre-Market",
                    "Log AI & Pre-Market Telegram",
                    "Log 9:35 Refresh",
                    "Log 9:35 Order & Telegram",
                    "Log Workflow Error",
                ]
                for name in log_nodes:
                    self.assertIn(name, nodes_by_name)
                    node = nodes_by_name[name]
                    self.assertEqual(node.get("onError"), "continueRegularOutput")
                    cmd = node["parameters"]["command"]
                    self.assertIn("log_run.py", cmd)
                    self.assertIn("--payload-b64", cmd)

                self.assertIn(
                    "--rows-file /tmp/aziz_premarket_rows.json",
                    nodes_by_name["Log Pre-Market"]["parameters"]["command"],
                )
                self.assertIn(
                    "--rows-file /tmp/aziz_open_rows.json",
                    nodes_by_name["Log 9:35 Refresh"]["parameters"]["command"],
                )
                self.assertIn(
                    "isExecuted",
                    nodes_by_name["Log AI & Pre-Market Telegram"]["parameters"]["command"],
                )

                telegram_nodes = [
                    n for n in wf["nodes"] if n["type"] == "n8n-nodes-base.telegram"
                ]
                self.assertEqual(len(telegram_nodes), 4)
                for tn in telegram_nodes:
                    self.assertEqual(
                        tn["parameters"].get("chatId"), "={{ $env.TELEGRAM_CHAT_ID }}"
                    )

                for src, outputs in wf["connections"].items():
                    self.assertIn(src, nodes_by_name)
                    for branch_list in outputs.values():
                        for targets in branch_list:
                            for t in targets:
                                self.assertIn(t["node"], nodes_by_name)

    def test_premarket_ai_filters_saved_watchlist_with_fallback(self):
        loaded = []
        for path, _ in self.WORKFLOW_FILES:
            with self.subTest(path=path):
                with open(path, "r", encoding="utf-8") as fh:
                    wf = json.load(fh)
                loaded.append(wf)

                nodes_by_name = {n["name"]: n for n in wf["nodes"]}
                conns = wf["connections"]

                # 1. Pre-market true branch order: AI -> Parse AI Watchlist -> Save Watchlist -> Telegram -> Log
                true_targets = [t["node"] for t in conns["Has Pre-Market Candidates?"]["main"][0]]
                self.assertEqual(true_targets, ["AI Catalyst Evaluator (Optional)"])
                self.assertEqual(
                    [t["node"] for t in conns["AI Catalyst Evaluator (Optional)"]["main"][0]],
                    ["Parse AI Watchlist"],
                )
                self.assertEqual(
                    [t["node"] for t in conns["Parse AI Watchlist"]["main"][0]],
                    ["Save Watchlist"],
                )
                self.assertEqual(
                    [t["node"] for t in conns["Save Watchlist"]["main"][0]],
                    ["Send Pre-Market Watchlist (Telegram)"],
                )
                self.assertEqual(
                    [t["node"] for t in conns["Send Pre-Market Watchlist (Telegram)"]["main"][0]],
                    ["Log AI & Pre-Market Telegram"],
                )

                # 2. AI node has error fallback and updated prompt rules
                ai_node = nodes_by_name["AI Catalyst Evaluator (Optional)"]
                self.assertEqual(ai_node.get("onError"), "continueRegularOutput")
                sys_msg = ai_node["parameters"]["options"]["systemMessage"]
                self.assertIn("3-4", sys_msg)
                self.assertIn("ETF", sys_msg)
                self.assertIn("sector", sys_msg.lower())
                self.assertIn("Discarded:", sys_msg)

                # 3. Parse Pre-Market Candidates caps deterministic watchlist at 4 and exposes candidateTickers
                pm_code = nodes_by_name["Parse Pre-Market Candidates"]["parameters"]["jsCode"]
                self.assertIn("candidateTickers", pm_code)
                self.assertIn("slice(0, 4)", pm_code)
                self.assertNotIn("slice(0, 5)", pm_code)

                # 4. Parse AI Watchlist code node parses Kept vs Discarded with word boundaries & fallback
                self.assertIn("Parse AI Watchlist", nodes_by_name)
                parse_ai = nodes_by_name["Parse AI Watchlist"]
                self.assertEqual(parse_ai["type"], "n8n-nodes-base.code")
                ai_js = parse_ai["parameters"]["jsCode"]
                self.assertIn("discarded", ai_js.lower())
                self.assertIn("error", ai_js)
                self.assertIn("\\b", ai_js)
                self.assertIn("slice(0, 4)", ai_js)
                for field in ("watchlistTickers", "evaluatedTickers", "aiOutput", "telegramMessage"):
                    self.assertIn(field, ai_js)

                # 5. Downstream nodes consume Parse AI Watchlist
                save_cmd = nodes_by_name["Save Watchlist"]["parameters"]["command"]
                self.assertIn("$('Parse AI Watchlist').item.json.watchlistTickers", save_cmd)
                tg_text = nodes_by_name["Send Pre-Market Watchlist (Telegram)"]["parameters"]["text"]
                self.assertIn("$('Parse AI Watchlist').item.json.telegramMessage", tg_text)
                log_cmd = nodes_by_name["Log AI & Pre-Market Telegram"]["parameters"]["command"]
                self.assertIn("$('Parse AI Watchlist').item.json", log_cmd)
                self.assertIn("evaluated_tickers", log_cmd)

        # 6. Structural parity between live workflow and template
        wf_live, wf_tmpl = loaded
        self.assertEqual(wf_live["connections"], wf_tmpl["connections"])
        live_norm = [
            {
                "name": n["name"],
                "type": n["type"],
                "typeVersion": n.get("typeVersion"),
                "onError": n.get("onError"),
                "parameters": n.get("parameters"),
            }
            for n in wf_live["nodes"]
        ]
        tmpl_norm = [
            {
                "name": n["name"],
                "type": n["type"],
                "typeVersion": n.get("typeVersion"),
                "onError": n.get("onError"),
                "parameters": n.get("parameters"),
            }
            for n in wf_tmpl["nodes"]
        ]
        self.assertEqual(live_norm, tmpl_norm)

    def test_parse_ai_watchlist_runtime_edge_cases(self):
        node_bin = shutil.which("node")
        if not node_bin:
            self.skipTest("node binary not available")

        with open("n8n/aziz/Aziz_Stock_Screener.json", "r", encoding="utf-8") as fh:
            wf = json.load(fh)
        nodes_by_name = {n["name"]: n for n in wf["nodes"]}
        pm_js = nodes_by_name["Parse Pre-Market Candidates"]["parameters"]["jsCode"]
        ai_js = nodes_by_name["Parse AI Watchlist"]["parameters"]["jsCode"]

        driver = """
const assert = require('assert');
const [pmCode, aiCode] = JSON.parse(process.argv[1]);
const runPm = (stdout, exitCode = 0) => {
  const fn = new Function('$input', pmCode);
  return fn({ first: () => ({ json: { stdout, stderr: '', exitCode } }) })[0].json;
};
const runAi = (inputJson, pmJson) => {
  const fn = new Function('$input', '$', aiCode);
  return fn(
    { first: () => ({ json: inputJson }) },
    (name) => {
      assert.strictEqual(name, 'Parse Pre-Market Candidates');
      return { item: { json: pmJson } };
    }
  )[0].json;
};

const sampleRows = [
  { Ticker: 'NVDA', Track: 'Day 1 Gapper', Price: 90, 'Gap %': 5, '3D Move %': 5, Bias: 'LONG (Buy)', 'VWAP Stop (Risk/sh)': '$89.00 ($1.00)', Size: '200 sh', '2:1 / 3:1 Targets': '$92 / $93', '72h Catalyst Headlines': 'Earnings beat' },
  { Ticker: 'ON', Track: 'Day 1 Gapper', Price: 50, 'Gap %': 4, '3D Move %': 4, Bias: 'LONG (Buy)', 'VWAP Stop (Risk/sh)': '$49.00 ($1.00)', Size: '200 sh', '2:1 / 3:1 Targets': '$52 / $53', '72h Catalyst Headlines': 'Contract' },
  { Ticker: 'AI', Track: 'Day 1 Gapper', Price: 30, 'Gap %': 3, '3D Move %': 3, Bias: 'LONG (Buy)', 'VWAP Stop (Risk/sh)': '$29.00 ($1.00)', Size: '200 sh', '2:1 / 3:1 Targets': '$32 / $33', '72h Catalyst Headlines': 'No 72h Alpaca headline' },
  { Ticker: 'BRK.B', Track: 'Day 1 Gapper', Price: 80, 'Gap %': 2.5, '3D Move %': 2, Bias: 'LONG (Buy)', 'VWAP Stop (Risk/sh)': '$79.00 ($1.00)', Size: '200 sh', '2:1 / 3:1 Targets': '$82 / $83', '72h Catalyst Headlines': 'Guidance' },
  { Ticker: 'SO', Track: 'Day 1 Gapper', Price: 70, 'Gap %': 2.1, '3D Move %': 1, Bias: 'LONG (Buy)', 'VWAP Stop (Risk/sh)': '$69.00 ($1.00)', Size: '200 sh', '2:1 / 3:1 Targets': '$72 / $73', '72h Catalyst Headlines': 'Sector' },
];
const pm = runPm(JSON.stringify(sampleRows));
assert.strictEqual(pm.watchlistTickers, 'NVDA ON AI BRK.B');
assert.deepStrictEqual(pm.candidateTickers, ['NVDA', 'ON', 'AI', 'BRK.B', 'SO']);

// 1. Error / empty / whitespace / non-string / disconnect bypass fallback
for (const bad of [{ error: { message: 'timeout' } }, { output: '' }, { output: '   ' }, { output: null }, pm]) {
  const res = runAi(bad, pm);
  assert.strictEqual(res.watchlistTickers, 'NVDA ON AI BRK.B');
  assert.strictEqual(res.aiOutput, '');
  assert.strictEqual(res.telegramMessage, pm.deterministicSummary);
  assert.strictEqual(res.usedFallback, true);
}

// 2. Zero-match prose fallback
const zeroMatch = runAi({ output: 'Cannot inspect tickers right now.' }, pm);
assert.strictEqual(zeroMatch.watchlistTickers, 'NVDA ON AI BRK.B');
assert.strictEqual(zeroMatch.usedFallback, true);

// 3. Single-line and multiline all-discarded clear watchlist
for (const discOut of [
  'No clean setups.\\n**Discarded:** NVDA, ON, AI, BRK.B, SO',
  'No clean setups.\\nDiscarded:\\n- NVDA\\n- ON\\n- AI\\n- BRK.B\\n- SO',
]) {
  const res = runAi({ output: discOut }, pm);
  assert.strictEqual(res.watchlistTickers, '');
  assert.strictEqual(res.usedFallback, false);
  assert.strictEqual(res.telegramMessage, discOut);
}

// 4. Short-word boundaries and dotted ticker (BRK.B)
const shortRes = runAi({ output: 'NVDA - earnings on guidance\\nBRK.B - strong quarter\\nDiscarded:\\n- ON, AI, SO' }, pm);
assert.strictEqual(shortRes.watchlistTickers, 'NVDA BRK.B');
assert.strictEqual(shortRes.usedFallback, false);

// 5. >4 kept tickers capped at 4
const capRes = runAi({ output: 'NVDA ON AI BRK.B SO\\nDiscarded: none' }, pm);
assert.strictEqual(capRes.watchlistTickers, 'NVDA ON AI BRK.B');
"""
        proc = subprocess.run(
            [node_bin, "-e", driver, json.dumps([pm_js, ai_js])],
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_n8n_readme_bypass_does_not_instruct_deleting_ai_node(self):
        with open("n8n/aziz/README.md", "r", encoding="utf-8") as fh:
            readme = fh.read()
        self.assertNotIn("Delete (or disconnect) `AI Catalyst Evaluator (Optional)`", readme)
        self.assertIn("`Parse AI Watchlist`", readme)
