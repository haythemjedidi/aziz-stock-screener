import json
import unittest


class TestWorkflows(unittest.TestCase):
    WORKFLOW_FILES = [
        ("n8n/Aziz_Stock_Screener.json", False),
        ("n8n/aziz-screener-workflow.json", True),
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
