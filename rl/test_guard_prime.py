import unittest
from unittest.mock import patch, Mock

import guard_prime as g


class GuardTests(unittest.TestCase):
    def test_incident_replay(self):
        errors = "\n".join(f"05:58:55 WARNING Trace failed in group {i} — HarnessError: MCPError: Not Found"
                           for i in range(3))
        self.assertTrue(g.detect(errors.splitlines()[0], "", ""))
        self.assertTrue(g.detect("ToolsetError: tool server 'mc' not serving in runtime", "", ""))
        self.assertIsNone(g.detect("Trace failed in group 1 — HarnessError: transient", "", ""))
        self.assertTrue(g.detect(errors, "", ""))
        self.assertTrue(g.detect("SandboxError: Payment required", "", ""))
        self.assertTrue(g.detect("No admitted train payload after 38243 finalized units", "", ""))
        self.assertTrue(g.detect("evaluation/render", "", ""))
        self.assertIsNone(g.detect("", "memory mapping failed with OOM", ""))
        self.assertTrue(g.detect("", "torch.OutOfMemoryError", ""))

    def test_rollouts(self):
        rows = [f"[{i}] Finished rollout in 15s reward=0.000 spawn_valid=0 " for i in range(40)]
        self.assertIsNone(g.detect("", "", "\n".join(rows[:23])))
        self.assertTrue(g.detect("", "", "\n".join(rows[:24])))
        self.assertTrue(g.detect("", "", "\n".join(rows).replace("0.000", "0.125")))
        self.assertIsNone(g.detect("", "", "\n".join(rows + ["[41] Finished rollout in 3s reward=0.25 spawn_valid=1 "])))

    def test_stop_checks_terminal_and_never_pauses(self):
        with patch.object(g, "state", side_effect=[{"status": x} for x in ("RUNNING", "STOPPING", "STOPPED")]), patch.object(g, "cli") as cmd:
            self.assertEqual(g.stop("abc", Mock(), lambda _: None), "STOPPED")
            cmd.assert_called_once_with("train", "stop", "abc", "--yes")

    def test_stuck_pause_does_not_report_success(self):
        with patch.object(g, "state", return_value={"status":"PAUSING"}), patch.object(g, "cli", side_effect=TimeoutError):
            with self.assertRaises(g.StopUnconfirmed):
                g.stop("abc", Mock(), lambda _: None)

    def test_guardrails(self):
        for status, funds, elapsed in [({"status":"RUNNING"}, 1, 0),
                                       ({"status":"RUNNING","restarts":{"count":1}}, 10, 0),
                                       ({"status":"RUNNING"}, 10, 120)]:
            with patch.object(g, "state", return_value=status), patch.object(g, "balance", return_value=funds), patch.object(g, "stop") as stop, patch.object(g.time, "time", side_effect=[0,elapsed]):
                g.watch("abc", 1000, 2, Mock())
                stop.assert_called_once()

    def test_no_batch_progress(self):
        with patch.object(g, "state", return_value={"status":"RUNNING"}), patch.object(g, "balance", return_value=10), patch.object(g, "stop") as stop, patch.object(g.time, "sleep"), patch.object(g.time, "time", side_effect=[0]+[n for n in range(0, 1000, 60) for _ in range(2)]), patch.object(g, "cli", return_value="Step 7 collecting for 10m | Train batch 0/16 (+8 buffered)"):
            g.watch("abc", 2000, 2, Mock())
            stop.assert_called_once()

    def test_no_launch_when_wallet_cannot_cover_window(self):
        import json
        config = {"components":{"orchestrator":{"train":{"source":[{"env":{"taskset":{"split":"train"},
                                               "agent":{"runtime":{"type":"subprocess"}}}}]},
                                               "max_steps":2,"concurrency":{"max_inflight":8}}}}
        with patch("sys.argv", ["guard", "--launch", "--minutes", "30", "--reserve-usd", "3"]), patch.object(g.signal, "signal"), patch.object(g, "balance", return_value=5), patch.object(g, "cli", return_value=json.dumps(config)) as cmd:
            with self.assertRaises(SystemExit):
                g.main()
            self.assertEqual(cmd.call_count, 1)
            self.assertEqual(cmd.call_args.args[:2], ("train", "validate"))
