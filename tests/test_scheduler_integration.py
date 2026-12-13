"""End-to-end offline tests against the real A/B/C scheduler stack."""

import json
from pathlib import Path
import unittest

from scheduler_integration import PhotographyScheduler

ROOT = Path(__file__).resolve().parents[1]


class PhotographySchedulerIntegrationTests(unittest.TestCase):
    def test_three_agents_and_direct_references(self):
        plan = json.loads((ROOT / "plan_dorm_photo.json").read_text(encoding="utf-8"))
        with PhotographyScheduler(offline=True) as host:
            submitted = host.submit(plan, request_id="three-agents")
            self.assertTrue(submitted["accepted"], submitted)
            report = host.wait(submitted["plan_id"], timeout=30)
            self.assertEqual(report["status"], "success", report)
            steps = {item["step_id"]: item for item in report["steps"]}
            self.assertEqual({step["status"] for step in steps.values()}, {"success"})
            self.assertIn("shooting_plan", steps["s1"]["result"]["output"]["data"])
            self.assertIn("exposure_assessment", steps["s2"]["result"]["output"]["data"])
            self.assertIn("s1", steps["s3"]["parameters"]["context"]["upstream"])
            self.assertIn("s2", steps["s3"]["parameters"]["context"]["upstream"])
            saved = {item["step_id"]: item for item in host.store.load_plan(submitted["plan_id"])["steps"]}
            self.assertIn("data.shooting_plan", saved["s1"]["requested_outputs"])
            self.assertIn("data.exposure_assessment", saved["s2"]["requested_outputs"])

    def test_needs_input_then_resume_same_step(self):
        plan = {"steps": [{"step_id": "s1", "agent_id": "exposure_control",
                           "parameters": {"task": "分析现场 Z30 照片的曝光"}, "depends_on": []}]}
        with PhotographyScheduler(offline=True) as host:
            submitted = host.submit(plan, request_id="followup")
            self.assertTrue(submitted["accepted"], submitted)
            waiting = host.wait(submitted["plan_id"], timeout=30)
            self.assertEqual(waiting["status"], "waiting", waiting)
            question = waiting["steps"][0]["result"]["wait"]["question_id"]
            supplied = host.answer(submitted["plan_id"], "s1", question,
                                   str(ROOT / "test2" / "DSC_9249.JPG"), request_id="answer-one")
            self.assertTrue(supplied["applied"], supplied)
            finished = host.wait(submitted["plan_id"], timeout=30)
            self.assertEqual(finished["status"], "success", finished)
            self.assertIn("exposure_assessment", finished["steps"][0]["result"]["output"]["data"])
            history = host.store.load_step_history(submitted["plan_id"], "s1")
            self.assertEqual([item["role"] for item in history], ["assistant", "user"])


if __name__ == "__main__":
    unittest.main()
