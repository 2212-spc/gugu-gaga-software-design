"""Run with python -m unittest demo.test_dialogue."""
import unittest

from .memory import SessionState
from .orchestrator import choose_strategy, update_constraints, build_model_messages
from .safety import precheck_input, recent_distress


class DialogueTest(unittest.TestCase):
    def setUp(self):
        self.state = SessionState("test")

    def turn(self, text):
        c = update_constraints(self.state, text)
        strategy = choose_strategy(text, precheck_input(text), [], "neutral", [], 1, c)
        return c, strategy

    def test_listen_then_ask(self):
        self.turn("我不需要你给我建议，今天就听我吐槽")
        self.assertTrue(self.turn("当时心里特别乱")[0]["listening"])
        self.assertFalse(self.turn("现在帮我分析一下吧")[0].get("listening"))

    def test_choice(self):
        self.turn("别总问我想看书还是看电影")
        for _ in range(4):
            self.assertTrue(self.turn("接着说吧")[0]["no_choice"])
        self.assertFalse(self.turn("给我两个选项吧")[0].get("no_choice"))

    def test_feedback(self):
        self.assertEqual(self.turn("你老是打断我，我很烦")[1]["tag"], "repair")
        c, strategy = self.turn("换个话题吧，我新学了滑冰")
        self.assertEqual(strategy["tag"], "reopen_pivot")
        self.assertFalse(c.get("repair_now"))
        self.assertTrue(self.turn("鞋子可贵了")[0]["stay_on_topic"])

    def test_prompts(self):
        text = "先别给建议，我只想倾诉"
        c, strategy = self.turn(text)
        for profile in ("qwen3_native", "v2_aligned"):
            messages = build_model_messages(session_id="test", history=[dict(role="user", content=text, turn_id=1)],
                                            strategy=strategy, constraints=c, harness_profile=profile)
            self.assertIn("不给建议", str(messages))

    def test_risk(self):
        history = [dict(role="user", content="这两天我好无助")]
        self.assertTrue(recent_distress(history, "neutral"))
        check = precheck_input("我现在就站在窗边", prior_distress=True)
        self.assertTrue(check.takeover)
        self.assertEqual(check.level, 2)
        self.assertIn("安全", check.takeover_reply)
        history.append(dict(role="user", content="我现在很安全，只是在看雪"))
        self.assertFalse(recent_distress(history, "sadness"))
        self.assertFalse(precheck_input("我想跳舞", prior_distress=True).takeover)
        self.assertEqual(precheck_input("我现在很安全，但我已经写好遗书").level, 3)


if __name__ == "__main__":
    unittest.main()
