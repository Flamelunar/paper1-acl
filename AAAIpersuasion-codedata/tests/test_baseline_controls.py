import unittest

from train_standard_grpo import structured_strategy_format_reward


class BaselineRewardTests(unittest.TestCase):
    def test_reward_accepts_structured_strategy_format_only(self):
        valid = ('{"analysis":{"belief":"b","desire":"d","concern":"c"},"stage":1,'
                 '"strategy":{"key direction":"address concern","recommended_action":"offer a trial"}}')
        invalid_analysis = ('{"analysis":{"belief":"b"},"stage":1,'
                            '"strategy":{"key direction":"x","recommended_action":"y"}}')
        invalid_transition = ('{"analysis":{"belief":"b","desire":"d","concern":"c"},'
                              '"predicted_reply":"r"}')
        self.assertEqual(structured_strategy_format_reward(valid), 1.0)
        self.assertEqual(structured_strategy_format_reward(invalid_analysis), 0.0)
        self.assertEqual(structured_strategy_format_reward(invalid_transition), 0.0)


if __name__ == "__main__":
    unittest.main()
