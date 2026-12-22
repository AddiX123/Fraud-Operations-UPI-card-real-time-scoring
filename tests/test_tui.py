"""Pure helper tests for the terminal console (no TTY required)."""

import unittest

from fraud_engine.tui import _fmt_ts, _risk_bar, _valid_pin


class TuiHelperTests(unittest.TestCase):
    def test_pin_validation(self):
        self.assertTrue(_valid_pin("2468"))
        self.assertTrue(_valid_pin("quartz-pin"))
        self.assertFalse(_valid_pin("123"))
        self.assertFalse(_valid_pin(""))
        self.assertFalse(_valid_pin("x" * 17))

    def test_risk_bar(self):
        self.assertEqual(_risk_bar(0), "[" + "░" * 20 + "]")
        self.assertEqual(_risk_bar(1), "[" + "█" * 20 + "]")
        self.assertEqual(len(_risk_bar(0.5)), 22)

    def test_timestamp_format(self):
        self.assertIn("1970", _fmt_ts(0))


if __name__ == "__main__":
    unittest.main()
