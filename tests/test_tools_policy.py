"""Tool-use policy regression coverage."""

from __future__ import annotations

import unittest

from airllm_studio.core.tools_policy import should_offer_tools


class TestToolUsePolicy(unittest.TestCase):
    def test_computer_tool_requires_explicit_per_message_opt_in(self):
        self.assertFalse(should_offer_tools(
            "Read my project folder", tools_enabled=True, use_search=False
        ))
        self.assertTrue(should_offer_tools(
            "Read my project folder", tools_enabled=True, use_search=False,
            use_computer=True,
        ))

    def test_search_requires_explicit_per_message_opt_in(self):
        self.assertFalse(should_offer_tools(
            "Find the latest research", tools_enabled=True, use_search=False
        ))
        self.assertTrue(should_offer_tools(
            "Find the latest research", tools_enabled=True, use_search=True
        ))

    def test_smalltalk_does_not_offer_tools(self):
        self.assertFalse(should_offer_tools(
            "hello", tools_enabled=True, use_search=True, use_computer=True
        ))


if __name__ == "__main__":
    unittest.main()
