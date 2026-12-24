"""Offline regression tests for the query evaluation loop."""

import unittest
from unittest.mock import Mock, call, patch

from llama_index.core.llms import MockLLM

from main import CityQuerySystem, FunctionCallingProgram, ResponseEval


def reject(question):
    return ResponseEval(has_error=True, new_question=question, explanation="Irrelevant")


ACCEPT = ResponseEval(has_error=False, new_question="", explanation="Verified")


class QueryRetryTests(unittest.TestCase):
    def setUp(self):
        with patch.object(CityQuerySystem, "_create_sql_tool"), \
                patch.object(CityQuerySystem, "_create_vector_tools"), \
                patch.object(CityQuerySystem, "_create_router_query_engine") as router:
            system = CityQuerySystem(MockLLM())
        self.query = router.return_value.query
        self.query.return_value = "Unverified response"
        self.agent = system.create_agent()
        self.evaluate = Mock()
        factory = patch.object(FunctionCallingProgram, "from_defaults", return_value=self.evaluate)
        factory.start()
        self.addCleanup(factory.stop)

    def test_limit_is_per_question(self):
        self.evaluate.side_effect = [reject("B"), reject("C"), reject("D"), ACCEPT]
        result = self.agent.chat("A")
        self.assertIn("Unable to verify", str(result))
        self.assertNotIn("Unverified response", str(result))
        self.assertEqual(self.query.call_args_list, [call("A"), call("B"), call("C")])
        self.query.return_value = "Verified response"
        result = self.agent.chat("D")
        self.assertEqual(str(result), "Verified response")
        self.assertEqual(len(result.metadata["current_reasoning"]), 2)

    def test_last_attempt_can_succeed(self):
        self.evaluate.side_effect = [reject("B"), reject("C"), ACCEPT]
        self.query.side_effect = ["first", "second", "third"]
        self.assertEqual(str(self.agent.chat("A")), "third")

    def test_stop_on_empty_rewrite(self):
        self.evaluate.side_effect = [reject("  ")]
        self.assertIn("Unable to verify", str(self.agent.chat("A")))
        self.query.assert_called_once_with("A")

    def test_stop_on_cycle(self):
        self.evaluate.side_effect = [reject("B"), reject(" A ")]
        self.assertIn("Unable to verify", str(self.agent.chat("A")))
        self.assertEqual(self.query.call_args_list, [call("A"), call("B")])
