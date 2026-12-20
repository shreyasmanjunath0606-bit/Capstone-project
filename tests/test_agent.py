import json
import unittest
from unittest.mock import patch

from src import agent
from src.memory import Memory


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.session = {}
        encoder = self.enterContext(patch("src.memory._encoder")).return_value
        encoder.encode.side_effect = lambda text: [1, 0] if "pizza" in text else [0, 1]
        fixtures = {
            "classify_ticket": ("food_quality", 0.99),
            "get_order_details": {"order id": "ORD001627", "city": "Mumbai",
                                  "membership level": "Silver"},
            "check_delay_compensation": {"delay min": 30, "compensation inr": 50,
                                         "policy id": "P01"},
            "predict_refund_risk": {"risk_probability": 0.8, "predicted_risky": True},
            "search_policy": [{"chunk_id": "P02", "text": "Refund timelines.", "score": 0.8}],
        }
        for name, value in fixtures.items():
            self.enterContext(patch.object(agent, name, return_value=value))

    def test_order_and_followup_ignore_category(self):
        for message in ("Check ORD001627", "How late was it?"):
            response = agent.run_agent(message, self.session)
            json.dumps(response)
            self.assertIn("INR 50. [P01]", response["answer"])
            self.assertNotIn("risk_probability", response["answer"])
            for step in response["trace"]:
                self.assertEqual(set(step), {"thought", "action", "action_input", "observation"})
        self.assertEqual(agent.get_order_details.call_count, 2)
        self.assertEqual(agent.check_delay_compensation.call_count, 2)
        agent.check_delay_compensation.assert_called_with(order_id="ORD001627")

    def test_policy_and_order(self):
        result = agent.run_agent("When will ORD001627 be refunded?", self.session)
        self.assertEqual(result["answer"], "Refund timelines. [P02]")
        agent.search_policy.assert_called_once()
        agent.check_delay_compensation.assert_called_once()

    def test_recall(self):
        agent.run_agent("Check ORD001627", self.session)
        result = agent.run_agent("What is my order ID?", self.session)
        self.assertIn("ORD001627", result["answer"])
        self.assertTrue(result["answer"].endswith("[MEMORY]"))
        result = agent.run_agent("What did I ask earlier?", self.session)
        self.assertEqual(result["answer"], "What is my order ID? [MEMORY]")

    def test_prompt_contains_all_memory_sources(self):
        memory = Memory()
        memory.add_turn("user", "My name is Meera from Pune. My pizza was cold.")
        memory.add_turn("AI", "reply " * 150)
        memory.add_turn("user", "Check my payment")
        memory.add_turn("AI", "Payment received")
        with patch.object(agent, "mock_llm", wraps=agent.mock_llm) as llm:
            result = agent.run_agent("What did I say about pizza?", memory)
        prompt = llm.call_args.args[0]
        self.assertIn("pizza was cold", result["answer"])
        self.assertIn("turn 1", result["answer"])
        self.assertIn('[MEMORY] Key facts: {"name": "Meera", "city": "Pune"}', prompt)
        self.assertIn("[MEMORY] Recalled turn 1: My name is Meera", prompt)
        self.assertIn("[MEMORY] user: Check my payment", prompt)
        self.assertIn("[MEMORY] AI: Payment received", prompt)
        self.assertNotIn("reply reply", prompt)
        self.assertEqual(memory.buffer[-1], {"role": "AI", "text": result["answer"]})
        self.assertEqual(len(memory.vector_memory), 3)

    def test_missing_and_stated_facts(self):
        memory = Memory()
        self.assertIn("don't have", agent.run_agent("What is my name?", memory)["answer"])
        agent.run_agent("I am Riya from Jaipur. Check ORD001627", memory)
        self.assertEqual(agent.run_agent("Where am I from?", memory)["answer"], "Jaipur [MEMORY]")
        self.assertEqual(agent.run_agent("What is my name?", memory)["answer"], "Riya [MEMORY]")

    def test_combined_facts_after_history_window_expires(self):
        memory = Memory()
        memory.add_turn("user", "I am Aarav from Pune.")
        memory.add_turn("user", "My order ORD000266 was very late.")
        memory.add_turn("AI", "reply " * 150)
        self.assertEqual(len(memory.history_for_prompt()), 1)
        with patch.object(memory, "recall", return_value=[]):
            result = agent.run_agent(
                "Remind me which order I complained about and what is my name?", memory
            )
        self.assertIn("Aarav", result["answer"])
        self.assertIn("ORD000266", result["answer"])
        self.assertTrue(result["answer"].endswith("[MEMORY]"))

    def test_invalid_input_does_not_use_remembered_order(self):
        session = {"key_facts": {"order_id": "ORD001627"}}
        for message in ("", "   ", "ORD00026", "Late ORD123", "Refund ORD1234567", "ORD12ABC3"):
            result = agent.run_agent(message, session)
            self.assertEqual(result["trace"][0]["action"], "validate")
            self.assertIn("Please", result["answer"])
        agent.get_order_details.assert_not_called()
        agent.classify_ticket.assert_not_called()
        agent.check_delay_compensation.assert_not_called()
        agent.predict_refund_risk.assert_not_called()
        agent.search_policy.assert_not_called()
        self.assertEqual(session, {"key_facts": {"order_id": "ORD001627"}})

    def test_unknown_order_stops_after_one_lookup(self):
        agent.get_order_details.return_value = {"error": "Order not found"}
        session = {"key_facts": {"order_id": "ORD001627"}}
        with patch.object(agent, "_recall") as recall, patch.object(agent, "mock_llm") as llm:
            result = agent.run_agent("Remember the refund policy for ORD999999?", session)
            recall.assert_not_called()
            llm.assert_not_called()
        agent.get_order_details.assert_called_once_with(order_id="ORD999999")
        agent.classify_ticket.assert_not_called()
        agent.check_delay_compensation.assert_not_called()
        agent.predict_refund_risk.assert_not_called()
        agent.search_policy.assert_not_called()
        self.assertEqual(len(result["trace"]), 1)
        self.assertEqual(result["trace"][0]["action"], "get_order_details")
        self.assertEqual(result["trace"][0]["observation"], {"error": "Order not found"})
        self.assertIn("Sorry", result["answer"])
        self.assertEqual(session, {"key_facts": {"order_id": "ORD001627"}})
