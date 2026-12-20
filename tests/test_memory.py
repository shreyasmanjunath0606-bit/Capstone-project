import unittest
from unittest.mock import patch

from src.memory import Memory


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory = Memory()
        self.encoder = self.enterContext(patch("src.memory._encoder")).return_value
        self.encoder.encode.return_value = [1, 0]

    def test_facts_and_roles(self):
        m = self.memory
        m.add_turn("user", "I am Ravi Kumar from New Delhi. ORD000001 and ORD000002")
        m.add_turn("AI", "My name is Assistant from Mumbai. ORD000003")
        self.assertEqual(m.key_facts, {"name": "Ravi Kumar", "city": "New Delhi",
                                       "order_id": "ORD000002"})
        m.add_turn("user", "My name is Raj. I am from Pune.")
        self.assertEqual(m.key_facts, {"name": "Raj", "city": "Pune", "order_id": "ORD000002"})
        self.assertEqual(self.encoder.encode.call_count, 2)
        self.assertEqual([t["role"] for t in m.buffer], ["user", "AI", "user"])

    def test_window_preserves_older_vectors_and_facts(self):
        m = self.memory
        self.encoder.encode.side_effect = [[1, 0], [10, 10], [0, 1], [1, 0]]
        m.add_turn("user", "I am Ravi from Pune")
        m.add_turn("AI", "Hello")
        m.add_turn("user", "word " * 149)
        m.add_turn("user", "last")
        self.assertEqual(m.history_for_prompt(), m.buffer[2:])
        self.assertEqual(len(m.buffer), 4)
        self.assertEqual(m.key_facts.get("city", ""), "Pune")
        self.assertEqual([r["turn"] for r in m.recall("city")], [1, 2])
        self.assertEqual(m.recall("city", k=0), [])
        m.add_turn("AI", "long " * 151)
        self.assertEqual(m.history_for_prompt(), [])
        self.assertEqual(len(m.vector_memory), 3)
