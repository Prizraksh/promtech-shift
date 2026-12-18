"""Изолированные тесты границ агента. Реальные прогоны — в check.py."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from shift import run, connect


class Guardrails(unittest.IsolatedAsyncioTestCase):
    async def simulate(self, answers):
        seen = []

        def model(request, observations, available):
            seen.append(json.loads(json.dumps(observations)))
            choice = next(answers)
            return dict(model="test-double", choice=choice, available=available)

        with tempfile.TemporaryDirectory() as folder, patch("shift.decide", model):
            async with connect() as session:
                path = await run(session, "КМ-101 шумит, оформи заявку на диагностику.",
                                 lambda _: self.fail("Неожиданный запрос согласия"), Path(folder))
            self.assertFalse((path / "ticket.json").exists())
            trace = json.loads((path / "trace.json").read_text(encoding="utf8"))
            self.assertNotIn("MCP/register", [s["action"] for s in trace])
            return trace, seen

    async def test_unavailable_model(self):
        trace, _ = await self.simulate(iter([]))
        self.assertIn("Нет ответа LLM", trace[-1]["decision"])

    async def test_no_direct_write(self):
        trace, _ = await self.simulate(iter(["register", "confirm"] * 3))
        self.assertIn("лимит", trace[-1]["decision"])

    async def test_model_controls_order_and_can_decline(self):
        for first, second in [("status", "history"), ("history", "status")]:
            trace, seen = await self.simulate(iter([first, second, "finish"]))
            self.assertEqual(len(seen), 3)
            self.assertFalse(seen[0]["facts"])
            self.assertIn("CARD" if first == "history" else "equipment_status", seen[1]["facts"][0])
            self.assertGreater(len(seen[2]["facts"]), len(seen[1]["facts"]))
            self.assertIn("confirm", trace[-2]["available"])
