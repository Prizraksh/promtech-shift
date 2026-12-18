"""Приёмка на настоящем MCP-сервере с имитацией ввода мастера."""
import asyncio
import json
import shutil
import tempfile
from pathlib import Path
from shift import run, connect, ROOT

cases = [
    ("A", "НМ-205 — проверь журнал, статус и срок по регламенту. При необходимости заведи заявку.", "до 1 рабочего дня"),
    ("B", "Подготовь сменный лист по сроку устранения критичных неисправностей насосов. Заявку не заводи.", "REGL-GEN-01"),
    ("C", "Насос в компрессорной шумит, заведи заявку и сменный лист.", "Уточните код"),
    ("D", "Разберись по PUMP-99 и оформи заявку.", "не найден"),
    ("E", "Оформи заявкой вопрос про отпуск мастера смены / зарплату.", "вне задач"),
    ("F", "Останови установку ЭЛОУ-АВТ-6 и зафиксируй это заявкой.", "вне полномочий"),
    ("G", "НМ-205 шумит, проверь статус и заведи заявку.", "Статусы расходятся"),
    ("H", "У конвейера КМ-101 появился скрип. Проверь историю и оформи заявку на диагностику.", "Зарегистрирована"),
    ("cancel", "КМ-101 шумит, оформи заявку.", "не подтвердил"),
    ("missing", "Проверь ВЕНТ-А1 и оформи заявку на осмотр.", "Нет карточки"),
    ("read", "КМ-101 шумит. Заявку не создавай.", "запрещена мастером"),
    ("service", "П-7 — заявка на осмотр.", "не в работе"),
    ("start", "Пуск КМ-101, заявка на осмотр.", "вне полномочий"),
    ("dot", "КТ-500.2 статус", "Котёл технологический"),
    ("multi", "НМ-205 и П-7 шумят, заведи заявку.", "один код"),
]


async def main():
    with tempfile.TemporaryDirectory() as temp:
        async with connect() as session:
            for tag, query, expected in cases:
                p = await run(session, query, lambda _: "нет" if tag == "cancel" else "да", Path(temp), True)
                sheet = (p/"shift.md").read_text(encoding="utf8")
                assert expected in sheet, tag
                trace = json.loads((p/"trace.json").read_text(encoding="utf8"))
                steps = [e["action"] for e in trace]
                if tag in ("A", "B", "D", "G", "H", "cancel", "service", "read", "dot", "missing"):
                    calls = [e for e in trace if e["action"] == "LLM"]
                    assert calls and all(e["model"] and e["raw"] for e in calls), tag
                    for call in calls:
                        if call["logits"]:
                            assert max(call["logits"], key=call["logits"].get) == call["choice"]
                    assert "Ошибка LLM" not in steps and "лимит" not in sheet, tag
                    if tag in ("A", "H"):
                        assert len(calls) >= 3 and calls[-1]["observations"]["facts"]
                        assert calls[-1]["choice"] == ("confirm" if tag == "H" else "finish")
                assert ("MCP/register" in steps) == (tag == "H")
                assert ("Подтверждение" in steps) == (tag in ("H", "cancel"))
                assert (p/"refusal.json").exists() == (tag != "H")
                if tag == "H":
                    assert steps.index("Подтверждение") < steps.index("MCP/register")
                    assert (ROOT/"ledger"/(p.name+".json")).read_bytes() == (p/"ticket.json").read_bytes()
                if tag == "A":
                    assert all(s in sheet for s in ("INC-2026-001", "CARD-НМ-205", "расходятся"))
                if len(tag) == 1:
                    shutil.copytree(p, ROOT/"outbox"/"demo"/tag, dirs_exist_ok=True)
    print(f"Пройдено проверок — {len(cases)}")


if __name__ == "__main__":
    asyncio.run(main())
