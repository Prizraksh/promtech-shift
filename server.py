"""Локальная учебная система учёта. Транспорт MCP stdio."""
import json
import re
from pathlib import Path
from mcp.server.fastmcp import FastMCP

root = Path(__file__).resolve().parent
mcp = FastMCP("ПромТех")


def read(name):
    return json.loads((root / "data" / name).read_text(encoding="utf8"))


def lookup(code):
    return next((r for r in read("equipment_registry.json")["equipment"]
                 if r["id"].casefold() == code.casefold()), None)


@mcp.tool()
def status(code: str) -> str:
    """Проверить код по реестру и получить снимок учёта."""
    item = lookup(code)
    if not item:
        return json.dumps({"error": "Код не найден в data/equipment_registry.json"})
    db = read("equipment_status.json")
    for row in db["equipment"]:
        if row["id"] == item["id"]:
            return json.dumps({**item, **row, "as_of": db["updated_at"]}, ensure_ascii=False)
    return json.dumps({"error": "В учёте нет статуса"})


@mcp.tool()
def register(code: str, number: str, subject: str, confirmed: bool) -> str:
    """Сохранить подтверждённую заявку в локальном журнале."""
    state = json.loads(status(code))
    if (not confirmed or not re.fullmatch("[a-f0-9]{32}", number)
            or state.get("status") != "в работе" or state.get("conflict_with_docs")
            or subject != f"Диагностика {code} по обращению мастера"):
        return json.dumps({"error": "Запись отклонена системой учёта"})
    ticket = dict(number=number, code=code, subject=subject, state="зарегистрирована")
    folder = root / "ledger"
    folder.mkdir(exist_ok=True)
    with (folder / (number + ".json")).open("x", encoding="utf8") as file:
        json.dump(ticket, file, ensure_ascii=False, indent=2)
    return json.dumps(ticket, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")
