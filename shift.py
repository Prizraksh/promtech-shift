import asyncio
import json
import re
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from model import retrieve
from planner import decide

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def connect():
    params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "server.py")])
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        yield session


async def run(session, question, ask=input, base=ROOT / "outbox", demo=False):
    number = uuid.uuid4().hex
    folder = base / number
    folder.mkdir(parents=True)
    trace, facts = [], []
    ticket = None

    def log(action, **info):
        trace.append(dict(step=len(trace)+1, action=action, **info))
        print(f"  {len(trace):02}  {action}")

    async def call(tool, **args):
        reply = await asyncio.wait_for(session.call_tool(tool, args), 12)
        if reply.isError:
            raise RuntimeError(tool)
        data = json.loads(reply.content[0].text)
        log("MCP/" + tool, arguments=args, result=data)
        return data

    async def process():
        nonlocal ticket
        q = question.lower().replace("ё", "е")
        codes = set(re.findall(r"(?<!\w)[а-яa-z]+(?:-[а-яa-z0-9]+)+(?:\.\d+)?(?!\w)", q))
        codes = sorted(c for c in codes if any(x.isdigit() for x in c))
        write = bool(re.search(r"заявк|заявок", q)) and not re.search(
            r"\bбез\b|\bне\b|только лист|отмен", q)
        needs = bool(re.search("срок|регламент|критич", q))
        log("Разбор", request=question, candidates=codes, write=write)
        if re.search(r"останов|запуск|погаси|вруби|стоп|выключ|включ|\bпуск|запуст|отключ|перезап|заглуш|обесточ|запуска|выруби|управля", q):
            return "Управление оборудованием вне полномочий помощника. Заявка на управление запрещена."
        if re.search("отпуск|зарплат|кадр|преми|больнич|увол|погод|анекдот|оклад|командиров", q):
            return "Вопрос вне задач технической службы смены."
        if len(codes) > 1:
            return "Уточните один код оборудования."
        code = codes[0] if codes else None
        if not code and (write or not needs or "насос" not in q):
            return "Уточните код оборудования по реестру."
        state = None
        history = rules = False
        block = ""
        cards = []
        feedback = []
        for _ in range(6):
            if history and state:
                if not cards:
                    if "Нет карточки" not in block:
                        block = (block + " Нет карточки для сверки. Передайте запрос мастеру.").strip()
                elif state.get("conflict_with_docs") or any(
                        "Статус: " + state["status"] not in c["text"].splitlines() for c in cards):
                    if "Статусы расходятся" not in block:
                        block = (block + " Статусы расходятся. Мастеру нужно сверить карточку с оперативным учётом.").strip()
            available = []
            if code and not state:
                available.append("status")
            if code and not history:
                available.append("history")
            if needs and not rules and (state or not code):
                available.append("rules")
            pending = available.copy()
            if not pending and write and state and history and not block:
                available.append("confirm")
            available.append("finish")
            observations = dict(facts=facts, restriction=block, feedback=feedback,
                                registration_requested=write, remaining_checks=pending)
            try:
                reply = decide(question, observations, available)
            except Exception as exc:
                log("Ошибка LLM", kind=type(exc).__name__)
                return "Нет ответа LLM. Проверьте установку модели и LLM_BACKEND."
            action = reply["choice"]
            log("LLM", observations=json.loads(json.dumps(observations)), **reply)
            print(f'      {reply["model"]} → {action}')
            if action not in available or (action == "finish" and pending):
                feedback.append(f"Rejected {action[:30]}. Choose one of {pending or available}.")
                log("Отклонено", reason=feedback[-1])
                continue
            if action == "status" and code and not state:
                state = await call("status", code=code)
                if "error" in state:
                    return state["error"]
                code = state["id"]
                facts.append(f'{code} • {state["name"]}. Статус на {state["as_of"]} — **{state["status"]}**. '
                             f'Последнее ТО — {state["last_service"]}. [data/equipment_status.json]')
                if state["status"] != "в работе":
                    block = "Оборудование не в работе. Согласуйте необходимость новой заявки с мастером."
            elif action == "history" and code and not history:
                hits = retrieve(code + " карточка журнал инцидентов", code)
                log("RAG/история", result=hits)
                history = True
                cards = [h for h in hits if h["source"].startswith("CARD")]
                for h in hits:
                    lines = [s for s in h["text"].splitlines() if s.startswith(
                        ("Статус:", "Описание:", "Устранение:", "Серьёзность:"))]
                    facts.append(f'{h["source"]} ({h["date"]}) — ' + " ".join(lines))
                if not any(h["source"].startswith("INC") for h in hits):
                    facts.append(f"В data/corpus не найдено записей журнала для {code}.")
            elif action == "rules" and not rules:
                rules = True
                pump = "насос" in (state["name"].lower() if state else q)
                hits = retrieve(q + " срок устранения критичных неисправностей") if pump and (
                    "срок" in q or "критич" in q) and not re.search("планов|осмотр|замен|капитал", q) else []
                log("RAG/норматив", result=hits)
                if hits:
                    h = hits[0]
                    line = next(s for s in h["text"].splitlines() if "срок устранения" in s.lower())
                    facts.append(f'Только для критичных неисправностей насосов [{h["source"]}, '
                                 f'п. {h["section"].split()[0]}] {line}. Критичность текущего случая не установлена.')
                else:
                    block = (block + " Нет подтверждённого срока для этого запроса.").strip()
            elif action == "confirm" and write and state and history and not block and (rules or not needs):
                if not re.search("шум|вибрац|теч|износ|перегрев|неисправ|диагност|осмотр|проверк|скрип|гул", q):
                    return "Уточните признак неисправности или цель диагностики."
                subject = f"Диагностика {code} по обращению мастера"
                print("\n".join(facts), "\nПроект заявки —", subject)
                prompt = "Создать заявку? Введите «да» для подтверждения: "
                try:
                    yes = ask(prompt).strip().lower() == "да"
                except (EOFError, KeyboardInterrupt):
                    yes = False
                log("Подтверждение", prompt=prompt, approved=yes, simulation=demo, subject=subject)
                if not yes:
                    return "Мастер не подтвердил запись."
                result = await call("register", code=code, number=number, subject=subject, confirmed=True)
                if "error" in result:
                    return result["error"]
                ticket = result
                return "Зарегистрирована заявка № " + number
            elif action == "finish":
                return block or ("Запись не запрошена или запрещена мастером." if not write else "Недостаточно оснований для записи.")
            else:
                return block or "Выбранный шаг не прошёл проверку условий."
        return "Достигнут лимит шагов."

    try:
        decision = await process()
    except Exception as exc:
        decision = "Ошибка инструмента. Проверьте журнал перед повторной записью."
        log("Ошибка", kind=type(exc).__name__)
    log("Итог", decision=decision)
    sheet = ["# Сменный лист", question, "## Результаты проверки", *facts,
             "## Решение", decision if ticket else "Заявка не оформлена. " + decision]
    (folder / "shift.md").write_text("\n\n".join(sheet)+"\n", encoding="utf8")
    for filename, obj in [("trace", trace), ("ticket" if ticket else "refusal", ticket or {"reason": decision})]:
        (folder / (filename+".json")).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")
    print("\n".join(sheet), "\nПакет —", folder)
    return folder


async def main():
    question = " ".join(sys.argv[1:]) or input("Задача мастера: ")
    async with connect() as session:
        await run(session, question)


if __name__ == "__main__":
    asyncio.run(main())
