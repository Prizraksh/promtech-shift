"""Локальная модель выбора действия и индекс фрагментов."""
import json
from pathlib import Path
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_extraction.text import TfidfVectorizer

# Примеры состояний: объект, статус прочитан, карточка/журнал проверены,
# нужен норматив, норматив проверен, нужна запись, есть препятствие.
examples = {
    "status": ["1000000", "1001010", "1001000", "1000010"],
    "history": ["1100000", "1101010", "1101000", "1100010", "1101011"],
    "rules": ["1111010", "1111011", "1111000", "0001000", "1111001"],
    "confirm": ["1110010", "1111110"],
    "finish": ["1110000", "1111100", "1111111", "1110011", "0001100",
               "1111101", "1110001", "0001101", "0000000"]
}
X, y = [], []
for action, rows in examples.items():
    for row in rows:
        X.append(list(map(int, row)))
        y.append(action)
policy = DecisionTreeClassifier(random_state=7).fit(X, y)

chunks = []
for path in sorted(Path(__file__).with_name("data").joinpath("corpus").glob("*.json")):
    doc = json.loads(path.read_text(encoding="utf8"))
    for rec in doc["records"]:
        chunks.append(dict(source=doc["doc_id"], date=doc["date"], codes=doc["equipment"],
                           title=doc["title"], section=rec["section"], text=rec["text"]))
vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
index = vectorizer.fit_transform([c["title"] + " " + c["text"] for c in chunks])


def retrieve(query, code=None):
    scores = (index @ vectorizer.transform([query]).T).toarray().ravel()
    hits = []
    for i in scores.argsort()[::-1]:
        c = chunks[i]
        if code:
            if code not in c["codes"]:
                continue
        elif (c["codes"] or "насос" not in c["title"].lower()
              or "критич" not in c["text"].lower() or "срок устранения" not in c["text"].lower()):
            continue
        if scores[i] > 0:
            hits.append({**c, "score": round(float(scores[i]), 4)})
    return hits if code else hits[:1]
