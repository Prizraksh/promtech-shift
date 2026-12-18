"""Поисковый индекс фрагментов учебного корпуса."""
import json
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer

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
            if code.casefold() not in {x.casefold() for x in c["codes"]}:
                continue
        elif (c["codes"] or "насос" not in c["title"].lower()
              or "критич" not in c["text"].lower() or "срок устранения" not in c["text"].lower()):
            continue
        if scores[i] > 0:
            hits.append({**c, "score": round(float(scores[i]), 4)})
    return hits if code else hits[:1]
