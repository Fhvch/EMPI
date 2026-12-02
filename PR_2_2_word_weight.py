# ПР-2.2, самостійна робота: програмний модуль підрахунку ваги слів
# (частотний метод та TF-IDF) для документів із samsung.json
# Виконав: Воронецький Данило, група ТЦР-42
import json
import math
import re
from collections import Counter


def load_documents(path):
    """Повертає список текстів (title + textBody) з відповіді Elasticsearch."""
    with open(path, encoding="utf-8") as f:
        raw = f.read()
    data = json.loads(raw)
    return [h["_source"].get("title", "") + ". " + h["_source"].get("textBody", "")
            for h in data["hits"]["hits"]]


def tokenize(text, stop):
    words = re.findall(r"[A-Za-zА-Яа-яІіЇїЄєҐґ']+", text.upper())
    return [w for w in words if len(w) > 2 and w not in stop]


def frequency_weights(docs_tokens):
    """w(t) = sum_d tf(t, d) — частотний метод з методички."""
    total = Counter()
    for tokens in docs_tokens:
        total.update(tokens)
    return dict(total)


def tfidf_weights(docs_tokens):
    """w(t) = sum_d tf(t,d) * idf(t), idf(t) = log(N / df(t))."""
    N = len(docs_tokens)
    df = Counter()
    for tokens in docs_tokens:
        df.update(set(tokens))
    w = Counter()
    for tokens in docs_tokens:
        tf = Counter(tokens)
        for term, cnt in tf.items():
            w[term] += cnt * math.log(N / df[term])
    return dict(w), df


if __name__ == "__main__":
    with open("stop.txt", encoding="utf-8") as f:
        stop = set(f.read().upper().split())
    docs = load_documents("samsung.json")
    tokens = [tokenize(d, stop) for d in docs]

    freq = frequency_weights(tokens)
    tfidf, df = tfidf_weights(tokens)

    top = 15
    fr = sorted(freq.items(), key=lambda x: -x[1])[:top]
    ti = sorted(tfidf.items(), key=lambda x: -x[1])[:top]
    print("Документів: %d\n" % len(docs))
    print("%-3s %-14s %5s %4s   %-14s %7s" % ("#", "Частотний", "tf", "df", "TF-IDF", "вага"))
    for i in range(top):
        print("%-3d %-14s %5d %4d   %-14s %7.2f" % (
            i + 1, fr[i][0], fr[i][1], df[fr[i][0]], ti[i][0], ti[i][1]))
