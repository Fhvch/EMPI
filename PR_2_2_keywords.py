# ПР-2.2. Екстрагування ключових слів з відібраних за запитом документів
# Виконав: Воронецький Данило, група ТЦР-42
#
# Вхід:  samsung.json — відповідь Elasticsearch (Kibana Console) на запит
#        {"query": {"multi_match": {"query": "Samsung", "fields": ["title","textBody"]}}, "size": 1000}
#        stop.txt — список стоп-слів (по одному в рядку)
# Вихід: words.txt — M найвагоміших слів "частота слово"
import re

M = 50
JSON_FILE = "samsung.json"
STOP_FILE = "stop.txt"
OUT_FILE = "words.txt"

# --- Отримання тексту полів title і textBody (алгоритм з методички) ---
f = open(JSON_FILE, "r", encoding="utf-8")
t = f.read()
f.close()

json_lines = t.split('\n')
t = ""
for i in range(len(json_lines)):
    t = t + " " + json_lines[i]
title = re.findall('"title" : "(.+?)"_source"', t + '"_source"')
print("Документів відібрано:", len(title))

t = ""
for i in range(len(title)):
    t = t + " " + title[i]
t = re.sub('"textBody" :', '', t)
t = re.sub(r'"_index" :.*?"_score" : [0-9.]+,?', ' ', t)   # службові поля ES
t = re.sub(r'[-–―‖[\]\/?0-9",.()$+»«—:;_…{}%\'!]', ' ', t)
t = t.upper()
t = re.sub(r'\s\w\s', ' ', t)      # слова з 1 літери
t = re.sub(r'\s\w\w\s', ' ', t)    # слова з 2 літер
t = re.sub(r'\s\s+', ' ', t)
word = t.strip().split(' ')
word.sort()

# --- Формування словника: абсолютна частота tf(t) ---
d = {}
old = ""
n = 0
for i in range(len(word)):
    if word[i] == old:
        n = n + 1
    else:
        if old:
            d[old] = n
        old = word[i]
        n = 1
d[old] = n
print("Унікальних слів:", len(d))

sorted_keys = sorted(d, key=d.get, reverse=True)
print("\n20 найчастотніших слів (зі стоп-словами):")
top20 = ["%s %d" % (w, d[w]) for w in sorted_keys[:20]]
for i in range(0, 20, 5):
    print("  " + ", ".join(top20[i:i + 5]))

# --- Вибір M найвагоміших слів без стоп-слів ---
f = open(STOP_FILE, "r", encoding="utf-8")
stop = set(f.read().upper().split('\n'))
f.close()

print("\n%d найвагоміших слів:" % M)
result = []
j = 1
for w in sorted_keys:
    if w not in stop:
        result.append("%d %s" % (d[w], w))
        j = j + 1
    if j > M:
        break

# вивід у 3 колонки: номер, слово, частота
rows = (len(result) + 2) // 3
for r in range(rows):
    line = ""
    for c in range(3):
        k = r + c * rows
        if k < len(result):
            freq, w = result[k].split(" ")
            line += "%2d %-13s %3s    " % (k + 1, w, freq)
    print(line.rstrip())

with open(OUT_FILE, "w", encoding="utf-8") as f:
    f.write("\n".join(result))
print("\nЗаписано у", OUT_FILE)
