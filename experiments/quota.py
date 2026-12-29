"""Count real model requests today by model, across every run folder."""
import sqlite3, glob, json, time
from collections import Counter
from vaidh.llm import ROOT
c, cut = Counter(), time.time() - 24 * 3600
for f in glob.glob(str(ROOT / "runs/**/runtime.db"), recursive=True):
    try:
        for (b,) in sqlite3.connect(f).execute("SELECT body FROM trace WHERE kind='model' AND ts>?", (cut,)):
            d = json.loads(b); c[d["model"], "cache" if d["status"] == "cache_hit" else "error" if d["status"].startswith("error") else "call"] += 1
    except sqlite3.Error:
        pass
print(dict(c))
