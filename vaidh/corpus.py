"""Public court library: eight independent units, two vector profiles, keyword search and exact source checks."""
from __future__ import annotations
import hashlib, json, math, re, threading
from collections import Counter, defaultdict
from functools import cached_property
from pathlib import Path
from .llm import ROOT

DATA = ROOT / "data" / "VAIDH_Agentic_AI_Data_230"
UNITS = ("metadata", "document_type", "ner", "citations", "rhetorical_roles", "extractive_summaries", "abstractive_summaries", "conclusions")


def jsonl(p: Path) -> list:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def toks(t: str) -> list:
    return re.findall(r"[a-z0-9]{2,}", t.lower())


class Corpus:
    def __init__(self, unavailable=()):
        self.unavailable, self._units, self._lock = set(unavailable), {}, threading.RLock()

    @cached_property
    def judgments(self) -> dict:
        return {d["document_id"]: d for d in jsonl(DATA / "documents/judgments.jsonl")}

    @cached_property
    def sentences(self) -> dict:
        out = defaultdict(list)
        for r in jsonl(DATA / "documents/sentences.jsonl"):
            for s in r.get("sentences", [r]):
                out[r["document_id"]].append(s)
        return out

    def unit(self, unit_id: str, document_id: str) -> dict:
        """Each unit loads only its own file, so one failing unit cannot disable another."""
        if unit_id not in UNITS:
            raise ValueError(f"unknown unit {unit_id}")
        if unit_id in self.unavailable:
            raise ValueError(f"unit {unit_id} is unavailable")
        with self._lock:
            if unit_id not in self._units:
                self._units[unit_id] = {r["document_id"]: r for r in jsonl(DATA / f"annotations/{unit_id}.jsonl")}
        r = self._units[unit_id].get(document_id)
        if not r:
            raise ValueError(f"no {unit_id} record for {document_id}")
        return {"unit_id": unit_id, **r}

    # ---- retrieval
    @cached_property
    def _profiles(self):
        return {}

    def profile(self, name: str):
        import numpy as np
        with self._lock:
            if name not in self._profiles:
                ch = jsonl(DATA / f"rag/{name}/chunks.jsonl")
                v = np.load(DATA / f"rag/{name}/embeddings.npy")
                tf = [Counter(toks(c["embedding_text"] if name == "metadata" else c["text"])) for c in ch]
                df = Counter(w for t in tf for w in t)
                self._profiles[name] = (ch, v / np.linalg.norm(v, axis=1, keepdims=True), tf, df, sum(sum(t.values()) for t in tf) / len(tf))
            return self._profiles[name]

    @cached_property
    def encoder(self):
        from sentence_transformers import SentenceTransformer
        s = json.loads((DATA / "rag/encoder.json").read_text())
        import torch
        gpu = torch.backends.mps.is_available()  # half precision fits 8 GB; checked against the supplied query vectors (cosine >= 0.9998)
        return SentenceTransformer(s["model_id"], revision=s["compatible_query_encoder_revision"], device="mps" if gpu else "cpu", model_kwargs={"torch_dtype": torch.float16} if gpu else {})

    def encode(self, q: str):
        """Query vectors are cached on disk: the encoder is the slowest local step."""
        import numpy as np
        p = ROOT / "runs/qvec" / (hashlib.sha256(q.encode()).hexdigest()[:24] + ".npy")
        with self._lock:
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                np.save(p, self.encoder.encode(q, normalize_embeddings=True, convert_to_numpy=True))
            return np.load(p)

    def search(self, query: str, profile="plain", k=6, method="hybrid", per_doc=2) -> list:
        import numpy as np
        ch, vec, tf, df, avg = self.profile(profile)
        ranks = []
        if method in ("dense", "hybrid"):
            ranks.append(np.argsort(-(vec @ self.encode(query)))[:60].tolist())
        if method in ("keyword", "hybrid"):
            sc = Counter()
            for w in set(toks(query)):
                if w in df:
                    idf = math.log(1 + (len(ch) - df[w] + .5) / (df[w] + .5))
                    for i, t in enumerate(tf):
                        if w in t:
                            sc[i] += idf * t[w] * 2.2 / (t[w] + 1.2 * (.25 + .75 * sum(t.values()) / avg))
            ranks.append([i for i, _ in sc.most_common(60)])
        fused = Counter()
        for r in ranks:
            for n, i in enumerate(r):
                fused[i] += 1 / (60 + n)
        out, per = [], Counter()
        for i, s in fused.most_common():
            c = ch[i]
            if per[c["document_id"]] >= per_doc:
                continue
            per[c["document_id"]] += 1
            out.append({"document_id": c["document_id"], "title": self.judgments[c["document_id"]]["title"], "source_version": c["source_version"], "start": c["source_start"], "end": c["source_end"], "text": c["text"], "score": round(s, 5)})
            if len(out) == k:
                break
        return out

    ROLE_VIEWS = {"facts": ("Facts and procedural history",), "reasoning": ("Court reasoning", "Legal principle", "Precedent relied on", "Precedent not relied on"), "outcome": ("Present court ruling",)}

    def find_in(self, document_id: str, query: str, k=2, width=1100) -> list:
        """Passages of one judgment, in clean_v1 offsets: the best k for the query anywhere, then the best one per view
        (facts, reasoning, outcome). Saved rhetorical roles only choose WHERE to read; the text returned is the source itself."""
        d = self.judgments.get(document_id)
        if not d:
            raise ValueError("unknown document_id")
        t, q = d["text"], set(toks(query))
        idf = self._idf
        spans = [(s, min(len(t), s + width)) for s in range(0, max(1, len(t) - width // 2), width // 2)]
        score = lambda a, b: sum(idf.get(w, 0) for w in q & set(toks(t[a:b])))
        out = []
        free = lambda a, b: all(min(b, o["end"]) - max(a, o["start"]) < width // 3 for o in out)
        for a, b in sorted(spans, key=lambda x: -score(*x)):
            if len(out) < k and score(a, b) and free(a, b):
                out.append({"view": "best match", "start": a, "end": b})
        try:
            roles = self.unit("rhetorical_roles", document_id)["data"]
        except ValueError:  # unit unavailable: reading still works, only less targeted
            roles = []
        for view, names in self.ROLE_VIEWS.items():
            cand = [(max(0, r["start"] - 150), min(len(t), r["start"] + width - 150)) for r in roles if r["role_name"] in names]
            cand = [x for x in cand if free(*x)]
            if cand:
                a, b = max(cand, key=lambda x: (score(*x), x[0]))
                out.append({"view": view, "start": a, "end": b})
        return [{"document_id": document_id, "source_version": "clean_v1", **o, "text": t[o["start"]:o["end"]]} for o in out]

    @cached_property
    def _idf(self):
        df = Counter(w for d in self.judgments.values() for w in set(toks(d["text"])))
        return {w: math.log(1 + len(self.judgments) / n) for w, n in df.items()}

    def locate(self, document_id: str, quote: str):
        """Verify a quote against the real text. Spacing and punctuation may differ; words and their order may not."""
        d = self.judgments.get(document_id)
        q = quote.strip()
        if not d or len(q) < 20:
            return None
        m = re.search(r"\W+".join(re.findall(r"\w+", q)), d["text"], re.I)
        return {"document_id": document_id, "source_version": "clean_v1", "start": m.start(), "end": m.end(), "text": d["text"][m.start():m.end()], "source_text_sha256": d["text_sha256"]} if m else None

    def follow(self, document_id: str) -> list:
        """Resolve a judgment's citations to judgments in the library. BOTH parties must match, so sharing two common words is not enough."""
        out = []
        for c in self.unit("citations", document_id)["data"]:
            name = " ".join(str(c.get(k) or "") for k in ("case_name", "text", "citation", "name", "title"))
            a, best = _parties(name), None
            for i, b in self._title_parties.items():
                if i != document_id and a and b:
                    fit = max(_fit(a, b), _fit(a, b[::-1]))
                    if fit and (best is None or fit > best[0]):
                        best = (fit, i)
            out.append({"citation": name.strip()[:160], "library_document_id": best[1] if best else None})
        return out

    @cached_property
    def _title_parties(self):
        return {i: _parties(re.split(r" on \d", d["title"] or "")[0]) for i, d in self.judgments.items()}


STOP = {"the", "industries", "dead", "lrs", "lr", "thr", "legal", "heirs", "das", "kaur", "and", "ors", "anr", "etc", "others", "another", "state", "union", "india", "uoi", "limited", "ltd", "pvt", "private", "company", "co", "corporation", "corpn", "corp", "insurance", "general", "manager", "chairman", "managing",
        "director", "md", "national", "singh", "kumar", "ram", "court", "supreme", "ms", "messrs", "builders", "contractors", "construction", "constructions", "mills", "bros", "sons", "through", "scc", "air", "scr", "supp", "ssc", "of", "in", "re", "by", "for"}


def _parties(name: str):
    """'N.T.P.C. Ltd v. Reshmi Constructions' -> ({'ntpc'}, {'reshmi'}, raw words). None if it is not a two-party name."""
    n = re.sub(r"(?<=\b[A-Za-z])\.\s?(?=[A-Za-z]\b)", "", name)
    s = re.split(r"\s(?:v|vs|versus)\.?\s", n, maxsplit=1, flags=re.I)
    if len(s) < 2:
        return None
    s[1] = re.split(r"[(\[]?\b(?:1[89]|20)\d\d\b", s[1])[0]
    return tuple(frozenset(re.findall(r"[a-z]{2,}", x.lower())) for x in s)


def _fit(a, b) -> int:
    n = 0
    for x, y in zip(a, b):
        dx, dy = x - STOP, y - STOP
        if 2 * len(dx & dy) >= max(len(dx), len(dy), 1):  # at least half the distinctive words of the longer name
            n += 2 * len(dx & dy)
        elif dx or dy or not (x & y):  # a generic party such as 'Union of India' only matches the same generic party
            return 0
    return n
