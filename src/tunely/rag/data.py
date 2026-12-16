"""RAG datasets: a corpus, questions, and an answer key.

``load_beir("fiqa")`` / ``load_beir("scifact")`` load the public BEIR versions
from Hugging Face. They can be trimmed (``max_queries`` / ``max_docs``) so a
sweep fits on a laptop or a free Colab; all documents relevant to the kept
questions are always kept, the rest of the corpus is a random sample of
distractors.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field


@dataclass
class Document:
    id: str
    text: str
    title: str = ""


@dataclass
class Query:
    id: str
    text: str
    relevant: dict[str, float] = field(default_factory=dict)  # doc id -> relevance grade
    answer: str | None = None                                   # reference answer, if any


@dataclass
class RagDataset:
    name: str
    corpus: list[Document]
    queries: list[Query]

    def __post_init__(self) -> None:
        self._by_id = {d.id: d for d in self.corpus}

    def doc(self, doc_id: str) -> Document | None:
        return self._by_id.get(doc_id)

    def __repr__(self) -> str:
        return f"RagDataset({self.name!r}, {len(self.corpus)} docs, {len(self.queries)} queries)"


BEIR = {"fiqa": "BeIR/fiqa", "scifact": "BeIR/scifact", "nfcorpus": "BeIR/nfcorpus"}


def load_beir(name: str, split: str = "test", max_queries: int | None = 200, max_docs: int | None = 5000,
              seed: int = 0, answer_from_relevant: bool = True) -> RagDataset:
    """Load a BEIR dataset from the Hugging Face Hub (``pip install 'tunely[rag]'``)."""
    from datasets import load_dataset

    repo = BEIR.get(name, name)
    corpus_ds = load_dataset(repo, "corpus", split="corpus")
    queries_ds = load_dataset(repo, "queries", split="queries")
    qrels_ds = load_dataset(f"{repo}-qrels", split=split)

    qrels: dict[str, dict[str, float]] = {}
    for row in qrels_ds:
        if float(row["score"]) > 0:
            qrels.setdefault(str(row["query-id"]), {})[str(row["corpus-id"])] = float(row["score"])

    rng = random.Random(seed)
    qids = sorted(qrels)
    if max_queries and len(qids) > max_queries:
        qids = sorted(rng.sample(qids, max_queries))
    keep_q = set(qids)
    needed_docs = {d for q in qids for d in qrels[q]}

    docs_all = {str(r["_id"]): Document(str(r["_id"]), r.get("text") or "", r.get("title") or "")
                for r in corpus_ds}
    doc_ids = [d for d in needed_docs if d in docs_all]
    if max_docs is None or max_docs >= len(docs_all):
        doc_ids = list(docs_all)
    else:
        others = [d for d in docs_all if d not in needed_docs]
        extra = max(0, max_docs - len(doc_ids))
        doc_ids += rng.sample(others, min(extra, len(others)))
    corpus = [docs_all[d] for d in sorted(doc_ids)]

    queries = []
    for row in queries_ds:
        qid = str(row["_id"])
        if qid in keep_q:
            rel = qrels[qid]
            answer = None
            if answer_from_relevant:
                best = max(rel, key=rel.get)
                if best in docs_all:
                    answer = docs_all[best].text[:1500]
            queries.append(Query(qid, row["text"], rel, answer))
    queries.sort(key=lambda q: q.id)
    return RagDataset(name, corpus, queries)


def toy_dataset(n_topics: int = 30, seed: int = 0) -> RagDataset:
    """A small synthetic dataset for tests and offline tutorials (no downloads)."""
    rng = random.Random(seed)
    subjects = ["solar panels", "index funds", "sourdough bread", "electric cars", "vaccines", "bonsai trees",
                "mortgages", "coral reefs", "jazz piano", "marathon training", "quantum computers", "honeybees",
                "credit scores", "volcanoes", "tea ceremonies", "black holes", "compost", "chess openings",
                "retirement accounts", "glaciers", "3D printing", "migraines", "sea turtles", "wind turbines",
                "stock options", "fermentation", "satellites", "sleep cycles", "tax brackets", "rainforests"]
    facts = ["are best maintained by", "were first developed in", "depend mostly on", "are measured using",
             "can be improved through", "are regulated by"]
    objects = ["regular cleaning", "the early 1950s", "local climate", "standardised units", "careful practice",
               "national agencies", "low fees", "steady temperatures", "public research", "long-term planning"]
    corpus, queries = [], []
    for i in range(min(n_topics, len(subjects))):
        s = subjects[i]
        f = facts[i % len(facts)]
        o = objects[rng.randrange(len(objects))]
        answer = f"{s.capitalize()} {f} {o}."
        filler = " ".join(f"{s} {rng.choice(['often', 'sometimes', 'rarely'])} "
                          f"{rng.choice(['matter', 'vary', 'change'])} in practice." for _ in range(rng.randint(4, 9)))
        corpus.append(Document(f"d{i}", f"{filler} {answer} {filler}", title=s))
        corpus.append(Document(f"x{i}", f"Unrelated note number {i}: " + " ".join(
            rng.choice(subjects) + " " + rng.choice(objects) for _ in range(12))))
        queries.append(Query(f"q{i}", f"What {f.split()[-1]} {s} {' '.join(f.split()[:-1])}?".replace("  ", " "),
                             {f"d{i}": 1.0}, answer))
    return RagDataset("toy", corpus, queries)
