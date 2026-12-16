import bm25s, Stemmer

stemmer = Stemmer.Stemmer("english")

def run_bm25(corpus, queries, k1, b, k=100):
    doc_ids = list(corpus)
    docs = [corpus[d].get("title", "") + " " + corpus[d]["text"] for d in doc_ids]
    retriever = bm25s.BM25(k1=k1, b=b)
    retriever.index(bm25s.tokenize(docs, stopwords="en", stemmer=stemmer, show_progress=False),
                    show_progress=False)
    qids = list(queries)
    q_tokens = bm25s.tokenize([queries[q] for q in qids], stopwords="en",
                              stemmer=stemmer, show_progress=False)
    res, scores = retriever.retrieve(q_tokens, k=k, show_progress=False)
    return {q: {doc_ids[i]: float(s) for i, s in zip(res[n], scores[n])}
            for n, q in enumerate(qids)}
