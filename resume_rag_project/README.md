# Resume RAG System

A retrieval-augmented resume/job-matching system: chunk & embed resumes into
a vector database, then semantically + lexically match them against job
descriptions with scoring, must-have filtering, and reasoning.

## Contents

```
resume_rag.py           Part A: document processing, chunking, metadata, embedding, vector store
job_matcher.py           Part B: hybrid semantic+keyword job matching, scoring, filtering
embeddings.py             Pluggable embedding backend (HuggingFace / OpenAI / Cohere / local fallback)
generate_dataset.py       Generates the 36-resume / 6-JD synthetic dataset + ground truth
evaluate.py               Standalone metrics script (recall@10, precision@10, latency) -> metrics.json
resumes/                  36 generated resumes (.txt) + _ground_truth.json
job_descriptions/         6 generated job descriptions (.txt) + _jobs_meta.json
chroma_db/                Persistent ChromaDB store (created by `python resume_rag.py --rebuild`)
notebooks/resume_rag_analysis.ipynb   Experimentation & analysis notebook (pre-executed)
```

## Setup

```bash
pip install chromadb sentence-transformers rank-bm25 scikit-learn pandas numpy matplotlib joblib jupyter
python generate_dataset.py        # (already generated; re-run to regenerate)
python resume_rag.py --rebuild    # builds the vector store from resumes/
python evaluate.py                # runs the matcher against all 6 JDs, writes metrics.json
```

Try a single match from the command line:

```bash
python job_matcher.py --jd job_descriptions/jd_ml_engineer.txt \
    --must-have-skills Python "Machine Learning" --min-years 4 --top-k 5
```

## Important: embedding backend in this environment

This project was built and run inside a network-restricted sandbox with **no
egress to huggingface.co, api.openai.com, or api.cohere.ai** (verified with a
direct HTTPS request -- all three return `403 host_not_allowed`). Since the
assignment names OpenAI/Cohere/HuggingFace as *options*, `embeddings.py`
implements all three behind one interface, plus a fourth, local option:

- `SentenceTransformerBackend` -- HuggingFace `all-MiniLM-L6-v2` (the intended default)
- `OpenAIEmbeddingBackend` -- `text-embedding-3-small` (needs `OPENAI_API_KEY`)
- `CohereEmbeddingBackend` -- `embed-english-v3.0` (needs `COHERE_API_KEY`)
- `TfidfSvdEmbeddingBackend` -- local TF-IDF + truncated SVD (LSA). No network, no API key.

`ResumeRAG(embedding_backend="auto")` (the default) tries the hosted options
in order and falls back to the local one only if none are reachable/configured
-- which is what happens in this sandbox, and is why every result in this repo
was produced with the TF-IDF+SVD backend. **On a machine with normal internet
access, change one line** -- `ResumeRAG(embedding_backend="huggingface")` --
and the rest of the code (chunking, metadata extraction, hybrid search,
scoring, notebook) runs completely unchanged, since every backend implements
the same `.encode(texts) -> list[list[float]]` interface.

This matters for interpreting the results below: the retrieval-accuracy
numbers reflect a lexical/co-occurrence embedding, not a neural one. On this
dataset (where each role's resumes use fairly distinct vocabulary) that
already reaches 100% recall@10; a neural embedding would be expected to do
better specifically on paraphrased or loosely-worded job descriptions where
there's no shared vocabulary to key off of.

## Architecture notes

**Chunking (`chunk_resume`)** splits by recognized section headers (SUMMARY,
SKILLS, EXPERIENCE, EDUCATION, CERTIFICATIONS) rather than a fixed character
window, so a retrieved chunk is always a complete, coherent unit -- an
Experience chunk never gets cut off mid-bullet. The header/contact block
(name, title, contact info) is kept as its own chunk since it's where the
candidate's identity lives.

**Metadata extraction** pulls skills via a keyword vocabulary match, years of
experience via two complementary heuristics (an explicit "N years" phrase, and
the span covered by the Experience section's date ranges, taking the max),
and education via a section-anchored regex. All chunks belonging to one resume
carry that resume's metadata, so filtering works regardless of which chunk a
semantic search actually matched on.

**Hybrid search (`JobMatcher`)** combines:
1. Dense semantic similarity (ChromaDB cosine similarity over embedded
   section-chunks, aggregated per candidate by taking their best-matching
   chunk).
2. Sparse keyword relevance (BM25 over each candidate's full resume text
   against the JD), which catches exact-term matches a dense embedding can
   sometimes blur across near-synonyms.

These are combined `0.65 * semantic + 0.35 * keyword` into a 0-100 match
score. Must-have requirements (skills + minimum years, either auto-extracted
from the JD text via `extract_must_have()` or passed explicitly) don't hard-
delete non-qualifying candidates -- they're sorted below qualifying ones, so
you can see who almost qualified and why (`missing_must_have_skills`).

## Metrics (see `metrics.json` / the notebook for full detail)

Measured against the 36-resume / 6-role synthetic dataset, TF-IDF+SVD backend:

| Metric | Value |
|---|---|
| Indexing time (36 resumes -> 216 chunks) | ~5s |
| Mean recall@10 | 1.00 |
| Mean precision@10 | 0.60 (expected: only 6/36 resumes truly match each role, and top_k=10) |
| Warm query latency (matching, per JD) | ~30-45 ms |
| Cold-start latency (first query, loading cached embedder) | ~5.3 s |

## Known limitations

- **Synthetic dataset**: resumes are template-generated, so ground-truth role
  labels are unambiguous -- real resumes are messier (varied section-header
  wording, inconsistent formatting) and would need more robust section
  detection (fuzzy header matching or an LLM-based classifier) than the exact
  string match `chunk_resume()` currently uses.
- **Local embedding fallback**: see the backend section above -- lexical
  overlap, not learned semantic generalization. Swap to `"huggingface"` given
  network access for the intended behavior.
- **Skill vocabulary is hardcoded** (`KNOWN_SKILLS` in `resume_rag.py`) rather
  than pulled from a maintained taxonomy; skills outside that list won't be
  extracted into structured metadata (though they still contribute to
  semantic and keyword matching via the raw chunk text).
- **Must-have year/skill extraction from free-text JDs is heuristic** (regex
  over "N+ years" phrases and a skill-vocabulary scan) -- for a demo JD this
  works; a production system would likely want this to be verified or
  overridden by a recruiter rather than trusted blindly.

## Deliverables checklist

- [x] Complete RAG implementation (`resume_rag.py`, `job_matcher.py`, `embeddings.py`)
- [x] Dataset: 36 resumes across 6 roles, 6 job descriptions (`generate_dataset.py`)
- [x] Jupyter notebook with experimentation & analysis (`notebooks/resume_rag_analysis.ipynb`, pre-executed)
- [x] Performance metrics: retrieval accuracy & latency (`evaluate.py` -> `metrics.json`, and in the notebook)
- [ ] Demo video (3-4 minutes) -- not produced here (no screen/video recording
      in this environment); the notebook and CLI commands above are the
      fastest way to record one: run `python resume_rag.py --rebuild`, then
      `python job_matcher.py --jd job_descriptions/jd_ml_engineer.txt ...`,
      then walk through the notebook's sections 3-5.
