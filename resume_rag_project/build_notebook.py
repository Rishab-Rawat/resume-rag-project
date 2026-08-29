"""
build_notebook.py
Builds notebooks/resume_rag_analysis.ipynb using nbformat. Kept as a script
(rather than hand-editing raw .ipynb JSON) so the notebook's cells are easy to
review and modify as plain Python/Markdown here.
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------------------
md("""# Resume RAG System -- Experimentation & Analysis

This notebook builds the vector store, runs the job-matching engine against
every sample job description, and measures:

1. **Retrieval accuracy** -- recall@k against a known ground truth (which
   resumes actually belong to the target role for each JD)
2. **Latency** -- indexing time and per-query matching time
3. **Qualitative results** -- top matches, reasoning, and where the hybrid
   (semantic + keyword) score helps vs. semantic-only

**A note on the embedding backend:** this sandbox has no network access to
huggingface.co / api.openai.com / api.cohere.ai (confirmed via a direct HTTP
test below), so the pipeline runs on a local TF-IDF+SVD embedding fallback
(see `embeddings.py`). The architecture is provider-agnostic -- every backend
implements the same `.encode()` interface -- so pointing `ResumeRAG` at
`embedding_backend="huggingface"` (or `"openai"`/`"cohere"` with an API key)
on a machine with normal internet access is a one-line change, and everything
below runs unmodified.
""")

code("""import sys, os, time, json
sys.path.insert(0, os.path.abspath('..'))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from resume_rag import ResumeRAG, BASE_DIR
from job_matcher import JobMatcher, MustHaveRequirement, extract_must_have

RESUME_DIR = os.path.join(os.path.dirname(BASE_DIR), 'resumes') if False else os.path.join(BASE_DIR, 'resumes')
JD_DIR = os.path.join(BASE_DIR, 'job_descriptions')
""")

code("""# Confirm (rather than assume) that hosted embedding providers are unreachable here.
import urllib.request
for host in ['https://huggingface.co', 'https://api.openai.com', 'https://api.cohere.ai']:
    try:
        req = urllib.request.Request(host, method='HEAD')
        urllib.request.urlopen(req, timeout=4)
        print(host, '-> reachable')
    except Exception as e:
        print(host, '->', type(e).__name__, str(e)[:80])
""")

md("## 1. Build (or rebuild) the vector store\n\nThis runs the full Part-A pipeline: load -> section-chunk -> extract metadata -> embed -> upsert into ChromaDB.")

code("""rag = ResumeRAG()
build_stats = rag.build(resume_dir=RESUME_DIR)
build_stats
""")

md("""### Inspect chunking output for one resume

Confirms chunks are section-aligned (not arbitrary character windows).
""")

code("""from resume_rag import load_resumes, chunk_resume, extract_metadata

resumes = load_resumes(RESUME_DIR)
sample_file = sorted(resumes.keys())[0]
chunks = chunk_resume(sample_file, resumes[sample_file])
for c in chunks:
    print(f\"--- {c.section} ---\")
    print(c.text[:200].replace(chr(10), ' | '))
    print()
""")

code("""meta = extract_metadata(sample_file, resumes[sample_file], RESUME_DIR)
meta
""")

md("## 2. Ground truth for evaluation\n\nThe dataset generator saved which role category and skill set each resume actually belongs to. We use that to measure whether the retrieval pipeline surfaces the *right* candidates for each job description -- not just whether it returns something.")

code("""with open(os.path.join(RESUME_DIR, '_ground_truth.json')) as f:
    ground_truth = json.load(f)
gt_df = pd.DataFrame(ground_truth)
gt_df.head()
""")

code("""with open(os.path.join(JD_DIR, '_jobs_meta.json')) as f:
    jobs_meta = json.load(f)
jobs_df = pd.DataFrame(jobs_meta)
jobs_df[['id', 'title', 'target_role']]
""")

md("""## 3. Run the job matcher against every job description

For each JD we record:
- the ranked candidate list and scores
- **latency** of the match() call
- **recall@10**: of all resumes whose ground-truth `role_category` matches
  the JD's `target_role`, what fraction were retrieved in the top 10?
- **precision@10**: of the top 10 retrieved, what fraction actually belong
  to the target role?
""")

code("""matcher = JobMatcher(rag, top_k=10)

eval_rows = []
match_results = {}

for job in jobs_meta:
    with open(os.path.join(JD_DIR, f\"{job['id']}.txt\")) as f:
        jd_text = f.read()

    must_have = MustHaveRequirement(
        skills=job['must_have']['skills'], min_years=job['must_have']['min_years']
    )

    t0 = time.time()
    result = matcher.match(jd_text, must_have=must_have, top_k=10)
    latency_ms = result['latency_ms']
    match_results[job['id']] = result

    retrieved_files = {m['resume_path'].split('/')[-1] for m in result['top_matches']}
    relevant_files = set(gt_df[gt_df.role_category == job['target_role']].file)

    hits = retrieved_files & relevant_files
    recall = len(hits) / len(relevant_files) if relevant_files else float('nan')
    precision = len(hits) / len(retrieved_files) if retrieved_files else float('nan')

    eval_rows.append({
        'job_id': job['id'],
        'title': job['title'],
        'target_role': job['target_role'],
        'num_relevant_in_corpus': len(relevant_files),
        'num_retrieved': len(retrieved_files),
        'num_hits': len(hits),
        'recall_at_10': round(recall, 3),
        'precision_at_10': round(precision, 3),
        'latency_ms': latency_ms,
        'top1_candidate': result['top_matches'][0]['candidate_name'] if result['top_matches'] else None,
        'top1_score': result['top_matches'][0]['match_score'] if result['top_matches'] else None,
    })

eval_df = pd.DataFrame(eval_rows)
eval_df
""")

md("### Summary metrics")

code("""print(f\"Mean recall@10:    {eval_df.recall_at_10.mean():.3f}\")
print(f\"Mean precision@10: {eval_df.precision_at_10.mean():.3f}\")
print(f\"Mean query latency: {eval_df.latency_ms.mean():.1f} ms\")
print(f\"Max query latency:  {eval_df.latency_ms.max():.1f} ms\")
""")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].bar(eval_df.job_id, eval_df.recall_at_10, color='#4C72B0', label='Recall@10')
axes[0].bar(eval_df.job_id, eval_df.precision_at_10, color='#DD8452', alpha=0.6, width=0.4, label='Precision@10')
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel('Score')
axes[0].set_title('Retrieval accuracy per job description')
axes[0].tick_params(axis='x', rotation=45)
axes[0].legend()

axes[1].bar(eval_df.job_id, eval_df.latency_ms, color='#55A868')
axes[1].set_ylabel('Latency (ms)')
axes[1].set_title('End-to-end match() latency per query')
axes[1].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('retrieval_metrics.png', dpi=120)
plt.show()
""")

md("""## 4. Semantic-only vs. hybrid (semantic + keyword) comparison

The assignment specifically calls for hybrid search. Here we re-run one JD
with keyword weight zeroed out to see whether the keyword/BM25 signal is
actually pulling its weight, rather than assuming it does.
""")

code("""import job_matcher as jm_module

def run_with_weights(jd_text, must_have, sem_w, kw_w):
    old_sem, old_kw = jm_module.SEMANTIC_WEIGHT, jm_module.KEYWORD_WEIGHT
    jm_module.SEMANTIC_WEIGHT, jm_module.KEYWORD_WEIGHT = sem_w, kw_w
    try:
        m = jm_module.JobMatcher(rag, top_k=10)
        return m.match(jd_text, must_have=must_have, top_k=10)
    finally:
        jm_module.SEMANTIC_WEIGHT, jm_module.KEYWORD_WEIGHT = old_sem, old_kw

target_job = jobs_meta[0]  # jd_backend_senior
with open(os.path.join(JD_DIR, f\"{target_job['id']}.txt\")) as f:
    jd_text = f.read()
must_have = MustHaveRequirement(**target_job['must_have'])

semantic_only = run_with_weights(jd_text, must_have, sem_w=1.0, kw_w=0.0)
hybrid = run_with_weights(jd_text, must_have, sem_w=0.65, kw_w=0.35)

relevant_files = set(gt_df[gt_df.role_category == target_job['target_role']].file)

def recall_of(result):
    retrieved = {m['resume_path'].split('/')[-1] for m in result['top_matches']}
    return len(retrieved & relevant_files) / len(relevant_files)

print(f\"Job: {target_job['title']}\")
print(f\"  Semantic-only recall@10: {recall_of(semantic_only):.3f}\")
print(f\"  Hybrid recall@10:        {recall_of(hybrid):.3f}\")
print()
print('Top 3, semantic-only:')
for m in semantic_only['top_matches'][:3]:
    print(f\"  {m['candidate_name']:20s} score={m['match_score']:5.1f}\")
print('Top 3, hybrid:')
for m in hybrid['top_matches'][:3]:
    print(f\"  {m['candidate_name']:20s} score={m['match_score']:5.1f}\")
""")

md("""## 5. Must-have filtering in action

Show a case where a semantically-similar candidate is correctly excluded
(or ranked down) for missing a stated must-have requirement.
""")

code("""job = next(j for j in jobs_meta if j['id'] == 'jd_ml_engineer')
with open(os.path.join(JD_DIR, f\"{job['id']}.txt\")) as f:
    jd_text = f.read()
must_have = MustHaveRequirement(skills=['Python', 'Machine Learning'], min_years=4)
result = matcher.match(jd_text, must_have=must_have, top_k=10)

rows = []
for m in result['top_matches']:
    rows.append({
        'candidate': m['candidate_name'],
        'score': m['match_score'],
        'years_exp': m['years_experience'],
        'passed_must_have': m['passed_must_have'],
        'missing_skills': ', '.join(m['missing_must_have_skills']),
    })
pd.DataFrame(rows)
""")

md("## 6. Full example output (matches the assignment's required JSON shape)")

code("""example = match_results['jd_ml_engineer']
print(json.dumps({
    'job_description': example['job_description'][:120] + '...',
    'top_matches': example['top_matches'][:2],
}, indent=2))
""")

md("""## 7. Limitations & what changes with a real embedding model

- The local TF-IDF+SVD fallback captures lexical overlap and co-occurrence
  patterns well (as the recall numbers above show for this dataset, where
  every role's vocabulary is fairly distinct), but it won't generalize to
  paraphrases or synonyms a neural embedding would catch (e.g. matching
  "led a team" to "managed engineers" without shared words).
- With `ResumeRAG(embedding_backend="huggingface")` and internet access,
  `all-MiniLM-L6-v2` (or a larger model) would be expected to lift recall
  further on paraphrase-heavy or more loosely-worded job descriptions than
  this synthetic dataset's fairly template-driven language exercises.
- This dataset's resumes are synthetic and template-generated, which makes
  the ground-truth role categories unambiguous. Real resumes are messier;
  section headers vary in wording (e.g. "Work History" vs "Experience"),
  which `chunk_resume()`'s exact-header match would need to be made more
  robust to (fuzzy header matching or an LLM-based section classifier)
  before use on real-world resumes.
""")

nb['cells'] = cells
nb['metadata'] = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}

import os
out_path = os.path.join(os.path.dirname(__file__), "notebooks", "resume_rag_analysis.ipynb")
with open(out_path, "w") as f:
    nbf.write(nb, f)
print("wrote", out_path)
