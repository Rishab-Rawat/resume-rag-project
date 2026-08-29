"""
evaluate.py
Standalone performance evaluation (separate from the notebook so metrics can
be regenerated from the command line / CI without a Jupyter kernel).

Produces metrics.json with:
  - indexing latency (from the last --rebuild)
  - per-job retrieval accuracy (recall@10, precision@10) against ground truth
  - per-job and aggregate query latency

Usage:
    python resume_rag.py --rebuild   # build the store first
    python evaluate.py
"""
import json
import os
import time

from resume_rag import ResumeRAG, BASE_DIR
from job_matcher import JobMatcher, MustHaveRequirement

RESUME_DIR = os.path.join(BASE_DIR, "resumes")
JD_DIR = os.path.join(BASE_DIR, "job_descriptions")


def main():
    with open(os.path.join(RESUME_DIR, "_ground_truth.json")) as f:
        ground_truth = json.load(f)
    with open(os.path.join(JD_DIR, "_jobs_meta.json")) as f:
        jobs_meta = json.load(f)

    build_stats = {}
    stats_path = os.path.join(BASE_DIR, "build_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            build_stats = json.load(f)

    rag = ResumeRAG()
    matcher = JobMatcher(rag, top_k=10)

    per_job = []
    latencies = []
    for job in jobs_meta:
        with open(os.path.join(JD_DIR, f"{job['id']}.txt")) as f:
            jd_text = f.read()
        must_have = MustHaveRequirement(**job["must_have"])

        t0 = time.time()
        result = matcher.match(jd_text, must_have=must_have, top_k=10)
        latency_ms = result["latency_ms"]
        latencies.append(latency_ms)

        retrieved = {m["resume_path"].split("/")[-1] for m in result["top_matches"]}
        relevant = {g["file"] for g in ground_truth if g["role_category"] == job["target_role"]}
        hits = retrieved & relevant
        recall = len(hits) / len(relevant) if relevant else None
        precision = len(hits) / len(retrieved) if retrieved else None

        per_job.append({
            "job_id": job["id"],
            "title": job["title"],
            "recall_at_10": round(recall, 3) if recall is not None else None,
            "precision_at_10": round(precision, 3) if precision is not None else None,
            "latency_ms": latency_ms,
        })

    metrics = {
        "indexing": build_stats,
        "retrieval": {
            "per_job": per_job,
            "mean_recall_at_10": round(sum(r["recall_at_10"] for r in per_job) / len(per_job), 3),
            "mean_precision_at_10": round(sum(r["precision_at_10"] for r in per_job) / len(per_job), 3),
        },
        "latency": {
            "mean_ms": round(sum(latencies) / len(latencies), 1),
            "p95_ms": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 1),
            "max_ms": round(max(latencies), 1),
        },
    }

    out_path = os.path.join(BASE_DIR, "metrics.json")
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
