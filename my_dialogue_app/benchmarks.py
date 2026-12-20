import csv
from pathlib import Path
from typing import List

BENCHMARK_SPECS = [
    ("albert_evaluation.csv", "Local ALBERT (300/1000 QQP)"),
    ("openai_evaluation.csv", "OpenAI text-embedding-3-large (300/1000 QQP)"),
    ("albert_evaluation_full.csv", "Local ALBERT (1000/1000 QQP)"),
    ("new_evaluation_report.csv", "OpenAI ada-002 + GPTCache (1000/1000 QQP)"),
]


def load_benchmarks(experiments_dir: Path) -> List[dict]:
    """Compute summary metrics from experiment CSVs if present."""
    summaries: List[dict] = []
    if not experiments_dir.exists():
        return summaries

    for filename, label in BENCHMARK_SPECS:
        path = experiments_dir / filename
        if not path.exists():
            continue

        with path.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            continue

        tp = sum(1 for r in rows if r.get("Result Type", r.get("Result_Type")) == "True Positive")
        fp = sum(1 for r in rows if r.get("Result Type", r.get("Result_Type")) == "False Positive")
        fn = sum(1 for r in rows if r.get("Result Type", r.get("Result_Type")) == "False Negative")
        tn = sum(1 for r in rows if r.get("Result Type", r.get("Result_Type")) == "True Negative")
        times = [
            float(r["Time(s)"])
            for r in rows
            if r.get("Time(s)") not in (None, "", "N/A")
        ]

        prec = (tp / (tp + fp) * 100.0) if (tp + fp) else 0.0
        rec = (tp / (tp + fn) * 100.0) if (tp + fn) else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        acc = ((tp + tn) / len(rows) * 100.0) if rows else 0.0
        avg_ms = (sum(times) / len(times) * 1000.0) if times else 0.0

        summaries.append(
            {
                "name": label,
                "file": filename,
                "samples": len(rows),
                "accuracy": round(acc, 1),
                "precision": round(prec, 1),
                "recall": round(rec, 1),
                "f1": round(f1, 1),
                "avg_ms": round(avg_ms, 1),
            }
        )
    return summaries
