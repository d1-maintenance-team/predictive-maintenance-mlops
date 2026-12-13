"""Generate one canonical FD001 results table from saved artifact JSON files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def collect_rows(root: Path = ROOT) -> list[dict]:
    rows: list[dict] = []

    ref = _load_json(root / "artifacts" / "reference_fd001" / "comparison.json")
    if ref and "metrics" in ref and "xgboost" in ref["metrics"]:
        xgb = ref["metrics"]["xgboost"]
        m = xgb.get("clip_to_model_cap") or xgb["clip_at_zero"]
        rows.append(
            {
                "model": "XGBoost 5-fold ensemble (champion)",
                "rul_cap": int(xgb.get("model_rul_cap", 130)),
                "rmse": float(m["rmse"]),
                "mae": float(m["mae"]),
                "nasa_score": float(m["nasa_score"]),
                "overestimation_pct": float(m["overestimation_percentage"]),
                "source": "artifacts/reference_fd001/comparison.json",
            }
        )

    v7 = _load_json(root / "artifacts" / "lstm_v7" / "official.json")
    if v7 and "official_test_cv20" in v7:
        m = v7["official_test_cv20"]
        rows.append(
            {
                "model": "LSTM v7 GPU 20-model ensemble (CV20, reported)",
                "rul_cap": int(v7.get("cap", 125)),
                "rmse": float(m["rmse"]),
                "mae": float(m["mae"]),
                "nasa_score": float(m["nasa_score_sum"]),
                "overestimation_pct": float(m["overestimation_pct"]),
                "source": "artifacts/lstm_v7/official.json",
            }
        )
    if v7 and "official_test_full_refit4" in v7:
        m_full = v7["official_test_full_refit4"]
        rows.append(
            {
                "model": "LSTM v7 GPU 4-seed full refit (also scored, R10 disclosure)",
                "rul_cap": int(v7.get("cap", 125)),
                "rmse": float(m_full["rmse"]),
                "mae": float(m_full["mae"]),
                "nasa_score": float(m_full["nasa_score_sum"]),
                "overestimation_pct": float(m_full["overestimation_pct"]),
                "source": "artifacts/lstm_v7/official.json",
            }
        )

    lstm_metrics = _load_json(root / "artifacts" / "lstm" / "metrics.json")
    if lstm_metrics and "test" in lstm_metrics:
        t = lstm_metrics["test"]
        rows.append(
            {
                "model": "Conv1D-BiLSTM-Attention 5-fold (archived v6)",
                "rul_cap": 125,
                "rmse": float(t["rmse"]),
                "mae": float(t["mae"]),
                "nasa_score": float(t["nasa_score"]),
                "overestimation_pct": float(t["overestimation_pct"]),
                "source": "artifacts/lstm/metrics.json",
            }
        )

    study = _load_json(root / "artifacts" / "lstm_official" / "comparison.json")
    if study and "metrics" in study and "lstm_study" in study["metrics"]:
        st = study["metrics"]["lstm_study"]
        m = st.get("clip_to_model_cap") or st["clip_at_zero"]
        rows.append(
            {
                "model": "LSTM nested CPU-study candidate (8 epochs)",
                "rul_cap": int(st.get("model_rul_cap", 125)),
                "rmse": float(m["rmse"]),
                "mae": float(m["mae"]),
                "nasa_score": float(m["nasa_score"]),
                "overestimation_pct": float(m["overestimation_percentage"]),
                "source": "artifacts/lstm_official/comparison.json",
            }
        )

    return rows


def render_markdown(rows: list[dict]) -> str:
    header = [
        "| Model | RUL Cap | Test RMSE | Test MAE | NASA Score | Overestimation % | Artifact |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    body = [
        f"| {r['model']} | {r['rul_cap']} | {r['rmse']:.3f} | {r['mae']:.3f} | {r['nasa_score']:.2f} | {r['overestimation_pct']:.1f}% | `{r['source']}` |"
        for r in rows
    ]
    return "\n".join(header + body) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(ROOT / "artifacts" / "results_table.md"))
    args = parser.parse_args()
    rows = collect_rows(ROOT)
    md = render_markdown(rows)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(md, encoding="utf-8")
    print(md, end="")


if __name__ == "__main__":
    main()
