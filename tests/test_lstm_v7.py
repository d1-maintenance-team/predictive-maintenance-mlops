"""Tests for LSTM v7 causality and zero test-set leakage (E8)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ml.common.labels import USEFUL_SENSORS
from ml.lstm.v7 import build_masked_windows, compute_causal_features, create_v7_model

ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_engine(n_cycles: int = 60, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for c in range(1, n_cycles + 1):
        row = {"engine_id": 1, "cycle": c, "setting_1": 0.0, "setting_2": 0.0, "setting_3": 100.0}
        for i, s in enumerate(USEFUL_SENSORS):
            row[s] = float(100.0 + i * 5.0 + c * 0.1 + rng.normal(0, 0.5))
        rows.append(row)
    return pd.DataFrame(rows)


def test_causality_future_changes_do_not_affect_past_prediction() -> None:
    """Changing cycles > t must produce bit-identical features, windows, and predictions at t."""
    df_orig = _make_synthetic_engine(60)
    df_mut = df_orig.copy()
    t_idx = 24  # cycle 25 (also tests short-prefix mask padding when window=40)
    for s in USEFUL_SENSORS:
        df_mut.loc[df_mut["cycle"] > 25, s] = 99999.0

    for mode in ("raw", "raw_ema10", "raw_delta_baseline"):
        f1 = compute_causal_features(df_orig, mode)
        f2 = compute_causal_features(df_mut, mode)
        np.testing.assert_allclose(f1[: t_idx + 1], f2[: t_idx + 1], rtol=0, atol=1e-6)

        cfg = {
            "window": 40, "conv": True, "hidden": 32, "layers": 1,
            "bidirectional": True, "pooling": "attention", "age_channel": True,
            "dropout": 0.1, "cap": 130,
        }
        x1, a1 = build_masked_windows(f1, df_orig["cycle"].to_numpy(), np.array([t_idx]), 40, True)
        x2, a2 = build_masked_windows(f2, df_mut["cycle"].to_numpy(), np.array([t_idx]), 40, True)
        np.testing.assert_array_equal(x1, x2)
        np.testing.assert_array_equal(a1, a2)
        # Verify mask channel has 15 zeros (padded) and 25 ones (valid)
        assert float(x1[0, :, -1].sum()) == 25.0
        assert float(x1[0, :15, -1].sum()) == 0.0

        torch.manual_seed(0)
        model = create_v7_model(cfg, f1.shape[1]).eval()
        with torch.no_grad():
            p1 = model(torch.from_numpy(x1), torch.from_numpy(a1)).item()
            p2 = model(torch.from_numpy(x2), torch.from_numpy(a2)).item()
        assert p1 == p2


def test_no_test_file_reads_outside_official_eval() -> None:
    """Static check: test_FD001.txt and RUL_FD001.txt are only referenced inside run_final_and_official."""
    src = (ROOT / "ml" / "lstm" / "v7.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name != "run_final_and_official":
            fn_src = ast.get_source_segment(src, node) or ""
            assert "test_FD001.txt" not in fn_src, f"test_FD001.txt referenced in {node.name}"
            assert "RUL_FD001.txt" not in fn_src, f"RUL_FD001.txt referenced in {node.name}"


def test_protocol_locks_single_official_variant() -> None:
    """R10: protocol.json must lock one reported_variant and run_final_and_official must score only that variant."""
    src = (ROOT / "ml" / "lstm" / "v7.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    by_name = {n.name: ast.get_source_segment(src, n) or "" for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert '"reported_variant": "cv20"' in by_name["write_protocol"]
    eval_src = by_name["run_final_and_official"]
    assert 'protocol.get("reported_variant")' in eval_src
    assert '"official_test_full_refit4": m_full4' not in eval_src
