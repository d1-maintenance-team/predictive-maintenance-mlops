"""Unit tests for Workstream F1 (monitoring-only truth), F2 (uncertainty), and F7 (maintenance plan)."""

from __future__ import annotations

from api.maintenance import build_maintenance_plan, recommend_action
from streaming.consumer import build_influx_point, load_monitoring_truth_table


def test_f7_recommend_action_boundaries() -> None:
    assert recommend_action(0.0, 20.0, 50.0) == "inspect now"
    assert recommend_action(19.99, 20.0, 50.0) == "inspect now"
    assert recommend_action(20.0, 20.0, 50.0) == "plan within 20 cycles"
    assert recommend_action(49.6, 20.0, 50.0) == "plan within 50 cycles"
    assert recommend_action(50.0, 20.0, 50.0) == "monitor"
    assert recommend_action(120.0, 20.0, 50.0) == "monitor"


def test_f7_build_maintenance_plan_sorts_by_rul_low() -> None:
    rows = [
        {"engine_id": 1, "predicted_rul": 40.0, "rul_low": 35.0},
        {"engine_id": 2, "predicted_rul": 25.0, "rul_low": 18.0},
        {"engine_id": 3, "predicted_rul": 80.0, "rul_low": 72.0},
    ]
    plan = build_maintenance_plan(rows, critical=20.0, warning=50.0)
    assert [p["engine_id"] for p in plan] == [2, 1, 3]
    assert plan[0]["recommended_action"] == "inspect now"
    assert plan[1]["recommended_action"] == "plan within 35 cycles"
    assert plan[2]["recommended_action"] == "monitor"


def test_f1_monitoring_truth_table_and_point_fields() -> None:
    truth = load_monitoring_truth_table("data")
    assert len(truth) == 100
    last_cyc, final_rul = truth[31]
    assert last_cyc == 196 and final_rul == 8.0

    # At cycle 196, true_rul == 8.0; at cycle 190, true_rul == 14.0
    pt = build_influx_point(
        engine_id=31,
        cycle=190,
        prediction={"predicted_rul": 12.0, "rul_low": 9.5, "rul_high": 14.5, "status": "CRITICAL", "status_code": 2},
        latest_row={},
        event_lag_s=0.1,
        dataset="test",
        truth_table=truth,
    )
    lp = pt.to_line_protocol()
    assert "true_rul=14" in lp
    assert "abs_error=2" in lp
    assert "sq_error=4" in lp
    assert "rul_low=9.5" in lp
    assert "rul_high=14.5" in lp

    # For dataset="train", true_rul must NOT be looked up from test truth table
    pt_train = build_influx_point(
        engine_id=31,
        cycle=190,
        prediction={"predicted_rul": 12.0, "status": "CRITICAL", "status_code": 2},
        latest_row={},
        event_lag_s=0.1,
        dataset="train",
        truth_table=truth,
    )
    assert "true_rul=" not in pt_train.to_line_protocol()
