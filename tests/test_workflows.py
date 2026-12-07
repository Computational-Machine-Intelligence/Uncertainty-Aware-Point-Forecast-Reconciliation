"""Mixed-hierarchy use, score variants, and the installed CLI."""
import json
import subprocess
import sys
from pathlib import Path
import numpy as np
from forecast_reconciliation import Forecast, RollingCalibration, reconcile, sum_reference


def test_mixed_hierarchy_with_retained_histories():
    calibration = RollingCalibration(window=4)
    for time in range(4):
        calibration.observe("a", time, 10 + time, Forecast(10))
        calibration.observe("b", time, 20 + time, Forecast(20, "dq", 15, 28))
        calibration.observe("region", time, 32 + time, Forecast(30))
    forecasts = [Forecast(12), Forecast(22, "dq", 17, 30),
                 Forecast(7), Forecast(35)]
    nodes = ["a", "b", "new", "region"]
    A = np.array([[-1, 0, -1, 1], [0, 1, 0, 0]], float)
    c = np.array([0, 25], float)
    histories = [calibration.history(node, 4) for node in nodes]
    result = reconcile(forecasts, histories, A, c)
    np.testing.assert_allclose(A @ result.values, c, atol=1e-6)
    assert len(histories[2]) == 0
    np.testing.assert_allclose(histories[0], [0, 1, 2, 3])


def test_score_and_sum_ablations():
    A, c = np.ones((1, 2)), np.array([4.])
    histories = [np.array([0., 1., 2., 3.])] * 2
    for kind in ["pt", "dq", "unsigned_dq", "magnitude", "qmag"]:
        forecasts = [Forecast(1, kind, 0, 3), Forecast(2, kind, 0, 4)]
        result = reconcile(forecasts, histories, A, c)
        np.testing.assert_allclose(A @ result.values, c, atol=1e-6)
    result = sum_reference([Forecast(1), Forecast(2)], histories, A, c)
    np.testing.assert_allclose(A @ result["values"], c, atol=1e-6)


def test_source_cli_runs_outside_checkout(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env_python = sys.executable
    command = [env_python, "-s", str(root / "run.py")]
    config = root / "configs/quickstart.json"
    output = tmp_path / "run"
    done = subprocess.run(command + ["run", "--config", str(config),
                                    "--output", str(output)],
                          cwd=tmp_path, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    report = subprocess.run(command + ["verify", "--run", str(output)],
                            cwd=tmp_path, capture_output=True, text=True, check=True)
    assert json.loads(report.stdout)["status"] == "verified"
    assert json.loads((output / "manifest.json").read_text())["data_source"] == "synthetic"


def test_three_level_csv_default_cli_and_analysis(tmp_path):
    import pandas as pd
    rows = []
    dates = pd.date_range("2023-05-15",periods=18)
    for t,date in enumerate(dates):
        leaves = [40.+j+np.sin(t+j) for j in range(4)]
        for node,parent,truth,point,fixed in [
            ("root","",sum(leaves),180.+np.cos(t),True),
            ("west","root",sum(leaves[:2]),88.+np.cos(t),False),
            ("east","root",sum(leaves[2:]),90.+np.sin(t),False),
            *[(node,"west" if j < 2 else "east",leaves[j],42.+j,False)
              for j,node in enumerate(["001","NA","c","d"])]]:
            rows.append(dict(time=date.strftime("%Y-%m-%d"),node=node,parent=parent,
                             truth=truth,point=point,fixed=fixed))
    source = tmp_path/"base.csv"
    pd.DataFrame(rows).to_csv(source,index=False)
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable,"-s",str(root/"run.py")]
    output = tmp_path/"evaluated"
    done = subprocess.run(command+["run","--forecasts",str(source),"--start","2023-05-25",
                                  "--output",str(output),"--no-plots"],
                          cwd=tmp_path,text=True,capture_output=True)
    assert done.returncode == 0,done.stderr
    raw = pd.read_csv(output/"forecasts.csv",dtype={"node":str},keep_default_na=False)
    assert set(raw.method) == {"Proposed","OLS"}
    assert set(raw.node) == {"001","NA","c","d"}
    verify = subprocess.run(command+["verify","--run",str(output)],
                            cwd=tmp_path,text=True,capture_output=True)
    assert verify.returncode == 0,verify.stderr
    analysis = subprocess.run(command+["analyze","--forecasts",str(output/"forecasts.csv"),
        "--baseline","OLS","--output",str(tmp_path/"analysis"),"--no-plots"],
        cwd=tmp_path,text=True,capture_output=True)
    assert analysis.returncode == 0,analysis.stderr
