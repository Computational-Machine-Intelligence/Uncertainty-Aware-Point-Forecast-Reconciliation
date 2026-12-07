import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from forecast_reconciliation.experiments import run,verify_run,covariance,baseline_predictions
from forecast_reconciliation.simulation import generate,fit_forecasts,validate_config

SMALL = dict(nodes=6,periods=55,train_end=25,test_days=8,window=12,
             covariance_window=12,lgbm_estimators=8,affected_nodes=2,
             drift_days=4,inactive_fraction=.333,aggregate_noise_sd=100.)


def test_generation_repeatability_and_explicit_activity():
    c = validate_config(SMALL)
    a,b = generate(c),generate(c)
    for key in a:
        assert_allclose(a[key],b[key],equal_nan=True)
    assert np.all((~a["active"]).sum(axis=1) == 2)
    assert np.isfinite(a["X"][7:]).all()
    assert not np.array_equal(a["active"],a["truth"] != 0)


def test_current_truth_not_used_by_fitted_forecaster():
    c = validate_config(SMALL)
    data = generate(c)
    base = fit_forecasts(data,c,"LR")
    changed = {k:v.copy() for k,v in data.items()}
    changed["truth"][c["train_end"]:] += 1e9
    again = fit_forecasts(changed,c,"LR")
    assert_allclose(base["point"],again["point"])


def test_covariance_and_all_baselines_preserve_fixed_total():
    errors = np.array([[1.,2.,np.nan],[2.,np.nan,1.],[3.,5.,2.],[0.,4.,3.]])
    cov,var = covariance(errors,.2)
    assert np.linalg.eigvalsh(cov).min() > 0
    out = baseline_predictions([10.,20.,30.],100.,errors,.2)
    for v in out.values():
        assert abs(v.sum()-100) < 1e-9
    assert_allclose(out["OLS"],np.array([10,20,30])+40/3)
    assert_allclose(out["Top-down"],np.array([10,20,30])*100/60)


def test_end_to_end_evidence_and_repeatability(tmp_path):
    a,b = tmp_path/"a",tmp_path/"b"
    _,m = run(SMALL,a)
    _,n = run(SMALL,b)
    assert m["code_sha256"] == n["code_sha256"]
    assert m["input_array_sha256"] == n["input_array_sha256"]
    for f in ["forecasts.csv","daily_metrics.csv","summary.csv","history_groups.json",
              "compatibility_diagnostic.json"]:
        assert (a/f).read_bytes() == (b/f).read_bytes()
    assert verify_run(a)["status"] == "verified"
    raw = pd.read_csv(a/"forecasts.csv")
    sets = [set(zip(g.regressor,g.day,g.node)) for _,g in raw.groupby("method")]
    assert all(s == sets[0] for s in sets)
    assert len(raw.method.unique()) == 5
    assert raw[raw.method == "Proposed"].observed_centrality.notna().all()
    with pytest.raises(FileExistsError):
        run(SMALL,a)
    with (a/"forecasts.csv").open("a") as f:
        f.write("tamper")
    with pytest.raises(ValueError,match="hash"):
        verify_run(a)


def test_drift_cannot_change_preshift_forecasts_and_affected_set():
    c = validate_config(SMALL)
    data = generate(c)
    base = fit_forecasts(data,c,"LGBM")
    shifted = fit_forecasts(data,{**c,"drift_factor":1.1},"LGBM")
    onset = c["periods"]-c["drift_days"]-c["train_end"]
    assert_allclose(base["point"][:onset],shifted["point"][:onset])
    selected = data["selected"]
    other = np.setdiff1d(np.arange(c["nodes"]),selected)
    assert_allclose(base["point"][:,other],shifted["point"][:,other])
    assert_allclose(base["point"][onset:,selected]*1.1,shifted["point"][onset:,selected])


@pytest.mark.parametrize("bad",[{"nodes":3},{"epsilon":0},{"window":0},
    {"unexpected":2},{"test_days":1000},{"quantile_policy":"silent"},
    {"bias_level":-1},{"short_history":0}])
def test_invalid_configuration_rejected(bad):
    with pytest.raises(ValueError):
        validate_config({**SMALL,**bad})


def _external_forecasts(path):
    rows = []
    for t in range(18):
        for region in ["r0","r1"]:
            rows.append(dict(time=t,node=region,parent="",point=100.+t,
                truth=99.+t,lower=np.nan,upper=np.nan,fixed=True,evaluate=False,
                region=region,period="promotion" if 12 <= t <= 14 else "normal"))
        for i,node in enumerate(["a","b","c","d"]):
            if node == "d" and t in [4,5,13]:
                continue
            parent = "r0" if (i < 2) != (node == "b" and t >= 11) else "r1"
            point = 40.+i+np.sin(t)
            rows.append(dict(time=t,node=node,parent=parent,point=point,
                truth=point+2+np.cos(t),lower=point-5 if i%2 else np.nan,
                upper=point+7 if i%2 else np.nan,fixed=False,evaluate=True,
                region=parent,period="promotion" if 12 <= t <= 14 else "normal"))
    pd.DataFrame(rows).to_csv(path,index=False)
    return pd.DataFrame(rows)


def test_external_run_analysis_and_no_current_outcome_leakage(tmp_path):
    from forecast_reconciliation.experiments import run_forecasts,verify_run,analyze
    source = tmp_path/"base.csv"
    data = _external_forecasts(source)
    run_forecasts(source,tmp_path/"first",start="8",window=6,plots=False,
                  methods=("Proposed","OLS","WLS","MinT-shrink","Top-down"))
    assert verify_run(tmp_path/"first")["status"] == "verified"
    saved = pd.read_csv(tmp_path/"first"/"forecasts.csv")
    assert set(saved.method) == {"Proposed","OLS","WLS","MinT-shrink","Top-down"}
    data.loc[data.time == 17,"truth"] += 10000.
    data.to_csv(tmp_path/"changed.csv",index=False)
    run_forecasts(tmp_path/"changed.csv",tmp_path/"changed",start="8",window=6,plots=False,
                  methods=("Proposed","OLS","WLS","MinT-shrink","Top-down"))
    changed = pd.read_csv(tmp_path/"changed"/"forecasts.csv")
    np.testing.assert_array_equal(saved.prediction,changed.prediction)
    analyze(tmp_path/"first"/"forecasts.csv",tmp_path/"analysis",plots=False)
    assert verify_run(tmp_path/"analysis")["status"] == "verified"
    periods = pd.read_csv(tmp_path/"analysis"/"period_metrics.csv")
    assert set(periods.period) == {"normal","promotion"}


def test_hac_covariance_matches_independent_kernel_matrix():
    from forecast_reconciliation.experiments import paired_hac
    x = np.array([2.,-1.,3.,2.,4.,-2.,1.])
    result = paired_hac(x,lags=2)
    residual = x-x.mean()
    distances = np.abs(np.arange(len(x))[:,None]-np.arange(len(x))[None,:])
    kernel = np.maximum(0.,1-distances/3.)
    expected = np.sqrt(residual@kernel@residual/(len(x)*(len(x)-1)))
    np.testing.assert_allclose(result["standard_error"],expected,rtol=1e-14)
    assert result["ci_lower"] <= result["mean_difference"] <= result["ci_upper"]
    assert paired_hac(np.zeros(5),lags=0)["p_value"] == 1
    with pytest.raises(ValueError):
        paired_hac([1,2],lags=2)


def test_analysis_pairing_zero_rules_and_error_bins():
    from forecast_reconciliation.experiments import analysis_tables
    rows = [dict(time=t,node=str(i),truth=y,prediction=p,method=m)
            for t in range(4) for i,(y,p) in enumerate([(10.,12.),(0.,1.),(100.,100.)])
            for m in ["Proposed","Top-down"]]
    f = pd.DataFrame(rows)
    _,tables = analysis_tables(f,lags=1)
    daily = tables["daily_metrics.csv"]
    # Exactly 20% error is outside the strict CR threshold; zero target omitted.
    np.testing.assert_allclose(daily.cr_percent,50.)
    assert (daily.percentage_omitted_zeros == 1).all()
    counts = tables["error_distribution.csv"]
    assert (counts.groupby("method")["count"].sum() == 12).all()
    with pytest.raises(ValueError,match="duplicate"):
        analysis_tables(pd.concat([f,f.iloc[:1]]))
    with pytest.raises(ValueError,match="unmatched"):
        analysis_tables(f.iloc[1:])
    bad = f.copy();bad.loc[bad.method == "Proposed","truth"] += 1
    with pytest.raises(ValueError,match="truth"):
        analysis_tables(bad)
    bad = f.copy();bad.loc[bad.time == 3,"time"] = 5
    with pytest.raises(ValueError,match="equally spaced"):
        analysis_tables(bad)


def test_aggregation_suite_preserves_source_sum_tie_break(tmp_path):
    import json
    from pathlib import Path
    from forecast_reconciliation.experiments import suite
    from forecast_reconciliation.validation import validate_suite
    config = json.loads((Path(__file__).resolve().parents[1]/"configs/quickstart.json").read_text())
    suite(config,tmp_path/"suite",analyses=["aggregation"])
    report = validate_suite(tmp_path/"suite")
    assert report["scenarios"] == 2
    diagnostic = pd.read_csv(tmp_path/"suite"/"sum"/"solver_diagnostics.csv")
    assert set(diagnostic.backend) == {"highs_plateau_box"}
    assert set(diagnostic.secondary_scope) == {"selected_box"}
