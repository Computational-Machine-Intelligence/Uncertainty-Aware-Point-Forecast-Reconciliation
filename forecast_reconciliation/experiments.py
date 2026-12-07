"""Synthetic experiments, baseline comparisons, and saved-result verification."""
from dataclasses import asdict
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import time
import numpy as np
import pandas as pd
from .core import Forecast,RollingCalibration,centrality,reconcile
from .simulation import validate_config,generate,fit_forecasts


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scientific_digest(arrays):
    h = hashlib.sha256()
    for name,value in sorted(arrays.items()):
        a = np.ascontiguousarray(value)
        h.update(name.encode()); h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode()); h.update(a.tobytes())
    return h.hexdigest()


def code_fingerprint():
    root = Path(__file__).parent
    hashes = {p.name:sha256_file(p) for p in sorted(root.glob("*.py"))}
    digest = hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    return digest,hashes


def covariance(past_errors,shrinkage):
    """Estimate covariance from centered residuals with diagonal shrinkage.

    Missing centered residuals use zero (mean imputation), and each column
    is scaled by its observed count.
    """
    e = np.asarray(past_errors,float)
    count = np.isfinite(e).sum(axis=0)
    mean = np.nansum(e,axis=0)/np.maximum(count,1)
    z = np.where(np.isfinite(e),e-mean,0)/np.sqrt(np.maximum(count-1,1))
    cov = z.T@z
    d = np.diag(cov).copy()
    positive = d[d > 0]
    floor = max(1e-8,float(np.median(positive))*1e-6 if len(positive) else 1.)
    d = np.maximum(d,floor)
    cov += np.diag(d-np.diag(cov))
    return (1-shrinkage)*cov+shrinkage*np.diag(d),d


def baseline_predictions(point,total,past_errors,shrinkage):
    """Same immutable aggregate forecast and active leaves for every method."""
    v = np.asarray(point,float)
    mismatch = v.sum()-total
    cov,var = covariance(past_errors,shrinkage)
    weights = cov@np.ones(len(v))
    denominator = weights.sum()
    if denominator <= 0:
        raise RuntimeError("MinT covariance is not positive on the sum direction")
    if abs(v.sum()) < 1e-12:
        raise ValueError("Top-down undefined for zero sum of base forecasts")
    return {"OLS":v-mismatch/len(v),
            "WLS":v-var*(mismatch/var.sum()),
            "MinT-shrink":v-weights*(mismatch/denominator),
            "Top-down":v*(total/v.sum())}


def summarize(raw):
    out = []
    for (reg,scenario,method,day),g in raw.groupby(
            ["regressor","scenario","method","day"],sort=True):
        e = np.abs(g.prediction.to_numpy()-g.truth.to_numpy())
        denominator = np.abs(g.truth.to_numpy())
        valid = denominator > 1e-12
        out.append(dict(regressor=reg,scenario=scenario,method=method,day=int(day),
                        mae=float(e.mean()),
                        mape_percent=float(np.mean(e[valid]/denominator[valid])*100)
                        if valid.any() else np.nan,
                        evaluated_nodes=len(g),mape_omitted_zeros=int((~valid).sum())))
    daily = pd.DataFrame(out)
    summary = daily.groupby(["regressor","scenario","method"]).agg(
        mae_mean=("mae","mean"),mae_std_days=("mae","std"),
        mape_mean_percent=("mape_percent","mean"),
        mape_std_days_percent=("mape_percent","std"),
        days=("day","count")).reset_index()
    return daily,summary


def run(config,output,*,data=None,forecasts_by_regressor=None,scenario="main"):
    c = validate_config(config)
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output must be empty: {output}")
    output.mkdir(parents=True,exist_ok=True)
    started = time.perf_counter()
    data = generate(c) if data is None else data
    data_arrays = {k:v for k,v in data.items() if isinstance(v,np.ndarray)}
    np.savez_compressed(output/"synthetic_inputs.npz",**data_arrays)
    (output/"config.json").write_text(json.dumps(c,indent=2)+"\n")
    rows,diagnostics,forecast_arrays = [],[],{}
    selected = set(map(int,data["selected"]))
    start,test_start,T = c["train_end"],c["periods"]-c["test_days"],c["periods"]
    bracket_counts = {}
    for reg in c["regressors"]:
        forecasts = (forecasts_by_regressor[reg] if forecasts_by_regressor is not None
                     else fit_forecasts(data,c,reg))
        bracket_counts[reg] = forecasts["quantile_brackets_expanded"]
        for name in ["point","lower","upper"]:
            if forecasts[name] is not None:
                forecast_arrays[reg+"_"+name] = forecasts[name]
        history = RollingCalibration(c["window"])
        errors = np.full((T-start,c["nodes"]),np.nan)
        for t in range(start,T):
            j = t-start
            active_ids = np.flatnonzero(data["active"][t])
            kind = ("pt" if reg == "LR" else "dq") if c["score_kind"] == "auto" else c["score_kind"]
            current = [Forecast(float(forecasts["point"][j,r]),kind,
                                None if reg == "LR" else float(forecasts["lower"][j,r]),
                                None if reg == "LR" else float(forecasts["upper"][j,r]))
                       for r in active_ids]
            histories = [history.history(int(r),t,c["short_history"]
                         if int(r) in selected else None) for r in active_ids]
            if t >= test_start:
                A = np.ones((1,len(active_ids)))
                total = float(data["aggregate"][t])
                begin = time.perf_counter()
                result = reconcile(current,histories,A,[total],epsilon=c["epsilon"],
                    aggregation=c["aggregation"],time_limit=c["solver_time_limit"],
                    secondary_tolerance=c["secondary_tolerance"],
                    tie_break=c["sum_tie_break"] if c["aggregation"] == "sum" else "global")
                solve_seconds = time.perf_counter()-begin
                past = errors[max(0,j-c["covariance_window"]):j][:,active_ids]
                predictions = baseline_predictions(
                    forecasts["point"][j,active_ids],total,past,c["covariance_shrinkage"])
                predictions["Proposed"] = result.values
                truth = data["truth"][t,active_ids]
                obs_p = np.array([float(centrality(h,f,y))
                                  for h,f,y in zip(histories,current,truth)])
                for method,pred in predictions.items():
                    residual = float(abs(pred.sum()-total))
                    if residual > 1e-6*max(1.,abs(total)):
                        raise RuntimeError(f"{method} broke immutable aggregate")
                    for k,r in enumerate(active_ids):
                        rows.append(dict(regressor=reg,scenario=scenario,day=t-test_start,
                            time=t,node=int(r),method=method,truth=float(truth[k]),
                            prediction=float(pred[k]),aggregate_forecast=total,
                            selected_node=int(r) in selected,
                            observed_centrality=float(obs_p[k]) if method == "Proposed" else None))
                detail = asdict(result); detail.pop("values")
                detail.update(regressor=reg,scenario=scenario,day=t-test_start,
                              solve_seconds=solve_seconds,
                              min_history=min(map(len,histories)),
                              max_history=max(map(len,histories)),
                              mean_history=float(np.mean(list(map(len,histories)))))
                diagnostics.append(detail)
                if (t-test_start+1)%10 == 0 or t == T-1:
                    print(f"{scenario}: {reg} {t-test_start+1}/{c['test_days']}",flush=True)
            # Outcome becomes available only AFTER today's predictions/calibration.
            for k,r in enumerate(active_ids):
                history.observe(int(r),t,data["truth"][t,r],current[k])
                errors[j,r] = data["truth"][t,r]-forecasts["point"][j,r]
    raw = pd.DataFrame(rows)
    raw.to_csv(output/"forecasts.csv",index=False,float_format="%.17g")
    daily,summary = summarize(raw)
    daily.to_csv(output/"daily_metrics.csv",index=False,float_format="%.17g")
    summary.to_csv(output/"summary.csv",index=False,float_format="%.17g")
    pd.DataFrame(diagnostics).to_csv(output/"solver_diagnostics.csv",index=False,float_format="%.17g")
    np.savez_compressed(output/"base_forecasts.npz",**forecast_arrays)
    # Record errors for the selected and remaining nodes.
    group_rows = []
    proposed = raw[raw.method == "Proposed"]
    for (reg,selected_flag),g in proposed.groupby(["regressor","selected_node"]):
        group_rows.append(dict(regressor=reg,selected_node=bool(selected_flag),
            observations=len(g),mae=float(np.mean(np.abs(g.prediction-g.truth)))))
    (output/"history_groups.json").write_text(json.dumps(group_rows,indent=2)+"\n")
    # Compatibility diagnostic uses matched selected nodes and observed active rows.
    drift_onset = c["test_days"]-c["drift_days"]
    ranges = [("pre_drift",0,drift_onset),("days_1_10",drift_onset,drift_onset+10),
              ("days_11_20",drift_onset+10,drift_onset+20),
              ("days_21_end",drift_onset+20,c["test_days"])]
    diagnostic = []
    for reg in c["regressors"]:
        g = proposed[(proposed.regressor == reg)&proposed.selected_node]
        for label,a,b in ranges:
            part = g[(g.day >= a)&(g.day < b)]
            diagnostic.append(dict(regressor=reg,period=label,observations=len(part),
                low_compatibility_rate=float((part.observed_centrality < .1).mean())
                if len(part) else None))
    (output/"compatibility_diagnostic.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
    source_digest,source_files = code_fingerprint()
    dependencies = {name:importlib.metadata.version(name) for name in [
        "numpy","scipy","pandas","scikit-learn","lightgbm","matplotlib"]}
    manifest = dict(schema_version=1,status="completed",profile=c["profile"],
        data_source="synthetic",
        scenario=scenario,elapsed_seconds=time.perf_counter()-started,
        python=platform.python_version(),platform=platform.system()+"-"+platform.machine(),
        dependencies=dependencies,
        thread_environment={name:os.environ.get(name,"unset") for name in [
            "OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]},
        input_array_sha256=scientific_digest(data_arrays),
        base_forecast_array_sha256=scientific_digest(forecast_arrays),
        code_sha256=source_digest,source_files_sha256=source_files,
        quantile_brackets_expanded=bracket_counts,
        max_constraint_residual=max(d["constraint_residual"] for d in diagnostics),
        output_sha256={p.name:sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return summary,manifest


def scenario_specs(analyses=("sensitivity",)):
    if not analyses or len(set(analyses)) != len(analyses) or set(analyses)-{"sensitivity","scores","aggregation"}:
        raise ValueError("choose sensitivity, scores, and/or aggregation analyses")
    scenarios = [("main",{})]
    if "sensitivity" in analyses:
        scenarios.extend([
            *[(f"bias_{b}",{"bias_level":float(b),"regressors":["LGBM"]}) for b in [1,2,3,4]],
            *[(f"window_{w}_factor_{f}",{"window":w,"drift_factor":f,"regressors":["LR"]})
              for w in [10,20,30,50,75,100] for f in [1.,1.1,1.2]],
            ("short_5",{"short_history":5,"regressors":["LR"]}),
            ("drift_control",{"window":30,"regressors":["LGBM"]}),
            ("drift_10pct",{"window":30,"drift_factor":1.1,"regressors":["LGBM"]})])
    if "scores" in analyses:
        for bias in [0.,1.]:
            for kind in ["magnitude","pt","qmag","unsigned_dq","dq"]:
                scenarios.append((f"score_{kind}_bias_{bias:g}",
                    {"bias_level":bias,"score_kind":kind,"regressors":["LGBM"]}))
    if "aggregation" in analyses:
        scenarios.append(("sum",{"aggregation":"sum","regressors":["LR"],
                                  "solver_time_limit":600.}))
    return scenarios


def suite(config,output,*,analyses=("sensitivity",)):
    """Run the main comparison and sensitivity scenarios with shared inputs."""
    c = validate_config(config)
    root = Path(output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError("suite output must be empty")
    root.mkdir(parents=True,exist_ok=True)
    data = generate(c)
    scenarios = scenario_specs(analyses)
    cache,receipts,tables = {},[],[]
    for name,changes in scenarios:
        cfg = {**c,**changes}
        forecasts = {}
        for reg in cfg["regressors"]:
            key = (reg,cfg["bias_level"],cfg["drift_factor"])
            if key not in cache:
                cache[key] = fit_forecasts(data,cfg,reg)
            forecasts[reg] = cache[key]
        table,receipt = run(cfg,root/name,data=data,
                            forecasts_by_regressor=forecasts,scenario=name)
        tables.append(table)
        receipts.append(dict(scenario=name,status=receipt["status"],analyses=list(analyses),
            code_sha256=receipt["code_sha256"],
            input_array_sha256=receipt["input_array_sha256"],
            base_forecast_array_sha256=receipt["base_forecast_array_sha256"],
            elapsed_seconds=receipt["elapsed_seconds"]))
        print(name,"completed",flush=True)
    pd.concat(tables,ignore_index=True).to_csv(root/"suite_summary.csv",index=False,float_format="%.17g")
    (root/"suite_manifest.json").write_text(json.dumps(receipts,indent=2)+"\n")
    return receipts


def verify_run(directory):
    """Check all saved evidence hashes and independently recompute metric tables."""
    root = Path(directory)
    manifest = json.loads((root/"manifest.json").read_text())
    if manifest.get("data_source") == "forecast_csv":
        return verify_analysis(directory)
    for name,expected in manifest["output_sha256"].items():
        if Path(name).name != name or sha256_file(root/name) != expected:
            raise ValueError(f"evidence hash mismatch: {name}")
    raw = pd.read_csv(root/"forecasts.csv",float_precision="round_trip")
    daily,summary = summarize(raw)
    for filename,actual in [("daily_metrics.csv",daily),("summary.csv",summary)]:
        saved = pd.read_csv(root/filename,float_precision="round_trip")
        pd.testing.assert_frame_equal(saved,actual,check_dtype=False,rtol=1e-12,atol=1e-9)
    with np.load(root/"synthetic_inputs.npz") as f:
        if scientific_digest({k:f[k] for k in f.files}) != manifest["input_array_sha256"]:
            raise ValueError("synthetic array digest mismatch")
    with np.load(root/"base_forecasts.npz") as f:
        if scientific_digest({k:f[k] for k in f.files}) != manifest["base_forecast_array_sha256"]:
            raise ValueError("base forecast array digest mismatch")
    group = raw.groupby(["regressor","day","method"])
    residual = group.prediction.sum()-group.aggregate_forecast.first()
    if residual.abs().max() > 1e-5:
        raise ValueError("saved forecasts are not coherent")
    return {"status":"verified","days":len(daily),"max_constraint_residual":float(residual.abs().max())}


def _time_values(values):
    if pd.api.types.is_numeric_dtype(values):
        times = np.asarray(values,float)
        if not np.isfinite(times).all():
            raise ValueError("time values must be finite")
        return times
    parsed = pd.to_datetime(values,errors="raise",utc=True)
    if parsed.isna().any():
        raise ValueError("missing dates")
    return parsed.astype("int64").to_numpy()/86400e9


def _paired_frame(frame):
    required = {"node","method","truth","prediction"}
    if not required.issubset(frame.columns):
        raise ValueError("missing forecast columns: "+str(required-set(frame.columns)))
    f = frame.copy()
    if "time" not in f:
        if "day" not in f:
            raise ValueError("forecasts need a time column")
        f["time"] = f["day"]
    for col,default in [("regressor","external"),("scenario","main"),("region","all")]:
        if col not in f:
            f[col] = default
    if "period" not in f:
        f["period"] = "all"
        if not pd.api.types.is_numeric_dtype(f.time):
            dates = pd.to_datetime(f.time,errors="raise")
            md = dates.dt.month*100+dates.dt.day
            f.loc[md.between(531,603)|md.between(615,618),"period"] = "promotion"
            f.loc[f.period == "all","period"] = "normal"
    cols = ["regressor","scenario","time","node","method","region","period"]
    if f[cols].isna().any().any():
        raise ValueError("missing forecast keys or labels")
    for col in ["node","method","regressor","scenario","region","period"]:
        f[col] = f[col].astype(str)
    if not np.isfinite(f[["truth","prediction"]].to_numpy(float)).all():
        raise ValueError("truth and prediction must be finite")
    keys = ["regressor","scenario","time","node","method"]
    if f.duplicated(keys).any():
        raise ValueError("duplicate forecast keys")
    _time_values(f.time)
    for _,g in f.groupby(["regressor","scenario"],sort=True):
        methods = sorted(g.method.unique())
        reference = g[g.method == methods[0]].set_index(["time","node"]).sort_index()
        for method in methods[1:]:
            part = g[g.method == method].set_index(["time","node"]).sort_index()
            if not part.index.equals(reference.index):
                raise ValueError("methods have unmatched dates or nodes")
            for col in ["truth","region","period"]:
                if not np.array_equal(part[col].to_numpy(),reference[col].to_numpy()):
                    raise ValueError("methods have inconsistent "+col)
        if g.groupby("time").period.nunique().max() > 1:
            raise ValueError("a date must have one period label")
    f["_time_order"] = _time_values(f.time)
    return f.sort_values(["regressor","scenario","_time_order","node","method"]).drop(columns="_time_order")


def paired_hac(differences,lags=None,confidence=.95):
    """Two-sided normal Newey--West test of a paired daily mean difference."""
    from scipy.stats import norm
    x = np.asarray(differences,float)
    n = len(x)
    if x.ndim != 1 or n < 2 or not np.isfinite(x).all():
        raise ValueError("HAC requires at least two finite paired daily differences")
    if lags is None:
        lags = min(n-1,int(np.floor(4*(n/100.)**(2/9))))
    if not isinstance(lags,(int,np.integer)) or not 0 <= lags < n:
        raise ValueError("HAC lags must be an integer between zero and days-1")
    if not 0 < confidence < 1:
        raise ValueError("invalid confidence level")
    mean = float(x.mean())
    residual = x-mean
    meat = float(residual@residual)
    for lag in range(1,lags+1):
        meat += 2*(1-lag/(lags+1))*float(residual[lag:]@residual[:-lag])
    variance = max(0.,meat/(n*n)*(n/(n-1)))
    se = float(np.sqrt(variance))
    statistic = mean/se if se else (0. if mean == 0 else float(np.copysign(np.inf,mean)))
    p = float(2*norm.sf(abs(statistic)))
    delta = float(norm.ppf((1+confidence)/2)*se)
    return dict(days=n,lags=int(lags),mean_difference=mean,standard_error=se,
                statistic=statistic,p_value=p,ci_lower=mean-delta,ci_upper=mean+delta,
                confidence=confidence,finite_sample_correction=True)


def analysis_tables(frame,*,baseline="Top-down",lags=None):
    """Paired daily, period, branch, tail-count, and significance summaries."""
    f = _paired_frame(frame)
    rows = []
    groups = ["regressor","scenario","method","time","period"]
    for key,g in f.groupby(groups,sort=True):
        error = np.abs(g.prediction.to_numpy()-g.truth.to_numpy())
        denominator = np.abs(g.truth.to_numpy())
        valid = denominator > 1e-12
        ape = error[valid]/denominator[valid]
        rows.append(dict(zip(groups,key),mae=float(error.mean()),
            mape_percent=float(ape.mean()*100) if len(ape) else np.nan,
            cr_percent=float((ape < .2).mean()*100) if len(ape) else np.nan,
            evaluated_nodes=len(g),percentage_omitted_zeros=int((~valid).sum())))
    daily = pd.DataFrame(rows)
    summary = daily.groupby(["regressor","scenario","method"]).agg(
        mae_mean=("mae","mean"),mae_std_days=("mae","std"),
        mape_mean_percent=("mape_percent","mean"),mape_std_days_percent=("mape_percent","std"),
        cr_mean_percent=("cr_percent","mean"),cr_std_days_percent=("cr_percent","std"),
        days=("time","count")).reset_index()
    periods = daily.groupby(["regressor","scenario","method","period"]).agg(
        mae_mean=("mae","mean"),mape_mean_percent=("mape_percent","mean"),
        cr_mean_percent=("cr_percent","mean"),days=("time","count")).reset_index()
    branches = []
    for key,g in f.groupby(["regressor","scenario","method","region","node"],sort=True):
        error = np.abs(g.prediction.to_numpy()-g.truth.to_numpy())
        denominator = np.abs(g.truth.to_numpy())
        valid = denominator > 1e-12
        branches.append(dict(zip(["regressor","scenario","method","region","node"],key),
            mae=float(error.mean()),wmape_percent=float(error.sum()/denominator.sum()*100)
            if denominator.sum() > 1e-12 else np.nan,
            mape_percent=float((error[valid]/denominator[valid]).mean()*100)
            if valid.any() else np.nan,observations=len(g)))
    counts = []
    bins = [(0.,0.,"0"),(0.,1.,"(0, 1]"),(1.,10.,"(1, 10]"),
            (10.,100.,"(10, 100]"),(100.,1000.,"(100, 1,000]"),
            (1000.,10000.,"(1,000, 10,000]"),(10000.,100000.,"(10,000, 100,000]"),
            (100000.,np.inf,"> 100,000")]
    for key,g in f.groupby(["regressor","scenario","method"],sort=True):
        error = np.abs(g.prediction.to_numpy()-g.truth.to_numpy())
        for a,b,label in bins:
            count = int((error == 0).sum()) if b == 0 else int(((error > a)&(error <= b)).sum())
            counts.append(dict(zip(["regressor","scenario","method"],key),
                               absolute_error_range=label,count=count))
    tests = []
    for key,g in daily.groupby(["regressor","scenario"],sort=True):
        methods = sorted(g.method.unique())
        if baseline not in methods:
            if len(methods) == 1:
                continue
            raise ValueError("paired-test baseline missing: "+baseline)
        days = g[["time"]].drop_duplicates().copy()
        order = np.argsort(_time_values(days.time))
        times = days.time.to_numpy()[order]
        numeric_times = _time_values(pd.Series(times))
        steps = np.diff(numeric_times)
        if len(steps) and (np.any(steps <= 0) or not np.allclose(steps,steps[0],rtol=0,atol=1e-9)):
            raise ValueError("HAC requires equally spaced dates without gaps")
        if len(times) < 2:
            continue
        for metric in ["mae","mape_percent","cr_percent"]:
            wide = g.pivot(index="time",columns="method",values=metric).reindex(times)
            if not np.isfinite(wide.to_numpy(float)).all():
                raise ValueError("paired daily metrics contain undefined percentages")
            for method in methods:
                if method == baseline:
                    continue
                test = paired_hac(wide[method].to_numpy()-wide[baseline].to_numpy(),lags)
                tests.append(dict(zip(["regressor","scenario"],key),method=method,
                                  baseline=baseline,metric=metric,**test))
    return f,{"daily_metrics.csv":daily,"summary.csv":summary,
              "period_metrics.csv":periods,"branch_metrics.csv":pd.DataFrame(branches),
              "error_distribution.csv":pd.DataFrame(counts),
              "paired_tests.csv":pd.DataFrame(tests,columns=[
                  "regressor","scenario","method","baseline","metric","days","lags",
                  "mean_difference","standard_error","statistic","p_value","ci_lower",
                  "ci_upper","confidence","finite_sample_correction"])}


def _analysis_plots(frame,tables,output,baseline):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for index,(key,g) in enumerate(frame.groupby(["regressor","scenario"],sort=True)):
        daily = tables["daily_metrics.csv"]
        daily = daily[(daily.regressor == key[0])&(daily.scenario == key[1])]
        fig,axes = plt.subplots(1,3,figsize=(12,3))
        for ax,metric in zip(axes,["mae","mape_percent","cr_percent"]):
            for method,part in daily.groupby("method",sort=True):
                order = np.argsort(_time_values(part.time))
                ax.plot(np.arange(len(part)),part[metric].to_numpy()[order],label=method)
            ax.set(xlabel="Test day",ylabel=metric)
        axes[-1].legend(fontsize=7)
        fig.tight_layout();fig.savefig(output/f"daily_metrics_{index}.png",dpi=180);plt.close(fig)
        nodes = sorted(g.node.unique())[:4]
        fig,axes = plt.subplots(len(nodes),1,figsize=(8,2.3*len(nodes)),squeeze=False)
        for ax,node in zip(axes[:,0],nodes):
            part = g[g.node == node]
            observed = part.drop_duplicates("time")
            order = np.argsort(_time_values(observed.time))
            ax.plot(np.arange(len(observed)),observed.truth.to_numpy()[order],label="Observed",color="black")
            for method,series in part.groupby("method",sort=True):
                order = np.argsort(_time_values(series.time))
                ax.plot(np.arange(len(series)),series.prediction.to_numpy()[order],label=method)
            ax.set(title=str(node),xlabel="Test day",ylabel="Quantity")
        axes[0,0].legend(fontsize=7);fig.tight_layout()
        fig.savefig(output/f"branch_forecasts_{index}.png",dpi=180);plt.close(fig)
        branches = tables["branch_metrics.csv"]
        branches = branches[(branches.regressor == key[0])&(branches.scenario == key[1])]
        wide = branches.pivot(index=["region","node"],columns="method",values="wmape_percent")
        if baseline in wide and len(wide.columns) > 1:
            fig,ax = plt.subplots(figsize=(4,4))
            for method in wide.columns:
                if method != baseline:
                    ax.scatter(wide[baseline],wide[method],label=method,s=9)
            finite = wide.to_numpy()[np.isfinite(wide.to_numpy())]
            end = max(1.,float(finite.max())) if len(finite) else 1.
            ax.plot([0,end],[0,end],color="grey",linewidth=1)
            ax.set(xlabel=baseline+" WMAPE (%)",ylabel="WMAPE (%)")
            ax.legend(fontsize=7);fig.tight_layout()
            fig.savefig(output/f"branch_wmape_{index}.png",dpi=180);plt.close(fig)


def _save_analysis(frame,output,*,baseline="Top-down",lags=None,plots=True):
    f,tables = analysis_tables(frame,baseline=baseline,lags=lags)
    f.to_csv(output/"forecasts.csv",index=False,float_format="%.17g")
    for name,table in tables.items():
        table.to_csv(output/name,index=False,float_format="%.17g")
    if plots:
        _analysis_plots(f,tables,output,baseline)
    return tables


def analyze(forecasts,output,*,baseline="Top-down",lags=None,plots=True):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("analysis output must be empty")
    frame = pd.read_csv(forecasts,dtype={"node":str},float_precision="round_trip",
                        keep_default_na=False,na_values=[""])
    output.mkdir(parents=True,exist_ok=True)
    tables = _save_analysis(frame,output,baseline=baseline,lags=lags,plots=plots)
    manifest = dict(schema_version=1,status="completed",data_source="forecast_csv",
        baseline=baseline,hac_lags=lags,source_sha256=sha256_file(forecasts),
        output_sha256={p.name:sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return tables["summary.csv"]


def verify_analysis(directory):
    root = Path(directory)
    manifest = json.loads((root/"manifest.json").read_text())
    for name,expected in manifest["output_sha256"].items():
        if Path(name).name != name or sha256_file(root/name) != expected:
            raise ValueError("analysis hash mismatch: "+name)
    frame = pd.read_csv(root/"forecasts.csv",dtype={"node":str},float_precision="round_trip",
                        keep_default_na=False,na_values=[""])
    _,tables = analysis_tables(frame,baseline=manifest["baseline"],lags=manifest["hac_lags"])
    for name,actual in tables.items():
        saved = pd.read_csv(root/name,dtype={"node":str},float_precision="round_trip",
                            keep_default_na=False,na_values=[""])
        pd.testing.assert_frame_equal(saved,actual,check_dtype=False,rtol=1e-12,atol=1e-9)
    return {"status":"verified","rows":len(frame),"tables":len(tables)}


def _booleans(values,name):
    mapped = values.astype(str).str.lower().map({"true":True,"false":False,"1":True,"0":False})
    if mapped.isna().any():
        raise ValueError(name+" must contain true/false or 1/0")
    return mapped.to_numpy(bool)


def run_forecasts(forecasts,output,*,start,window=100,epsilon=1e-6,
                  methods=("Proposed","OLS"),
                  covariance_window=100,shrinkage=.2,lags=None,plots=True):
    """Evaluate supplied base forecasts against the hierarchy at each origin.

    CSV rows describe active nodes: time,node,parent,point,truth. Roots have an
    empty parent; fixed=true preserves a node's point value. Optional lower,
    upper, evaluate, region, and period fields specify interfaces and summaries.
    """
    from .core import TreeHierarchy,reconcile_tree
    if not isinstance(window,int) or window <= 0 or covariance_window <= 0:
        raise ValueError("history windows must be positive")
    if not 0 <= shrinkage <= 1:
        raise ValueError("shrinkage must be in [0,1]")
    allowed = {"Proposed","OLS","WLS","MinT-shrink","Top-down"}
    if not methods or len(set(methods)) != len(methods) or set(methods)-allowed:
        raise ValueError("unknown or duplicate evaluation methods")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("evaluation output must be empty")
    raw = pd.read_csv(forecasts,dtype={"node":str,"parent":str},float_precision="round_trip",
                      keep_default_na=False,na_values=[""])
    required = {"time","node","parent","point","truth"}
    if not required.issubset(raw):
        raise ValueError("base forecasts need "+str(sorted(required)))
    if raw[["time","node"]].isna().any().any() or raw.duplicated(["time","node"]).any():
        raise ValueError("missing or duplicate node/time")
    if not np.isfinite(raw[["point","truth"]].to_numpy(float)).all():
        raise ValueError("point and truth must be finite")
    if "active" in raw:
        raw = raw.loc[_booleans(raw.active,"active")].copy()
    if raw.empty:
        raise ValueError("no active forecasts")
    raw["node"] = raw.node.astype(str)
    raw["parent"] = raw.parent.fillna("").astype(str)
    raw["_order"] = _time_values(raw.time)
    if pd.api.types.is_numeric_dtype(raw.time):
        start_value = float(start)
    else:
        start_value = _time_values(pd.Series([start]))[0]
    if not np.any(raw._order == start_value):
        raise ValueError("start must match an observed forecast origin")
    if not (raw._order < start_value).any():
        raise ValueError("supply calibration rows before start")
    output.mkdir(parents=True,exist_ok=True)
    history = RollingCalibration(window)
    errors = {}
    predictions,diagnostics = [],[]
    for order,group in raw.groupby("_order",sort=True):
        group = group.sort_values("node").reset_index(drop=True)
        ids = group.node.tolist()
        positions = {node:i for i,node in enumerate(ids)}
        if any(p and p not in positions for p in group.parent):
            raise ValueError("every active parent must have a current row")
        parents = [positions[p] if p else -1 for p in group.parent]
        fixed_flags = _booleans(group.fixed,"fixed") if "fixed" in group else np.zeros(len(group),bool)
        hierarchy = TreeHierarchy(np.asarray(parents,int),
            {i:float(group.point[i]) for i in np.flatnonzero(fixed_flags)})
        current = []
        for row in group.itertuples():
            lower,upper = getattr(row,"lower",np.nan),getattr(row,"upper",np.nan)
            if pd.isna(lower) != pd.isna(upper):
                raise ValueError("quantile forecasts require both lower and upper")
            current.append(Forecast(float(row.point),"pt" if pd.isna(lower) else "dq",
                None if pd.isna(lower) else float(lower),
                None if pd.isna(upper) else float(upper)))
        histories = [history.history(node,order) for node in ids]
        point = group.point.to_numpy(float)
        if order >= start_value:
            leaf = np.array([not child for child in hierarchy.children])
            evaluate = _booleans(group.evaluate,"evaluate") if "evaluate" in group else leaf
            if not evaluate.any():
                raise ValueError("no evaluation nodes at this origin")
            values = {}
            if "Proposed" in methods:
                begin = time.perf_counter()
                result = reconcile_tree(current,histories,hierarchy,epsilon=epsilon)
                values["Proposed"] = result.values
                detail = asdict(result);detail.pop("values")
                detail.update(time=group.time.iloc[0],solve_seconds=time.perf_counter()-begin,
                              active_nodes=len(ids))
                diagnostics.append(detail)
            if "OLS" in methods:
                values["OLS"] = hierarchy.project(point,np.full(len(ids),-np.inf),
                                                   np.full(len(ids),np.inf))
            weighted = set(methods)&{"WLS","MinT-shrink","Top-down"}
            if weighted:
                if any(hierarchy.parents[root] != -1 or root not in hierarchy.fixed
                       for root in hierarchy.roots) or any(
                           hierarchy.children[i] and hierarchy.parents[i] != -1
                           for i in range(len(ids))):
                    raise ValueError("WLS/MinT/Top-down evaluation requires fixed roots with leaf children")
                values.update({name:point.copy() for name in weighted})
                for root in hierarchy.roots:
                    ch = hierarchy.children[root]
                    if not ch:
                        continue
                    past_times = sorted(errors)[-covariance_window:]
                    past = np.array([[errors[t].get(ids[i],np.nan) for i in ch]
                                     for t in past_times],float).reshape(len(past_times),len(ch))
                    base = baseline_predictions(point[ch],point[root],past,shrinkage)
                    for name in weighted:
                        values[name][ch] = base[name]
            for method in methods:
                residual = hierarchy.residual(values[method])
                if residual > 1e-7*max(1.,float(np.max(np.abs(values[method])))):
                    raise RuntimeError(method+" failed current-hierarchy coherence")
                for i in np.flatnonzero(evaluate):
                    row = dict(time=group.time.iloc[0],node=ids[i],method=method,
                        truth=float(group.truth[i]),prediction=float(values[method][i]))
                    for field in ["region","period"]:
                        if field in group:
                            row[field] = str(group[field][i])
                    predictions.append(row)
        # The current outcomes enter histories only after all forecasts.
        errors[order] = {}
        for i,node in enumerate(ids):
            history.observe(node,order,float(group.truth[i]),current[i])
            errors[order][node] = float(group.truth[i]-point[i])
        for old in sorted(errors)[:-covariance_window]:
            del errors[old]
    frame = pd.DataFrame(predictions)
    baseline = "Top-down" if "Top-down" in methods else ("OLS" if "OLS" in methods else methods[0])
    tables = _save_analysis(frame,output,baseline=baseline,lags=lags,plots=plots)
    pd.DataFrame(diagnostics).to_csv(output/"solver_diagnostics.csv",index=False,float_format="%.17g")
    manifest = dict(schema_version=1,status="completed",data_source="forecast_csv",
        baseline=baseline,hac_lags=lags,source_sha256=sha256_file(forecasts),
        start=start,window=window,methods=list(methods),
        output_sha256={p.name:sha256_file(p) for p in sorted(output.iterdir()) if p.is_file()})
    (output/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return tables["summary.csv"],manifest


def plot_suite(directory,output):
    """Plot the comparisons and analyses present in an experiment suite."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    root,output = Path(directory),Path(output)
    output.mkdir(parents=True,exist_ok=True)
    table = pd.read_csv(root/"suite_summary.csv")
    proposed = table[table.method == "Proposed"]
    def save(fig,name):
        fig.tight_layout();fig.savefig(output/name,dpi=180);plt.close(fig)
    bias = table[table.scenario.str.match(r"bias_[1-4]$")].copy()
    if len(bias):
        bias["bias"] = bias.scenario.str.extract(r"bias_(\d+)").astype(int)
        normal = table[(table.scenario == "main")&(table.regressor == "LGBM")].copy()
        normal["bias"] = 0
        bias = pd.concat([normal,bias])
        fig,axes = plt.subplots(1,2,figsize=(9,3))
        for ax,metric in zip(axes,["mae_mean","mape_mean_percent"]):
            for method,g in bias.groupby("method",sort=True):
                g = g.sort_values("bias");ax.plot(g.bias,g[metric],marker="o",label=method)
            ax.set(xlabel="Bias level",ylabel=metric)
        axes[-1].legend(fontsize=7);save(fig,"forecast_bias.png")
    scores = proposed[proposed.scenario.str.startswith("score_")].copy()
    if len(scores):
        scores[["score","bias"]] = scores.scenario.str.extract(r"score_(.+)_bias_(\d+)")
        order = ["magnitude","pt","qmag","unsigned_dq","dq"]
        fig,axes = plt.subplots(1,2,figsize=(10,3))
        for ax,metric in zip(axes,["mae_mean","mape_mean_percent"]):
            for i,(bias,g) in enumerate(scores.groupby("bias",sort=True)):
                values = g.set_index("score").reindex(order)[metric]
                ax.bar(np.arange(5)+(i-.5)*.35,values,width=.35,label="Bias "+str(bias))
            ax.set(xticks=np.arange(5),xticklabels=order,ylabel=metric)
            ax.tick_params(axis="x",labelrotation=20)
        axes[-1].legend(fontsize=7);save(fig,"score_comparison.png")
    windows = proposed[proposed.scenario.str.startswith("window_")].copy()
    if len(windows):
        windows[["window","factor"]] = windows.scenario.str.extract(r"window_(\d+)_factor_(.+)")
        windows["window"] = windows.window.astype(int)
        fig,ax = plt.subplots(figsize=(5,3))
        for factor,g in windows.groupby("factor",sort=True):
            g=g.sort_values("window");ax.plot(g.window,g.mae_mean,marker="o",label=factor)
        ax.set(xlabel="Calibration observations",ylabel="MAE");ax.legend(title="Factor")
        save(fig,"calibration_history.png")
    if (root/"short_5"/"history_groups.json").is_file():
        rows = []
        for scenario in ["main","short_5"]:
            for row in json.loads((root/scenario/"history_groups.json").read_text()):
                if row["regressor"] == "LR":
                    rows.append({**row,"scenario":scenario})
        groups = pd.DataFrame(rows)
        fig,ax=plt.subplots(figsize=(5,3))
        for i,(scenario,g) in enumerate(groups.groupby("scenario",sort=True)):
            g=g.sort_values("selected_node")
            ax.bar(np.arange(len(g))+(i-.5)*.35,g.mae,width=.35,label=scenario)
        ax.set(xticks=[0,1],xticklabels=["Remaining nodes","Selected nodes"],ylabel="MAE")
        ax.legend();save(fig,"short_histories.png")
    if (root/"drift_control"/"compatibility_diagnostic.json").is_file():
        fig,ax=plt.subplots(figsize=(6,3))
        for scenario in ["drift_control","drift_10pct"]:
            g=pd.DataFrame(json.loads((root/scenario/"compatibility_diagnostic.json").read_text()))
            g=g[g.regressor == "LGBM"]
            ax.plot(g.period,g.low_compatibility_rate,marker="o",label=scenario)
        ax.set(ylabel="Proportion with compatibility below 0.1")
        ax.tick_params(axis="x",labelrotation=15);ax.legend();save(fig,"temporal_drift.png")
    if (root/"sum"/"solver_diagnostics.csv").is_file():
        a=proposed[(proposed.scenario == "main")&(proposed.regressor == "LR")].iloc[0]
        b=proposed[proposed.scenario == "sum"].iloc[0]
        times=[]
        for scenario in ["main","sum"]:
            diagnostic=pd.read_csv(root/scenario/"solver_diagnostics.csv")
            times.append(diagnostic[diagnostic.regressor == "LR"].solve_seconds.sum())
        fig,axes=plt.subplots(1,3,figsize=(10,3))
        for ax,values,label in zip(axes,[[a.mae_mean,b.mae_mean],
                [a.mape_mean_percent,b.mape_mean_percent],times],
                ["MAE","MAPE (%)","Total solve time (s)"]):
            ax.bar(["Max–min","Sum"],values);ax.set(ylabel=label)
        save(fig,"aggregation_comparison.png")
    return sorted(p.name for p in output.glob("*.png"))
