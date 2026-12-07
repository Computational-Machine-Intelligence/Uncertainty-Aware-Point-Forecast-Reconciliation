"""Validation of source workflows, saved runs, and experiment suites."""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from .experiments import verify_run,scenario_specs


def validate_suite(root):
    root = Path(root)
    receipts = json.loads((root/"suite_manifest.json").read_text())
    analyses = receipts[0].get("analyses",["sensitivity"]) if receipts else []
    expected = {name for name,_ in scenario_specs(analyses)}
    if len(receipts) != len(expected) or {r["scenario"] for r in receipts} != expected:
        raise ValueError("suite scenarios do not match the requested analyses")
    if any(r.get("analyses",["sensitivity"]) != analyses for r in receipts):
        raise ValueError("inconsistent suite analysis groups")
    if len({r["input_array_sha256"] for r in receipts}) != 1:
        raise ValueError("scenarios changed synthetic inputs/activity/selected IDs")
    checks = []
    for receipt in receipts:
        result = verify_run(root/receipt["scenario"])
        checks.append({"scenario":receipt["scenario"],**result})
    report = {"status":"verified","scenarios":len(receipts),
        "all_run_hashes_metrics_and_coherence_verified":True,
        "identical_synthetic_inputs":True,
        "max_saved_constraint_residual":max(c["max_constraint_residual"] for c in checks)}
    if "sensitivity" in analyses:
        for factor in [1.,1.1,1.2]:
            matches = [r for r in receipts if r["scenario"].startswith("window_")
                       and r["scenario"].endswith(f"_factor_{factor}")]
            if len(matches) != 6 or len({r["base_forecast_array_sha256"] for r in matches}) != 1:
                raise ValueError("window variants did not retain identical base forecasts")
        frames = [pd.read_csv(root/name/"forecasts.csv",float_precision="round_trip")
                  for name in ["drift_control","drift_10pct"]]
        config = json.loads((root/"drift_control"/"config.json").read_text())
        onset = config["test_days"]-config["drift_days"]
        cols = ["regressor","day","node","method","truth","prediction",
                "aggregate_forecast","selected_node","observed_centrality"]
        before = [f[f.day < onset][cols].reset_index(drop=True) for f in frames]
        pd.testing.assert_frame_equal(before[0],before[1],check_exact=True)
        keys = ["regressor","day","node","method"]
        if not frames[0][keys].equals(frames[1][keys]):
            raise ValueError("drift diagnostics use different evaluation nodes/dates")
        with np.load(root/"main"/"base_forecasts.npz") as normal:
            with np.load(root/"short_5"/"base_forecasts.npz") as short:
                if not np.array_equal(normal["LR_point"],short["LR_point"]):
                    raise ValueError("short-history analysis changed base forecasts")
        report.update(window_forecasts_identical=True,short_history_forecasts_identical=True,
            matched_drift_rows=True,preshift_predictions_and_raw_centralities_identical=True,
            preshift_test_days=onset)
    if "scores" in analyses:
        for bias in [0,1]:
            matches = [r for r in receipts if r["scenario"].startswith("score_")
                       and r["scenario"].endswith(f"_bias_{bias}")]
            if len(matches) != 5 or len({r["base_forecast_array_sha256"] for r in matches}) != 1:
                raise ValueError("score ablations changed base forecasts")
        report["score_forecasts_identical"] = True
    for receipt in receipts:
        directory = root/receipt["scenario"]
        config = json.loads((directory/"config.json").read_text())
        diagnostics = pd.read_csv(directory/"solver_diagnostics.csv")
        if (diagnostics.constraint_residual > 1e-5).any():
            raise ValueError("solver residual exceeds tolerance")
        certified = diagnostics.backend.isin(["highs_interval_oa","highs_plateau_oa"])
        if certified.any():
            part = diagnostics[certified]
            if (part.secondary_gap > config["secondary_tolerance"]*
                    np.maximum(1.,part.squared_adjustment)+1e-6).any():
                raise ValueError("uncertified secondary objective")
        primary = diagnostics.backend.isin(["highs_interval_oa","highs_plateau_oa","highs_plateau_box"])
        if primary.any():
            part = diagnostics[primary]
            if (part.primary_upper_bound-part.primary_objective > max(config["epsilon"],1e-7)).any():
                raise ValueError("uncertified primary objective")
        selected_box = diagnostics.backend == "highs_plateau_box"
        if selected_box.any() and not (
                diagnostics.loc[selected_box,"secondary_scope"] == "selected_box").all():
            raise ValueError("SUM projection scope mismatch")
    if "aggregation" in analyses:
        with np.load(root/"main"/"base_forecasts.npz") as normal:
            with np.load(root/"sum"/"base_forecasts.npz") as summed:
                if not np.array_equal(normal["LR_point"],summed["LR_point"]):
                    raise ValueError("aggregation ablation changed base forecasts")
        report["aggregation_forecasts_identical"] = True
    print(json.dumps(report,indent=2))
    return report

def run_checks(root, output, *, full=False):
    """Execute the source checkout's tests and experiment workflows."""
    import hashlib
    import subprocess
    import sys
    import time
    from . import __version__

    root, output = Path(root).resolve(), Path(output).resolve()
    package = root / "forecast_reconciliation"
    if package != Path(__file__).resolve().parent or not (root / "run.py").is_file():
        raise ValueError("check requires this source directory")
    fingerprints = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                    for p in sorted(package.glob("*.py"))}
    expected = __version__
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "mode": "full" if full else "quick",
              "artifact_version": expected, "module_sha256": fingerprints,
              "data_source": "synthetic", "steps": []}
    env = os.environ.copy()
    for name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS"]:
        env[name] = "1"
    env["MPLBACKEND"] = "Agg"
    py = sys.executable
    cli = [py, "-s", str(root / "run.py")]
    tasks = [
        ("dependencies", [py, "-s", "-m", "pip", "check"]),
        ("tests", [py, "-s", "-m", "pytest", "-q", "tests"]),
        ("quickstart", cli + ["run", "--config", "configs/quickstart.json",
                         "--output", str(output / "quickstart")]),
        ("verify_quickstart", cli + ["verify", "--run", str(output / "quickstart")]),
    ]
    if full:
        for name in ["simulation", "simulation_repeat"]:
            tasks.extend([
                (name, cli + ["run", "--config", "configs/simulation.json",
                               "--output", str(output / name)]),
                ("verify_" + name, cli + ["verify", "--run", str(output / name)]),
            ])
        tasks.extend([
            ("compare", cli + ["compare", str(output / "simulation"),
                               str(output / "simulation_repeat")]),
            ("plot", cli + ["plot", "--run", str(output / "simulation"),
                            "--output", str(output / "daily_metrics.png")]),
            ("suite", cli + ["suite", "--config", "configs/simulation.json",
                             "--analyses","sensitivity","scores","aggregation",
                             "--output", str(output / "suite")]),
            ("validate_suite", cli + ["verify", "--suite", str(output / "suite")]),
            ("plot_suite",cli+["plot","--suite",str(output/"suite"),
                              "--output",str(output/"suite_figures")]),
            ("analyze",cli+["analyze","--forecasts",str(output/"simulation/forecasts.csv"),
                           "--output",str(output/"analysis")]),
            ("verify_analysis",cli+["verify","--run",str(output/"analysis")]),
            ("compare_suite_main", cli + ["compare", str(output / "simulation"),
                                          str(output / "suite/main")]),
        ])
    try:
        for name, command in tasks:
            start = time.perf_counter()
            with (output / (name + ".log")).open("w") as log:
                done = subprocess.run(command, cwd=root, env=env, stdout=log,
                                      stderr=subprocess.STDOUT, check=False)
            report["steps"].append({"name": name, "returncode": done.returncode,
                                    "elapsed_seconds": time.perf_counter() - start})
            if done.returncode:
                report["failed_step"] = name
                raise RuntimeError("step failed: " + name + "; inspect its log")
            print("PASS: " + name, flush=True)
        report["status"] = "verified"
    except (OSError, RuntimeError):
        report["status"] = "failed"
        report.setdefault("failed_step", name)
        raise
    finally:
        (output / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
