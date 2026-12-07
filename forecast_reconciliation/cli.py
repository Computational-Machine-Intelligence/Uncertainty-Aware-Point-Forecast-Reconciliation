"""Command-line experiments, validation, and plotting."""
import argparse
import json
from pathlib import Path
import sys


def main(argv=None):
    parser = argparse.ArgumentParser(description="Uncertainty-aware forecast reconciliation")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ["run", "suite"]:
        command = sub.add_parser(name)
        if name == "run":
            source = command.add_mutually_exclusive_group(required=True)
            source.add_argument("--config",type=Path)
            source.add_argument("--forecasts",type=Path)
            command.add_argument("--start")
            command.add_argument("--window",type=int,default=100)
            command.add_argument("--methods",nargs="+",
                choices=["Proposed","OLS","WLS","MinT-shrink","Top-down"],
                default=["Proposed","OLS"])
            command.add_argument("--hac-lags",type=int)
            command.add_argument("--no-plots",action="store_true")
        else:
            command.add_argument("--config",required=True,type=Path)
        command.add_argument("--output", required=True, type=Path)
    sub.choices["suite"].add_argument("--analyses",nargs="+",
        choices=["sensitivity","scores","aggregation"],default=["sensitivity"])
    command = sub.add_parser("analyze")
    command.add_argument("--forecasts",required=True,type=Path)
    command.add_argument("--output",required=True,type=Path)
    command.add_argument("--baseline",default="Top-down")
    command.add_argument("--hac-lags",type=int)
    command.add_argument("--no-plots",action="store_true")
    command = sub.add_parser("verify")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--run", type=Path)
    source.add_argument("--suite", type=Path)
    command.add_argument("--report", type=Path)
    command = sub.add_parser("compare")
    command.add_argument("first", type=Path)
    command.add_argument("second", type=Path)
    command = sub.add_parser("plot")
    source = command.add_mutually_exclusive_group(required=True)
    source.add_argument("--run",type=Path)
    source.add_argument("--suite",type=Path)
    command.add_argument("--output", required=True, type=Path)
    command = sub.add_parser("check")
    command.add_argument("--root", type=Path, default=Path.cwd())
    command.add_argument("--output", required=True, type=Path)
    command.add_argument("--full", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in {"run", "suite"}:
            from .experiments import run, suite
            config = json.loads(args.config.read_text()) if args.config is not None else None
            if args.command == "run":
                if args.forecasts is not None:
                    if args.start is None:
                        raise ValueError("--start is required with --forecasts")
                    from .experiments import run_forecasts
                    table,receipt = run_forecasts(args.forecasts,args.output,start=args.start,
                        window=args.window,methods=args.methods,lags=args.hac_lags,
                        plots=not args.no_plots)
                else:
                    table, receipt = run(config, args.output)
                print(table.to_string(index=False))
                print(json.dumps({k: receipt[k] for k in [
                    "status", "elapsed_seconds", "max_constraint_residual",
                    "input_array_sha256"] if k in receipt}, indent=2))
            else:
                receipts = suite(config, args.output,analyses=args.analyses)
                print(f"Completed {len(receipts)} scenarios")
        elif args.command == "analyze":
            from .experiments import analyze
            print(analyze(args.forecasts,args.output,baseline=args.baseline,
                          lags=args.hac_lags,plots=not args.no_plots).to_string(index=False))
        elif args.command == "verify":
            if args.suite is not None:
                from .validation import validate_suite
                report = validate_suite(args.suite)
            else:
                from .experiments import verify_run
                report = verify_run(args.run)
            if args.report is not None:
                args.report.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2))
        elif args.command == "compare":
            compare(args.first, args.second)
        elif args.command == "plot":
            if args.suite is not None:
                from .experiments import plot_suite
                print("\n".join(plot_suite(args.suite,args.output)))
            else:
                plot(args.run,args.output)
        elif args.command == "check":
            from .validation import run_checks
            report = run_checks(args.root, args.output, full=args.full)
            print(json.dumps(report, indent=2))
        return 0
    except (ValueError, RuntimeError, AssertionError, OSError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


def compare(first, second):
    """Compare repeated scientific outputs and their input identities."""
    first, second = Path(first), Path(second)
    a = json.loads((first / "manifest.json").read_text())
    b = json.loads((second / "manifest.json").read_text())
    for key in ["code_sha256", "input_array_sha256", "base_forecast_array_sha256"]:
        if a[key] != b[key]:
            raise ValueError(f"run provenance differs: {key}")
    for name in ["forecasts.csv", "daily_metrics.csv", "summary.csv",
                 "history_groups.json", "compatibility_diagnostic.json"]:
        if (first / name).read_bytes() != (second / name).read_bytes():
            raise ValueError(f"scientific output differs: {name}")
    print("PASS: identical scientific outputs")


def plot(directory, output):
    """Plot daily MAE and MAPE for each regressor."""
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    daily = pd.read_csv(Path(directory) / "daily_metrics.csv")
    regressors = sorted(daily.regressor.unique())
    fig, axes = plt.subplots(len(regressors), 2,
                             figsize=(10, 3 * len(regressors)), squeeze=False)
    for i, regressor in enumerate(regressors):
        for j, metric in enumerate(["mae", "mape_percent"]):
            ax = axes[i, j]
            for method, group in daily[daily.regressor == regressor].groupby("method"):
                ax.plot(group.day, group[metric], label=method, linewidth=1)
            ax.set(xlabel="Test day", ylabel="MAE" if j == 0 else "MAPE (%)",
                   title=regressor)
            ax.legend(fontsize=7)
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(output.name)


if __name__ == "__main__":
    raise SystemExit(main())
