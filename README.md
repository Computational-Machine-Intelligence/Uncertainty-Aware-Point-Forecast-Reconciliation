# Uncertainty-Aware Point Forecast Reconciliation for Evolving Supply-Chain Hierarchies

Official implementation of the [KDD 2027 paper](https://openreview.net/forum?id=ewkOCFYK3C). The code implements the method described in the paper and differs from the version used in industrial deployment.

## Installation

Python 3.11 on Linux; CPU execution. Allow 2 GB RAM and 2 GB free disk space for installation and the complete experiments. LightGBM uses the OpenMP runtime, usually provided by libgomp1 or libgomp.

From the repository root:

    conda create -n forecast-reconciliation python=3.11 -y
    conda activate forecast-reconciliation
    python -m pip install -r requirements.txt

The dependency versions are pinned. Experiments run offline after installation.

## Quick start

    python run.py run --config configs/quickstart.json --output results/quickstart
    python run.py verify --run results/quickstart

The run prints a metric summary and saves predictions, metrics, and solver diagnostics. The verification command checks the metrics and hierarchical coherence. Use a new output directory for each run.

To run the tests and quickstart experiment together:

    python run.py check --output results/check

## Synthetic experiments

Use one thread per numerical library for repeatable CPU runs:

    export OPENBLAS_NUM_THREADS=1
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export NUMEXPR_NUM_THREADS=1

### Main comparison

Run the proposed method and baselines on synthetic data:

    python run.py run --config configs/simulation.json --output results/main
    python run.py verify --run results/main
    python run.py plot --run results/main --output results/main/daily_metrics.png

### Sensitivity and ablation analyses

Run the forecast-bias, calibration-history, temporal-drift, and score-construction analyses:

    python run.py suite --config configs/simulation.json --analyses sensitivity scores --output results/suite_fast
    python run.py verify --suite results/suite_fast --report results/suite_fast_validation.json
    python run.py plot --suite results/suite_fast --output results/figures_fast

To also compare max-min and sum aggregation:

    python run.py suite --config configs/simulation.json --analyses sensitivity scores aggregation --output results/suite
    python run.py verify --suite results/suite --report results/suite_validation.json
    python run.py plot --suite results/suite --output results/figures

The MILP-based sum comparison can take longer than the other analyses.

### Complete validation

Run the tests, repeated main experiments, all synthetic analyses, and result checks:

    python run.py check --full --output results/full

### Corresponding paper experiments

| Paper experiment | Output |
| --- | --- |
| Table 2(a) and Figure 2: synthetic main comparison | `results/main/summary.csv`, `results/main/daily_metrics.png` |
| Figure 4: base-forecast bias | `results/figures/forecast_bias.png`, `results/suite/bias_*/summary.csv` |
| Table 3: score construction | `results/suite/score_*/summary.csv` |
| Table 4 and Section 5.3: calibration history | `results/suite/window_*/summary.csv`, `results/suite/short_5/history_groups.json` |
| Table 5: temporal drift | `results/suite/drift_*/compatibility_diagnostic.json` |
| Section 5.3: max-min versus sum aggregation | `results/suite/sum/summary.csv`, `results/suite/sum/solver_diagnostics.csv` |

`MinT-shrink` is the MinT baseline with covariance shrinkage. The table lists outputs from the commands above; the shorter suite saves its analyses under `results/suite_fast`.

## Forecast evaluation

To evaluate supplied base forecasts under their current hierarchy:

    python run.py run --forecasts path/to/base_forecasts.csv --start 2023-05-25 --output results/evaluation
    python run.py verify --run results/evaluation

The CSV contains time, node, parent, point, and truth. Include calibration rows before the start date. Active nodes have one row per date; roots have an empty parent. Set fixed=true to preserve a node's point forecast. Optional lower/upper columns supply quantiles; evaluate selects evaluation nodes (leaves by default). Optional region and period columns group the analysis.

Use --methods Proposed OLS WLS MinT-shrink Top-down to compare all baselines on fixed-root, two-level hierarchies.

To compute paired daily Newey-West HAC tests and error-distribution summaries from saved predictions:

    python run.py analyze --forecasts results/quickstart/forecasts.csv --baseline OLS --output results/analysis

Prediction CSVs contain time, node, method, truth, and prediction, with matching observations across methods. Use --hac-lags to specify the lag length.

## Repository structure

    forecast_reconciliation/
        core.py          # Scores, calibration, and reconciliation
        simulation.py    # Synthetic data and base forecasters
        experiments.py   # Experiments and forecast evaluation
        validation.py    # Test and experiment workflows
        cli.py           # Unified command-line interface
    configs/             # Quickstart and simulation settings
    tests/               # Formula and workflow tests
    README.md
    LICENSE
    requirements.txt
    run.py

## Citation

```bibtex
@inproceedings{qu2027uncertainty,
  title     = {Uncertainty-Aware Point Forecast Reconciliation for Evolving Supply-Chain Hierarchies},
  author    = {Qu, Tianyi and Yin, Yujia and Li, Hongzong and Chan, Tsz Nam and Xing, Yiming and Chen, Yifan},
  booktitle = {Proceedings of the ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)},
  year      = {2027}
}
```

The code and documentation are licensed under [CC BY-NC 4.0](LICENSE). Dependencies retain their upstream licenses and notices, included in their installed distributions.
