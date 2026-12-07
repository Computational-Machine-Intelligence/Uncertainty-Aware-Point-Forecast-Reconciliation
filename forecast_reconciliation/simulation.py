"""Latent-factor synthetic demand and point/quantile base forecasters."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMRegressor


DEFAULT = {
    "profile":"synthetic_v1", "seed":241, "nodes":128, "periods":300,
    "train_end":108, "test_days":92, "inactive_fraction":0.05,
    "window":100, "covariance_window":100, "epsilon":1e-6,
    "intercept":5000.0, "noise_mean_per_node":100.0,
    "noise_sd_per_node":100.0, "pair_noise_scale":200.0,
    "aggregate_noise_sd":20000.0, "arma_coefficient_bound":0.8,
    "arma_burnin":100, "lgbm_estimators":100, "quantile_gap":1e-3,
    "quantile_policy":"expand_to_bracket", "covariance_shrinkage":0.2,
    "regressors":["LR","LGBM"], "bias_level":0.0, "drift_factor":1.0,
    "drift_days":42, "affected_nodes":16, "short_history":None,
    "score_kind":"auto", "aggregation":"min", "solver_time_limit":120.,
    "secondary_tolerance":1e-6, "sum_tie_break":"selected_box",
}


def validate_config(config):
    unknown = set(config)-set(DEFAULT)
    if unknown:
        raise ValueError(f"unknown configuration keys: {sorted(unknown)}")
    c = {**DEFAULT,**config}
    if c["profile"] != "synthetic_v1":
        raise ValueError("only synthetic_v1 is supported")
    for name in ["seed","nodes","periods","train_end","test_days","window",
                 "covariance_window","arma_burnin","lgbm_estimators",
                 "drift_days","affected_nodes"]:
        if not isinstance(c[name],int) or c[name] < (0 if name in {"seed","affected_nodes"} else 1):
            raise ValueError(f"invalid integer configuration: {name}")
    if c["nodes"] < 2 or c["nodes"]%2:
        raise ValueError("nodes must be positive and even (paired latent factors)")
    if not 7 < c["train_end"] < c["periods"]-c["test_days"]:
        raise ValueError("need lag history, training, calibration and test periods")
    if not 0 <= c["inactive_fraction"] < 1:
        raise ValueError("inactive_fraction must be in [0,1)")
    if not 0 < c["arma_coefficient_bound"] < 1:
        raise ValueError("ARMA coefficient bound must be in (0,1)")
    if not 0 <= c["covariance_shrinkage"] <= 1:
        raise ValueError("covariance_shrinkage must be in [0,1]")
    if c["affected_nodes"] > c["nodes"] or c["drift_days"] > c["test_days"]:
        raise ValueError("affected nodes/drift days exceed experiment size")
    if not c["regressors"] or any(x not in {"LR","LGBM"} for x in c["regressors"]):
        raise ValueError("regressors must contain LR and/or LGBM")
    if len(set(c["regressors"])) != len(c["regressors"]):
        raise ValueError("duplicate regressors")
    if c["quantile_policy"] not in {"reject","expand_to_bracket"}:
        raise ValueError("unknown quantile_policy")
    if c["short_history"] is not None and (
            not isinstance(c["short_history"],int) or c["short_history"] <= 0):
        raise ValueError("short_history must be null or a positive integer")
    for name in ["intercept","noise_mean_per_node","noise_sd_per_node",
                 "pair_noise_scale","aggregate_noise_sd","quantile_gap",
                 "bias_level","drift_factor","epsilon"]:
        if not np.isfinite(c[name]):
            raise ValueError(f"non-finite configuration: {name}")
    if min(c["noise_sd_per_node"],c["pair_noise_scale"],c["aggregate_noise_sd"],c["bias_level"]) < 0:
        raise ValueError("noise scales and bias level must be nonnegative")
    if c["quantile_gap"] <= 0 or c["drift_factor"] <= 0 or not 0 < c["epsilon"] < 1:
        raise ValueError("invalid quantile gap, drift factor or epsilon")
    if c["score_kind"] not in {"auto","pt","dq","magnitude","qmag","unsigned_dq"}:
        raise ValueError("unknown score_kind")
    if c["aggregation"] not in {"min","sum"}:
        raise ValueError("aggregation must be min or sum")
    if c["score_kind"] in {"dq","qmag","unsigned_dq"} and "LR" in c["regressors"]:
        raise ValueError("quantile scores require LGBM forecasts")
    if c["sum_tie_break"] not in {"global","selected_box"}:
        raise ValueError("unknown SUM tie break")
    for key in ["solver_time_limit","secondary_tolerance"]:
        if not np.isfinite(c[key]) or c[key] <= 0:
            raise ValueError(key+" must be positive")
    return c


def generate(config):
    """Generate the latent-factor model described in Appendix B.1."""
    c = validate_config(config)
    rng = np.random.default_rng(c["seed"])
    R,T = c["nodes"],c["periods"]
    shape = (T,R)
    u1 = np.repeat(rng.binomial(1,.1,(T,1)),R,axis=1)
    u2 = np.repeat(rng.binomial(1,.1,(T,R//2)),2,axis=1)
    u3 = rng.normal(size=shape)
    u4 = rng.laplace(0,2,size=shape)
    bound = c["arma_coefficient_bound"]
    ar,ma = rng.uniform(-bound,bound,(2,R))
    innovations = rng.normal(size=(T+c["arma_burnin"]+1,R))
    arma = np.zeros_like(innovations)
    for t in range(1,len(arma)):
        arma[t] = ar*arma[t-1]+innovations[t]+ma*innovations[t-1]
    u5 = arma[-T:]
    u6 = np.repeat(np.sin(np.pi*np.arange(T)[:,None]/7),R,axis=1)
    b = rng.normal(3,1,(8,R))
    y = (c["intercept"]+b[0]*u1+b[1]*u2+(b[2]+b[3]*u2)*u3
         +(b[4]+u4)**3+u5+b[5]*u3*u6+b[6]*np.sin(u3+u4)
         +b[7]*np.exp(u6))
    node = np.arange(1,R+1)
    y += rng.normal(node*c["noise_mean_per_node"],
                    node*c["noise_sd_per_node"],size=shape)
    paired = rng.exponential(c["pair_noise_scale"],size=(T,R//2))
    y[:,0::2] += paired
    y[:,1::2] -= paired
    # Sample the active-node set independently of demand.
    active = np.ones(shape,dtype=bool)
    off = int(round(c["inactive_fraction"]*R))
    if off >= R:
        raise ValueError("rounding deactivates every node")
    for t in range(T):
        active[t,rng.choice(R,off,replace=False)] = False
    X = np.full((T,R,7),np.nan)
    X[7:,:,0] = u1[7:]*u2[7:]+rng.normal(0,np.sqrt(.5),(T-7,R))
    X[7:,:,1] = u2[7:]*u3[7:]+rng.normal(0,np.sqrt(.5),(T-7,R))
    X[7:,:,2] = u3[7:]
    X[7:,:,3] = u4[7:]+rng.normal(1,np.sqrt(.5),(T-7,R))
    X[7:,:,4] = u4[7:]+rng.exponential(1,(T-7,R))
    # Maintain latent demand for the lagged features during inactive periods.
    X[7:,:,5] = y[:-7]
    X[7:,:,6] = y[6:-1]
    aggregate = (y*active).sum(axis=1)+rng.normal(0,c["aggregate_noise_sd"],T)
    selected = np.sort(np.random.default_rng(c["seed"]+10001).choice(
        R,c["affected_nodes"],replace=False))
    return {"X":X,"truth":y,"active":active,"aggregate":aggregate,"selected":selected}


def fit_forecasts(data,config,regressor):
    c = validate_config(config)
    if regressor not in {"LR","LGBM"}:
        raise ValueError("unknown regressor")
    X,y,active = data["X"],data["truth"],data["active"]
    start,end = 7,c["train_end"]
    mask = active[start:end]
    train_x,train_y = X[start:end][mask],y[start:end][mask]
    test_x = X[end:].reshape(-1,7)
    if regressor == "LR":
        scaler = StandardScaler().fit(train_x)
        model = LinearRegression().fit(scaler.transform(train_x),train_y)
        point = model.predict(scaler.transform(test_x)).reshape(y[end:].shape)
        lower = upper = None
    else:
        common = dict(n_estimators=c["lgbm_estimators"],num_leaves=31,
                      learning_rate=.1,random_state=c["seed"],n_jobs=1,
                      deterministic=True,force_col_wise=True,verbosity=-1)
        models = [LGBMRegressor(objective="regression",**common),
                  LGBMRegressor(objective="quantile",alpha=.1,**common),
                  LGBMRegressor(objective="quantile",alpha=.9,**common)]
        outputs = [m.fit(train_x,train_y).predict(test_x).reshape(y[end:].shape)
                   for m in models]
        point,lower,upper = outputs
    # Common random numbers across b/factors: unchanged training and base models.
    rng = np.random.default_rng(c["seed"]+20001)
    b = c["bias_level"]
    point = point+rng.normal(100*b,100*b,point.shape)
    if lower is not None:
        lower = lower+rng.normal(100*b,100*b,lower.shape)
        upper = upper+rng.normal(100*b,100*b,upper.shape)
    onset = c["periods"]-c["drift_days"]-end
    selected = data["selected"]
    point[onset:,selected] *= c["drift_factor"]
    if lower is not None:
        lower[onset:,selected] *= c["drift_factor"]
        upper[onset:,selected] *= c["drift_factor"]
        invalid = (lower >= point)|(upper <= point)
        count = int(invalid.sum())
        if count and c["quantile_policy"] == "reject":
            raise ValueError(f"{count} quantile brackets invalid; choose an explicit policy")
        # Ensure the fitted quantiles bracket the point prediction.
        lower = np.minimum(lower,point-c["quantile_gap"])
        upper = np.maximum(upper,point+c["quantile_gap"])
    else:
        count = 0
    return {"point":point,"lower":lower,"upper":upper,
            "quantile_brackets_expanded":count,"regressor":regressor}
