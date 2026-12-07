"""Directional scoring, rolling calibration, and coherent point selection."""
from dataclasses import dataclass
from itertools import product
from math import prod,gcd,lcm
from time import monotonic
import numpy as np
from scipy.optimize import linprog, minimize


class UnsupportedScaleError(ValueError):
    """An exact reference problem exceeds its declared enumeration budget."""


@dataclass(frozen=True)
class Forecast:
    point: float
    kind: str = "pt"
    lower: float | None = None
    upper: float | None = None

    def __post_init__(self):
        if not np.isfinite(self.point):
            raise ValueError("point must be finite")
        if self.kind not in {"pt", "dq", "magnitude", "qmag", "unsigned_dq"}:
            raise ValueError("unknown score kind")
        if self.kind in {"dq", "qmag", "unsigned_dq"}:
            if self.lower is None or self.upper is None:
                raise ValueError("quantile outputs required")
            if not np.isfinite([self.lower, self.upper]).all():
                raise ValueError("quantiles must be finite")
            if not self.lower < self.point < self.upper:
                raise ValueError("require lower < point < upper")

    def score(self, y):
        y = np.asarray(y, dtype=float)
        if not np.isfinite(y).all():
            raise ValueError("candidate/outcome must be finite")
        e = y - self.point
        if self.kind == "pt":
            return e
        if self.kind == "magnitude":
            return e*e
        if self.kind == "qmag":
            width = self.upper-self.lower
            return np.maximum((self.lower-y)/width, (y-self.upper)/width)
        s = e/np.where(e >= 0, self.upper-self.point, self.point-self.lower)
        return np.abs(s) if self.kind == "unsigned_dq" else s

    def inverse_band(self, a, b):
        """Closed preimage of a score band, represented as an interval union."""
        if a > b:
            return []
        if self.kind in {"pt", "dq"}:
            def inv(s):
                if self.kind == "pt":
                    return self.point+s
                return self.point+s*(self.upper-self.point if s >= 0
                                     else self.point-self.lower)
            return [(inv(a),inv(b))]
        if self.kind == "magnitude":
            if b < 0:
                return []
            a,b = np.sqrt(max(0.,a)),np.sqrt(b)
            center,down,up = self.point,1.,1.
        elif self.kind == "qmag":
            if b < -.5:
                return []
            a,b = max(0.,a+.5),b+.5
            center = (self.lower+self.upper)/2
            down = up = self.upper-self.lower
        else:
            if b < 0:
                return []
            a,b = max(0.,a),b
            center = self.point
            down,up = self.point-self.lower,self.upper-self.point
        if a == 0:
            return [(center-b*down,center+b*up)]
        return [(center-b*down,center-a*down),(center+a*up,center+b*up)]


def _samples(history):
    s = np.asarray(history,dtype=float)
    if s.ndim != 1 or not np.isfinite(s).all():
        raise ValueError("history must be a finite one-dimensional score array")
    return np.sort(s)


def centrality(history, forecast, y):
    """Eq. (4) empirical centrality; an empty history has compatibility 1."""
    s = _samples(history)
    if not len(s):
        # Validate the candidate even for an uncalibrated node.
        forecast.score(y)
        return np.ones_like(np.asarray(y,dtype=float))
    f = np.searchsorted(s,forecast.score(y),side="right")/len(s)
    return 1-np.abs(2*f-1)


def level_set(history, forecast, beta):
    """Eq. 5; nonmonotone scores can produce disconnected unions."""
    if not np.isfinite(beta) or not 0 <= beta <= 1:
        raise ValueError("beta must be in [0,1]")
    s = _samples(history)
    if beta == 0 or not len(s):
        return [(-np.inf,np.inf)]
    u,counts = np.unique(s,return_counts=True)
    levels = 1-np.abs(2*np.cumsum(counts)/len(s)-1)
    indices = np.flatnonzero(levels[:-1] >= beta-1e-14)
    if not len(indices):
        return []
    return forecast.inverse_band(u[indices[0]],u[indices[-1]+1])


class RollingCalibration:
    """Keep the latest observed scores for each stable node identity."""
    def __init__(self, window=100):
        if not isinstance(window,int) or window <= 0:
            raise ValueError("window must be a positive integer")
        self.window,self.records,self.kinds = window,{},{}

    def observe(self,node,time,truth,forecast,*,active=True,observed=True):
        if not active or not observed:
            return
        if not np.isfinite(time):
            raise ValueError("time must be finite")
        records = self.records.setdefault(node,[])
        if records and time <= records[-1][0]:
            raise ValueError("observations must arrive in strictly increasing origin order")
        if node in self.kinds and self.kinds[node] != forecast.kind:
            raise ValueError("a node's score interface must remain fixed")
        score = float(forecast.score(truth))
        if not np.isfinite(score):
            raise ValueError("computed score must be finite")
        self.kinds[node] = forecast.kind
        records.append((time,score))
        del records[:-self.window]

    def history(self,node,origin,limit=None):
        records = self.records.get(node,[])
        if records and records[-1][0] >= origin:
            raise ValueError("calibration contains present/future information")
        if limit is not None and (not isinstance(limit,int) or limit <= 0):
            raise ValueError("history limit must be positive")
        n = self.window if limit is None else min(self.window,limit)
        return np.array([s for _,s in records[-n:]],dtype=float)


def _constraints(A,c,n):
    A,c = np.asarray(A,float),np.asarray(c,float)
    if A.ndim != 2 or A.shape[1] != n or c.shape != (A.shape[0],):
        raise ValueError("expected A shape (m,n), c shape (m,)")
    if not np.isfinite(A).all() or not np.isfinite(c).all():
        raise ValueError("constraints must be finite")
    return A,c


def _star(A):
    return A.shape[0] == 1 and np.array_equal(A[0],np.ones(A.shape[1]))


def feasible_box(lower,upper,A,c):
    lo,hi = np.asarray(lower,float),np.asarray(upper,float)
    if np.any(lo > hi):
        return False
    if _star(A):
        return bool(lo.sum() <= c[0] and hi.sum() >= c[0])
    r = linprog(np.zeros(len(lo)),A_eq=A if len(c) else None,
                b_eq=c if len(c) else None,bounds=list(zip(lo,hi)),method="highs")
    if r.status == 2:
        return False
    if not r.success:
        raise RuntimeError(f"LP feasibility did not terminate optimally: {r.message}")
    return True


def project_box(point,lower,upper,A,c):
    """Euclidean projection onto a box intersected with affine constraints."""
    v = np.asarray(point,float)
    lo,hi = np.asarray(lower,float),np.asarray(upper,float)
    if not feasible_box(lo,hi,A,c):
        raise ValueError("infeasible box/affine intersection")
    if _star(A):
        target = c[0]
        width = max(1.,float(np.max(np.abs(v))),abs(target)/len(v))
        left,right = -width,width
        for _ in range(1024):
            if np.clip(v+left,lo,hi).sum() <= target:
                break
            left *= 2
        else:
            raise RuntimeError("failed to bracket star projection")
        for _ in range(1024):
            if np.clip(v+right,lo,hi).sum() >= target:
                break
            right *= 2
        else:
            raise RuntimeError("failed to bracket star projection")
        for _ in range(100):
            mid = (left+right)/2
            if np.clip(v+mid,lo,hi).sum() < target:
                left = mid
            else:
                right = mid
        y = np.clip(v+(left+right)/2,lo,hi)
    elif not len(c):
        y = np.clip(v,lo,hi)
    else:
        scale = max(1.,float(np.max(np.abs(v))),float(np.max(np.abs(c))))
        l,u = (lo-v)/scale,(hi-v)/scale
        U,s,Vh = np.linalg.svd(A,full_matrices=False)
        rank = np.count_nonzero(s > max(A.shape)*np.finfo(float).eps*s[0]) if len(s) else 0
        d = (c-A@v)/scale
        if np.linalg.norm(d-U[:,:rank]@(U[:,:rank].T@d),ord=np.inf) > 1e-8:
            raise ValueError("inconsistent affine rows")
        B = Vh[:rank]
        rhs = (U[:,:rank].T@d)/s[:rank]
        init = linprog(np.zeros(len(v)),A_eq=B if rank else None,
                       b_eq=rhs if rank else None,bounds=list(zip(l,u)),method="highs")
        if not init.success:
            raise RuntimeError(f"scaled LP failed: {init.message}")
        eq = [] if not rank else [{"type":"eq","fun":lambda z:B@z-rhs,
                                  "jac":lambda z:B}]
        r = minimize(lambda z:.5*np.dot(z,z),init.x,jac=lambda z:z,
                     bounds=list(zip(l,u)),constraints=eq,method="SLSQP",
                     options={"ftol":1e-12,"maxiter":2000})
        if not r.success:
            raise RuntimeError(f"QP projection failed: {r.message}")
        y = v+scale*r.x
    residual = float(np.max(np.abs(A@y-c))) if len(c) else 0.
    tol = 1e-7*max(1.,float(np.max(np.abs(c))) if len(c) else 1.)
    if residual > tol or np.any(y < lo-1e-6) or np.any(y > hi+1e-6):
        raise RuntimeError("projection failed its primal residual check")
    return y


def _boxes(sets,max_combinations):
    count = prod(map(len,sets))
    if count > max_combinations:
        raise UnsupportedScaleError(f"exact union enumeration requires {count} boxes; budget={max_combinations}")
    for selected in product(*sets):
        a = np.asarray(selected,float)
        yield a[:,0],a[:,1]


@dataclass
class ReconciliationResult:
    values: np.ndarray
    beta: float
    beta_upper: float
    raw_min_centrality: float
    constraint_residual: float
    squared_adjustment: float
    backend: str
    status: str = "optimal_within_beta_tolerance"
    aggregation: str = "min"
    primary_objective: float | None = None
    primary_upper_bound: float | None = None
    secondary_lower_bound: float | None = None
    secondary_gap: float = 0.0
    secondary_scope: str = "global"


def reconcile(forecasts,histories,A,c,*,epsilon=1e-6,max_combinations=4096,
              aggregation="min",time_limit=120.,secondary_tolerance=1e-6,
              tie_break="global"):
    """Closed-level bisection and global Euclidean tie-break across all boxes."""
    if not forecasts or len(forecasts) != len(histories):
        raise ValueError("one history per nonempty forecast list required")
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must lie in (0,1)")
    if aggregation not in {"min","sum"}:
        raise ValueError("aggregation must be min or sum")
    if tie_break not in {"global","selected_box"} or (aggregation == "min" and tie_break != "global"):
        raise ValueError("selected_box tie-breaking is supported only for SUM")
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("time_limit must be positive")
    if not np.isfinite(secondary_tolerance) or secondary_tolerance <= 0:
        raise ValueError("secondary_tolerance must be positive")
    point = np.array([f.point for f in forecasts])
    A,c = _constraints(A,c,len(point))
    histories = [_samples(s) for s in histories]
    deadline = monotonic()+time_limit
    if aggregation == "sum":
        return _reconcile_sum(forecasts,histories,A,c,deadline,secondary_tolerance,tie_break)
    def sets(beta):
        return [level_set(s,f,beta) for s,f in zip(histories,forecasts)]
    def feasible(beta):
        bands = sets(beta)
        if _star(A) and prod(map(len,bands)) > max_combinations:
            cells = [[(a,b,0.) for a,b in node] for node in bands]
            return _feasible_intervals(cells,point,c[0],deadline) is not None
        return any(feasible_box(lo,hi,A,c)
                   for lo,hi in _boxes(bands,max_combinations))
    if not feasible(0):
        raise ValueError("current affine constraints are inconsistent")
    low,high = 0.,1.
    if feasible(1):
        low = high = 1.
    else:
        while high-low > epsilon:
            mid = (low+high)/2
            if feasible(mid):
                low = mid
            else:
                high = mid
    bands = sets(low)
    if _star(A) and prod(map(len,bands)) > max_combinations:
        cells = [[(a,b,0.) for a,b in node] for node in bands]
        chosen,_ = _feasible_intervals(cells,point,c[0],deadline)
        y,lower,gap = _project_intervals(cells,point,c[0],chosen,deadline,
                                       secondary_tolerance)
        return ReconciliationResult(y,low,high,
            float(min(centrality(h,f,v) for h,f,v in zip(histories,forecasts,y))),
            float(abs(y.sum()-c[0])),float(np.sum((y-point)**2)),
            "highs_interval_oa","epsilon_lexicographic","min",low,high,lower,gap)
    candidates = []
    for lo,hi in _boxes(bands,max_combinations):
        if feasible_box(lo,hi,A,c):
            y = project_box(point,lo,hi,A,c)
            candidates.append((float(np.sum((y-point)**2)),tuple(y),y))
    _,_,y = min(candidates,key=lambda item:(item[0],item[1]))
    return ReconciliationResult(y,low,high,
        float(min(centrality(s,f,z) for s,f,z in zip(histories,forecasts,y))),
        float(np.max(np.abs(A@y-c))) if len(c) else 0.,
        float(np.sum((y-point)**2)),
        "star_box_sum" if _star(A) else "highs_slsqp")


def _plateaus(history,forecast):
    """Closed plateaus of the upper-semicontinuous centrality extension."""
    s = _samples(history)
    if not len(s):
        return [(-np.inf,np.inf,1.)]
    u,counts = np.unique(s,return_counts=True)
    edges = np.r_[-np.inf,u,np.inf]
    levels = 1-np.abs(2*np.r_[0,np.cumsum(counts)]/len(s)-1)
    cells = []
    for a,b,p in zip(edges[:-1],edges[1:],levels):
        for lo,hi in forecast.inverse_band(a,b):
            cells.append((lo,hi,float(p)))
    return cells


def sum_reference(forecasts,histories,A,c,*,max_combinations=10000):
    """Enumerate closed plateau cells for the SUM-objective reference solver."""
    if not forecasts or len(forecasts) != len(histories):
        raise ValueError("one history per forecast required")
    point = np.array([f.point for f in forecasts])
    A,c = _constraints(A,c,len(point))
    cells = [_plateaus(s,f) for s,f in zip(histories,forecasts)]
    count = prod(map(len,cells))
    if count > max_combinations:
        raise UnsupportedScaleError(f"SUM needs {count} cells; budget={max_combinations}")
    best,distance,chosen = -np.inf,np.inf,None
    for selected in product(*cells):
        cell = np.asarray(selected)
        objective = float(cell[:,2].sum())
        if objective < best-1e-12:
            continue
        lo,hi = cell[:,0],cell[:,1]
        if not feasible_box(lo,hi,A,c):
            continue
        y = project_box(point,lo,hi,A,c)
        d = float(np.sum((y-point)**2))
        if objective > best+1e-12 or d < distance-1e-10 or (
                abs(d-distance) <= 1e-10 and tuple(y) < tuple(chosen)):
            best,distance,chosen = objective,d,y
    if chosen is None:
        raise ValueError("inconsistent affine constraints")
    return {"values":chosen,"objective":best,"squared_adjustment":distance,
            "cells_enumerated":count,"status":"exact_reference"}


def _milp(objective,integrality,lower,upper,matrix,lb,ub,deadline,*,relative_gap=0.):
    from scipy.optimize import Bounds,LinearConstraint,milp
    remaining = deadline-monotonic()
    if remaining <= 0:
        raise RuntimeError("interval optimization time limit reached")
    import warnings
    # SciPy forwards native HiGHS thread and integer-tolerance options.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore",message="Unrecognized options detected:.*",
                                category=RuntimeWarning)
        result = milp(np.asarray(objective,float),integrality=np.asarray(integrality),
            bounds=Bounds(lower,upper),constraints=LinearConstraint(matrix,lb,ub),
            options={"time_limit":remaining,"mip_rel_gap":relative_gap,"threads":1,
                     "mip_abs_gap":1e-9,"mip_feasibility_tolerance":1e-9})
    if result.status == 2:
        return None
    if not result.success or result.x is None:
        raise RuntimeError("interval optimization incomplete: "+result.message)
    return result


def _interval_rows(cells):
    offsets = np.r_[0,np.cumsum([len(node) for node in cells])]
    return offsets,np.asarray([cell for node in cells for cell in node],float)


def _selection(result,offsets,flat):
    chosen = []
    for a,b in zip(offsets[:-1],offsets[1:]):
        z = result.x[a:b]
        if abs(z.sum()-1) > 1e-6 or z.max() < 1-1e-6:
            raise RuntimeError("invalid integer interval selection")
        chosen.append(flat[a+int(np.argmax(z))])
    return np.asarray(chosen)


def _select_intervals(cells,point,target,deadline,*,maximize=False,objective_scale=1):
    """One interval per node; the sum must lie between summed endpoints."""
    from scipy.sparse import lil_matrix
    if any(not node for node in cells):
        return None
    offsets,flat = _interval_rows(cells)
    n,m = len(cells),len(flat)
    # For a fixed sum every feasible box has a witness inside [-cap,cap]:
    # choose finite interval endpoints as anchors and allocate the remaining
    # total along available directions. Their total absolute size bounds the
    # displacement needed by any one unbounded coordinate.
    magnitudes = [max(abs(p),max((abs(v) for cell in node for v in cell[:2]
                                 if np.isfinite(v)),default=0.))
                  for p,node in zip(point,cells)]
    cap = abs(target)+sum(magnitudes)+1.
    scale = max(1.,max(magnitudes),abs(target)/n)
    bounded = np.clip(flat[:,:2],-cap,cap)/scale
    matrix = lil_matrix((n+2,m))
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])):
        matrix[i,a:b] = 1
    matrix[n,:] = bounded[:,0]
    matrix[n+1,:] = bounded[:,1]
    levels = flat[:,2]*objective_scale
    if objective_scale != 1:
        if np.max(np.abs(levels-np.rint(levels))) > 1e-6:
            raise RuntimeError("CDF levels do not match the integer objective scale")
        levels = np.rint(levels)
    objective = -levels if maximize else np.zeros(m)
    result = _milp(objective,np.ones(m),np.zeros(m),np.ones(m),matrix.tocsc(),
                   np.r_[np.ones(n),-np.inf,target/scale],
                   np.r_[np.ones(n),target/scale,np.inf],deadline)
    if result is None:
        return None
    chosen = _selection(result,offsets,flat)
    if maximize and objective_scale != 1:
        integer_cost = float(-np.rint(chosen[:,2]*objective_scale).sum())
        lattice_gap = integer_cost-float(result.mip_dual_bound)
        # A dual bound within a quarter of one integer objective unit
        # certifies the integer optimum. Check BEFORE restoring score units.
        rounding = max(1e-7,64*abs(np.spacing(integer_cost)))
        if lattice_gap < -rounding or lattice_gap > .25:
            raise RuntimeError("SUM integer primary gap exceeds lattice precision")
        result.fun = integer_cost
        result.mip_dual_bound = integer_cost
    result.fun /= objective_scale
    result.mip_dual_bound /= objective_scale
    if chosen[:,0].sum() > target+1e-7*scale or chosen[:,1].sum() < target-1e-7*scale:
        raise RuntimeError("selected box violates the fixed total")
    if maximize and abs(float(result.fun-result.mip_dual_bound)) > 1e-7:
        raise RuntimeError("SUM primary objective gap exceeds tolerance")
    return chosen,result


def _project_intervals(cells,point,target,initial,deadline,tolerance,minimum=None,
                       primary_scale=None):
    """Global Euclidean projection over interval choices using quadratic cuts.

    Each MILP dual bound is a lower bound. Exact selected-box projections give
    feasible upper bounds. Both bounds refer to the same primary-level set.
    """
    from scipy.sparse import lil_matrix
    n = len(point)
    A = np.ones((1,n))
    best = project_box(point,initial[:,0],initial[:,1],A,[target])
    distance = float(np.sum((best-point)**2))
    if distance <= 1e-20:
        return best,distance,0.
    radius = np.sqrt(distance)+1e-9*max(1.,np.sqrt(distance))
    clipped = []
    maxima = np.array([max(p for _,_,p in node) for node in cells])
    for i,node in enumerate(cells):
        choices = [(max(a,point[i]-radius),min(b,point[i]+radius),p)
                   for a,b,p in node
                   if max(a,point[i]-radius) <= min(b,point[i]+radius)
                   and (minimum is None or p+maxima.sum()-maxima[i] >= minimum-1e-12)]
        if not choices:
            raise RuntimeError("empty radius-bounded interval set")
        clipped.append(choices)
    offsets,flat = _interval_rows(clipped)
    m = len(flat)
    scale = max(1.,radius/np.sqrt(n))
    lower = (flat[:,0]-np.repeat(point,np.diff(offsets)))/scale
    upper = (flat[:,1]-np.repeat(point,np.diff(offsets)))/scale
    delta = (target-point.sum())/scale
    # A fixed interval choice is a convex resource-allocation problem. For any
    # multiplier lambda, its quadratic value is at least
    # lambda*delta + sum_j min_{x in interval_j}(x*x-lambda*x).
    # These global dual cuts give an outer approximation with one epigraph
    # variable, while exact box projections certify the upper bound.
    base = lil_matrix((n+2+(minimum is not None),m+1))
    for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])):
        base[i,a:b] = 1
    base[n,:m] = lower
    base[n+1,:m] = upper
    lb = list(np.ones(n))+[-np.inf,delta]
    ub = list(np.ones(n))+[delta,np.inf]
    if minimum is not None:
        if primary_scale is not None:
            levels = flat[:,2]*primary_scale
            if np.max(np.abs(levels-np.rint(levels))) > 1e-6:
                raise RuntimeError("secondary CDF levels do not match their integer scale")
            base[-1,:m] = np.rint(levels)
            lb.append(float(np.ceil(minimum*primary_scale-1e-6)))
        else:
            base[-1,:m] = flat[:,2]
            lb.append(minimum)
        ub.append(np.inf)
    multipliers = [0.]
    bound = 0.
    for _ in range(256):
        from scipy.sparse import vstack
        tangent = lil_matrix((len(multipliers),m+1))
        rhs = []
        for j,multiplier in enumerate(multipliers):
            x = np.clip(multiplier/2,lower,upper)
            tangent[j,:m] = x*x-multiplier*x
            tangent[j,-1] = -1
            rhs.append(-multiplier*delta)
        result = _milp(np.r_[np.zeros(m),1.],np.r_[np.ones(m),0.],
            np.zeros(m+1),np.r_[np.ones(m),np.inf],
            vstack([base.tocsc(),tangent.tocsc()],format="csc"),
            np.r_[lb,np.full(len(multipliers),-np.inf)],np.r_[ub,rhs],deadline,
            relative_gap=tolerance/2)
        if result is None:
            raise RuntimeError("primary-level projection became infeasible")
        chosen = _selection(result,offsets,flat)
        if minimum is not None and chosen[:,2].sum() < minimum-1e-8:
            raise RuntimeError("projection lost primary objective")
        candidate = project_box(point,chosen[:,0],chosen[:,1],A,[target])
        candidate_distance = float(np.sum((candidate-point)**2))
        if candidate_distance < distance:
            best,distance = candidate,candidate_distance
        bound = max(bound,float(result.mip_dual_bound)*scale*scale)
        if bound > distance+1e-7*max(1.,distance):
            raise RuntimeError("projection lower bound exceeds feasible upper bound")
        gap = max(0.,distance-bound)
        if gap <= tolerance*max(1.,distance):
            return best,min(bound,distance),gap
        a = (chosen[:,0]-point)/scale
        b = (chosen[:,1]-point)/scale
        left,right = 2*float(a.min())-2,2*float(b.max())+2
        for _ in range(100):
            mid = (left+right)/2
            if np.clip(mid/2,a,b).sum() < delta:
                left = mid
            else:
                right = mid
        multiplier = (left+right)/2
        if any(abs(multiplier-old) <= 1e-12*max(1.,abs(multiplier))
               for old in multipliers):
            raise RuntimeError("projection dual cuts stalled above tolerance")
        multipliers.append(multiplier)
    raise RuntimeError("quadratic outer approximation iteration limit reached")


def _reconcile_sum(forecasts,histories,A,c,deadline,tolerance,tie_break):
    if not _star(A):
        raise ValueError("SUM experiments require one fixed total; use sum_reference for small affine problems")
    point = np.array([f.point for f in forecasts])
    cells = [_plateaus(h,f) for h,f in zip(histories,forecasts)]
    chosen,primary_upper = _sum_primary(forecasts,histories,cells,point,c[0],deadline)
    optimum = float(chosen[:,2].sum())
    minimum = optimum-1e-9
    if tie_break == "selected_box":
        original = []
        for node,selected in zip(cells,chosen):
            matches = [cell for cell in node if cell[2] == selected[2]
                       and cell[0] <= selected[0] and cell[1] >= selected[1]]
            if not matches:
                raise RuntimeError("selected primary box has no original plateau")
            original.append(matches[0])
        original = np.asarray(original)
        y = project_box(point,original[:,0],original[:,1],A,c)
        raw = [float(centrality(h,f,v)) for h,f,v in zip(histories,forecasts,y)]
        return ReconciliationResult(y,min(raw),min(raw),min(raw),
            float(abs(y.sum()-c[0])),float(np.sum((y-point)**2)),
            "highs_plateau_box","optimal_primary_selected_box","sum",
            optimum,primary_upper,None,0.,"selected_box")
    y,lower,gap = _project_intervals(cells,point,c[0],chosen,deadline,tolerance,minimum,
                                   _compatibility_scale(histories))
    raw = [float(centrality(h,f,v)) for h,f,v in zip(histories,forecasts,y)]
    return ReconciliationResult(y,min(raw),min(raw),min(raw),
        float(abs(y.sum()-c[0])),float(np.sum((y-point)**2)),
        "highs_plateau_oa","epsilon_lexicographic","sum",
        optimum,primary_upper,lower,gap)


class _Response:
    """Continuous piecewise-affine minimizer as a function of a multiplier."""
    def __init__(self,knots,slopes,intercepts):
        self.knots = np.asarray(knots,float)
        self.slopes = np.asarray(slopes,float)
        self.intercepts = np.asarray(intercepts,float)

    def __call__(self,value):
        i = np.searchsorted(self.knots,value,side="right")
        return self.slopes[i]*value+self.intercepts[i]

    def inverse(self,value):
        if not len(self.knots):
            if self.slopes[0] > 0:
                return (value-self.intercepts[0])/self.slopes[0]
            if abs(value-self.intercepts[0]) > 1e-7*max(1.,abs(value)):
                raise ValueError("value outside constant subtree range")
            return 0.
        ys = np.maximum.accumulate(self(self.knots))
        i = int(np.searchsorted(ys,value,side="left"))
        if i < len(ys) and abs(ys[i]-value) <= 1e-11*max(1.,abs(value)):
            return float(self.knots[i])
        if i == 0 and self.slopes[0] == 0:
            return float(self.knots[0])
        if i == len(ys) and self.slopes[-1] == 0:
            return float(self.knots[-1])
        if self.slopes[i] <= 0:
            raise RuntimeError("invalid inverse subtree response")
        return float((value-self.intercepts[i])/self.slopes[i])


def _sum_responses(responses):
    events = {}
    for response in responses:
        for knot,delta in zip(response.knots,np.diff(response.slopes)):
            events[knot] = events.get(knot,0.)+delta
    knots = np.array(sorted(k for k,v in events.items() if abs(v) > 1e-15))
    slopes = [sum(r.slopes[0] for r in responses)]
    intercepts = [sum(r.intercepts[0] for r in responses)]
    for k in knots:
        delta = events[k]
        slopes.append(max(0.,slopes[-1]+delta))
        intercepts.append(intercepts[-1]-delta*k)
    return _Response(knots,slopes,intercepts)


def _clip_response(response,lower,upper):
    if lower == upper:
        return _Response([], [0.], [lower])
    knots = list(response.knots)
    if np.isfinite(lower):
        knots.append(response.inverse(lower))
    if np.isfinite(upper):
        knots.append(response.inverse(upper))
    knots = np.unique(knots)
    if not len(knots):
        return response
    samples = np.r_[knots[0]-max(1.,abs(knots[0])),
                    (knots[:-1]+knots[1:])/2,
                    knots[-1]+max(1.,abs(knots[-1]))]
    slopes,intercepts = [],[]
    for x in samples:
        j = np.searchsorted(response.knots,x,side="right")
        value = response(x)
        if value <= lower:
            slopes.append(0.); intercepts.append(lower)
        elif value >= upper:
            slopes.append(0.); intercepts.append(upper)
        else:
            slopes.append(response.slopes[j]); intercepts.append(response.intercepts[j])
    return _Response(knots,slopes,intercepts)


class TreeHierarchy:
    """Current parent indices (-1 for roots), with optional fixed node values."""
    def __init__(self,parents,fixed=None):
        raw = np.asarray(parents)
        if raw.ndim != 1 or not len(raw) or not np.issubdtype(raw.dtype,np.integer):
            raise ValueError("parents must be a nonempty integer vector")
        self.parents = raw.astype(int)
        n = len(raw)
        if np.any(raw < -1) or np.any(raw >= n) or np.any(raw == np.arange(n)):
            raise ValueError("invalid parent index")
        self.children = [[] for _ in range(n)]
        self.roots = np.flatnonzero(raw == -1).tolist()
        for i,p in enumerate(raw):
            if p >= 0:
                self.children[p].append(i)
        self.order = []
        queue = self.roots.copy()
        while queue:
            i = queue.pop()
            self.order.append(i)
            queue.extend(self.children[i])
        if len(self.order) != n:
            raise ValueError("parent relation contains a cycle")
        self.fixed = {} if fixed is None else dict(fixed)
        for i,v in self.fixed.items():
            if not isinstance(i,(int,np.integer)) or not 0 <= i < n or not np.isfinite(v):
                raise ValueError("invalid fixed node value")

    def bounds(self,lower,upper):
        lo,hi = np.asarray(lower,float).copy(),np.asarray(upper,float).copy()
        n = len(self.parents)
        if lo.shape != (n,) or hi.shape != (n,) or np.isnan(lo).any() or np.isnan(hi).any():
            raise ValueError("invalid tree bounds")
        for i,v in self.fixed.items():
            lo[i],hi[i] = max(lo[i],v),min(hi[i],v)
        for i in reversed(self.order):
            ch = self.children[i]
            if ch:
                lo[i] = max(lo[i],lo[ch].sum())
                hi[i] = min(hi[i],hi[ch].sum())
            if lo[i] > hi[i]:
                return None
        return lo,hi

    def project(self,point,lower,upper):
        point = np.asarray(point,float)
        if point.shape != self.parents.shape or not np.isfinite(point).all():
            raise ValueError("invalid tree point vector")
        bounds = self.bounds(lower,upper)
        if bounds is None:
            raise ValueError("infeasible tree bounds")
        lo,hi = bounds
        responses,child_sums = {},{}
        for i in reversed(self.order):
            ch = self.children[i]
            if ch:
                q = _sum_responses([responses[j] for j in ch])
                child_sums[i] = q
                knots = q.knots+2*(q(q.knots)-point[i])
                denominator = 1+2*q.slopes
                response = _Response(knots,q.slopes/denominator,
                                     (q.intercepts+2*q.slopes*point[i])/denominator)
            else:
                response = _Response([], [.5], [point[i]])
            responses[i] = _clip_response(response,lo[i],hi[i])
        values = np.empty(len(point))
        for i in self.order:
            if self.parents[i] == -1:
                values[i] = responses[i](0.)
            ch = self.children[i]
            if ch:
                multiplier = child_sums[i].inverse(values[i])
                for j in ch:
                    values[j] = responses[j](multiplier)
        residual = self.residual(values)
        if residual > 1e-7*max(1.,float(np.max(np.abs(values)))) or (
                np.any(values < lo-1e-6) or np.any(values > hi+1e-6)):
            raise RuntimeError("tree projection failed its primal check")
        return values

    def residual(self,values):
        errors = [abs(values[i]-values[ch].sum())
                  for i,ch in enumerate(self.children) if ch]
        errors.extend(abs(values[i]-v) for i,v in self.fixed.items())
        return float(max(errors,default=0.))


def reconcile_tree(forecasts,histories,hierarchy,*,epsilon=1e-6):
    """Calibrate, bisect, and project using subtree response functions."""
    if not forecasts or len(forecasts) != len(histories) or len(forecasts) != len(hierarchy.parents):
        raise ValueError("one forecast and history per tree node required")
    if any(f.kind not in {"pt","dq"} for f in forecasts):
        raise ValueError("tree reconciliation requires directional scores")
    if not np.isfinite(epsilon) or not 0 < epsilon < 1:
        raise ValueError("epsilon must be in (0,1)")
    histories = [_samples(h) for h in histories]
    def bounds(beta):
        sets = [level_set(h,f,beta) for h,f in zip(histories,forecasts)]
        if any(not band for band in sets):
            return None
        return hierarchy.bounds([band[0][0] for band in sets],
                                [band[0][1] for band in sets])
    if bounds(0.) is None:
        raise ValueError("inconsistent fixed tree values")
    low,high = 0.,1.
    if bounds(1.) is not None:
        low = high = 1.
    else:
        while high-low > epsilon:
            mid = (low+high)/2
            if bounds(mid) is None:
                high = mid
            else:
                low = mid
    lo,hi = bounds(low)
    point = np.array([f.point for f in forecasts])
    y = hierarchy.project(point,lo,hi)
    return ReconciliationResult(y,low,high,
        float(min(centrality(h,f,v) for h,f,v in zip(histories,forecasts,y))),
        hierarchy.residual(y),float(np.sum((y-point)**2)),"tree_response")


def _fixed_sum_bands(cells,point,target,max_states=200000):
    """Minkowski interval propagation with a feasible-box backtrace."""
    states = [np.array([[0.,0.]])]
    for node in cells:
        if not node:
            return None
        previous = states[-1]
        pairs = np.array([(a+x,b+y) for a,b in previous for x,y,*_ in node])
        if len(pairs) > max_states:
            raise UnsupportedScaleError("interval-sum state budget exceeded")
        pairs = pairs[np.argsort(pairs[:,0],kind="stable")]
        ends = np.maximum.accumulate(pairs[:,1])
        starts = np.r_[0,np.flatnonzero(pairs[1:,0] > ends[:-1])+1]
        stops = np.r_[starts[1:]-1,len(pairs)-1]
        states.append(np.c_[pairs[starts,0],ends[stops]])
    if not np.any((states[-1][:,0] <= target)&(states[-1][:,1] >= target)):
        return None
    chosen = []
    remaining = float(target)
    for i in range(len(cells)-1,-1,-1):
        previous = states[i]
        found = False
        for cell in cells[i]:
            a,b = cell[:2]
            lo = np.maximum(previous[:,0],remaining-b)
            hi = np.minimum(previous[:,1],remaining-a)
            rounding = 64*np.finfo(float).eps*max(1.,abs(remaining))
            valid = np.flatnonzero(lo <= hi+rounding)
            if len(valid):
                j = valid[0]
                before = float((lo[j]+hi[j])/2) if np.isfinite([lo[j],hi[j]]).all() else float(
                    np.clip(np.sum(point[:i]),lo[j],hi[j]))
                chosen.append(cell)
                remaining = before
                found = True
                break
        if not found:
            raise UnsupportedScaleError("interval-sum backtrace needs MILP resolution")
    chosen = np.asarray(chosen[::-1],float)
    if chosen[:,0].sum() > target or chosen[:,1].sum() < target:
        raise UnsupportedScaleError("interval-sum endpoint rounding needs MILP resolution")
    return chosen


def _feasible_intervals(cells,point,target,deadline):
    try:
        chosen = _fixed_sum_bands(cells,point,target)
        return None if chosen is None else (chosen,None)
    except UnsupportedScaleError:
        return _select_intervals(cells,point,target,deadline)


def _sum_primary(forecasts,histories,cells,point,target,deadline):
    """Exact SUM presolve for closed empirical compatibility plateaus."""
    maxima = np.array([max(p for _,_,p in node) for node in cells])
    peaks = [[cell for cell in node if abs(cell[2]-maximum) < 1e-14]
             for node,maximum in zip(cells,maxima)]
    feasible = _feasible_intervals(peaks,point,target,deadline)
    if feasible is not None:
        return feasible[0],float(maxima.sum())
    a = np.array([min(cell[0] for cell in node) for node in peaks])
    b = np.array([max(cell[1] for cell in node) for node in peaks])
    anchors = np.array([min((float(np.clip(p,lo,hi)) for lo,hi,_ in node),
                             key=lambda v:abs(v-p)) for p,node in zip(point,peaks)])
    if np.isfinite(b).all() and target > b.sum():
        anchors = b.copy()
    elif np.isfinite(a).all() and target < a.sum():
        anchors = a.copy()
    # Keeping every other node at its peak and assigning the remaining total
    # to one node supplies a concrete feasible lower bound for SUM.
    lower_bound = 0.
    for i,node in enumerate(cells):
        value = target-(anchors.sum()-anchors[i])
        compatibility = max((p for lo,hi,p in node if lo <= value <= hi),default=0.)
        lower_bound = max(lower_bound,float(maxima.sum()-maxima[i]+compatibility))
    candidates = [[cell for cell in node
                   if cell[2]+maxima.sum()-maxima[i] >= lower_bound-1e-12]
                  for i,node in enumerate(cells)]
    directional = all(f.kind in {"pt","dq"} for f in forecasts)
    for node,maximum in zip(cells,maxima):
        ordered = sorted(node)
        levels = np.array([p for _,_,p in ordered])
        peak = np.flatnonzero(np.abs(levels-maximum) < 1e-14)
        directional &= (np.all(np.diff(levels[:peak[0]+1]) >= -1e-14) and
                        np.all(np.diff(levels[peak[-1]:]) <= 1e-14))
    if directional and np.isfinite(a).all() and np.isfinite(b).all():
        rounding = 128*np.finfo(float).eps*max(1.,abs(target),abs(a.sum()),abs(b.sum()))
        if target > b.sum():
            limits = [(a[i]-rounding,target-(a.sum()-a[i])+rounding) for i in range(len(cells))]
        elif target < a.sum():
            limits = [(target-(b.sum()-b[i])-rounding,b[i]+rounding) for i in range(len(cells))]
        else:
            limits = None
        if limits is not None:
            # For a single-peaked score an opposite-side excursion can be
            # shifted to the peak while offsetting it on the required side,
            # never reducing SUM. Thus this domain contains a primary optimum.
            # It is deliberately NOT reused by the Euclidean second stage.
            candidates = [[(max(lo,left),min(hi,right),p) for lo,hi,p in node
                           if max(lo,left) <= min(hi,right)]
                          for node,(left,right) in zip(candidates,limits)]
    scale = _compatibility_scale(histories) or 1
    chosen,result = _select_intervals(candidates,point,target,deadline,
                                      maximize=True,objective_scale=scale)
    return chosen,max(float(chosen[:,2].sum()),float(-result.mip_dual_bound))


def _compatibility_scale(histories):
    scale = 1
    for history in histories:
        n = len(history)
        if n:
            scale = lcm(scale,n//gcd(n,2))
            if scale > 100000000:
                return None
    return scale
