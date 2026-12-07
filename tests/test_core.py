import itertools
import numpy as np
import pytest
from numpy.testing import assert_allclose
from forecast_reconciliation import (Forecast,RollingCalibration,centrality,
    level_set,reconcile,sum_reference,UnsupportedScaleError)
from forecast_reconciliation.core import feasible_box,project_box


def test_direction_and_asymmetry():
    f = Forecast(10,"dq",8,14)
    assert_allclose(f.score([6,8,10,14,18]),[-2,-1,0,1,2])
    assert_allclose(Forecast(10).score([6,14]),[-4,4])
    assert_allclose(Forecast(10,"magnitude").score([6,14]),[16,16])
    assert_allclose(Forecast(10,"qmag",8,14).score([8,11,14]),[0,-.5,0])


@pytest.mark.parametrize("lo,hi",[(10,14),(8,10),(12,9),(np.nan,14)])
def test_invalid_quantiles_rejected(lo,hi):
    with pytest.raises(ValueError):
        Forecast(10,"dq",lo,hi)


def test_ecdf_ties_and_closure_not_raw_p():
    f = Forecast(0)
    history = [0,1,2,3]
    assert_allclose(centrality(history,f,[-1,0,.5,1,2,3,4]),[0,.5,.5,1,.5,0,0])
    assert level_set(history,f,1) == [(1,2)]
    # Endpoint 2 is restored by closure, although raw centrality is only .5.
    assert float(centrality(history,f,2)) == .5
    assert level_set([1,1,1],f,.01) == []
    assert level_set([1],f,0) == [(-np.inf,np.inf)]
    assert level_set([],f,1) == [(-np.inf,np.inf)]
    assert level_set([0,0,1,2],f,1) == [(0,1)]
    assert level_set([0,1,2],f,1) == []


@pytest.mark.parametrize("kind",["pt","dq","magnitude","unsigned_dq","qmag"])
def test_level_sets_match_dense_raw_membership_away_from_boundaries(kind):
    f = Forecast(.2,kind,-2,3)
    historical_y = np.array([-4.,-1.2,.1,.8,2.,5.])
    h = f.score(historical_y)
    grid = np.linspace(-10,10,4001)
    for beta in [.1,.5,.9]:
        sets = level_set(h,f,beta)
        inside = np.array([any(a <= x <= b for a,b in sets) for x in grid])
        raw = centrality(h,f,grid) >= beta-1e-14
        boundaries = [x for interval in sets for x in interval]
        away = np.ones(len(grid),bool)
        for x in boundaries:
            away &= np.abs(grid-x) > 1e-8
        # Exclude all ECDF jump preimages as well.
        for score in np.unique(h):
            for a,b in f.inverse_band(score,score):
                away &= (np.abs(grid-a)>1e-8)&(np.abs(grid-b)>1e-8)
        assert np.array_equal(inside[away],raw[away])


def test_unsigned_is_union_not_hull():
    f = Forecast(0,"unsigned_dq",-1,2)
    assert level_set([1,2,3,4],f,1) == [(-3,-2),(4,6)]
    assert level_set([1,2,3,4],f,.5) == [(-4,-1),(2,8)]


def test_observed_activity_window_and_time_safety():
    h = RollingCalibration(2)
    f = Forecast(10)
    h.observe("id",1,11,f)
    h.observe("id",2,999,f,active=False)
    h.observe("id",3,999,f,observed=False)
    h.observe("id",10,13,f)
    assert_allclose(h.history("id",11),[1,3])
    assert_allclose(h.history("id",11,1),[3])
    h.observe("id",11,15,f)
    assert_allclose(h.history("id",12),[3,5])
    assert len(h.history("new",12)) == 0
    with pytest.raises(ValueError,match="future"):
        h.history("id",11)
    with pytest.raises(ValueError,match="increasing"):
        h.observe("id",10,15,f)
    with pytest.raises(ValueError,match="interface"):
        h.observe("id",12,15,Forecast(10,"dq",5,20))


def _active_set_oracle(v,lo,hi,A,c):
    # Independent enumeration of lower/free/upper active constraints.
    candidates = []
    for status in itertools.product([-1,0,1],repeat=len(v)):
        fixed = np.array(status) != 0
        free = ~fixed
        y = np.zeros(len(v))
        y[fixed] = np.where(np.array(status)[fixed] < 0,lo[fixed],hi[fixed])
        rhs = c-A[:,fixed]@y[fixed]
        if free.any():
            B = A[:,free]
            y[free] = v[free]-B.T@np.linalg.pinv(B@B.T)@(B@v[free]-rhs)
        if (np.max(np.abs(A@y-c)) < 1e-7 and np.all(y >= lo-1e-7)
                and np.all(y <= hi+1e-7)):
            candidates.append(y)
    return min(candidates,key=lambda y:np.sum((y-v)**2))


def test_generic_qp_against_independent_active_set_oracle():
    rng = np.random.default_rng(18)
    for _ in range(12):
        v = rng.normal(size=4)*10
        lo = rng.uniform(-4,-1,4)
        hi = rng.uniform(1,5,4)
        A = np.array([[1.,-1,0,1],[0,1,1,0]])
        witness = rng.uniform(lo,hi)
        c = A@witness
        assert_allclose(project_box(v,lo,hi,A,c),
                        _active_set_oracle(v,lo,hi,A,c),atol=2e-6)


def test_star_matches_generic_backend_and_kkt():
    rng = np.random.default_rng(19)
    for _ in range(12):
        v = rng.normal(size=5)*10
        lo,hi = np.full(5,-5.),np.full(5,7.)
        total = float(rng.uniform(-15,25))
        star = project_box(v,lo,hi,np.ones((1,5)),[total])
        generic = project_box(v,lo,hi,np.full((1,5),2.),[2*total])
        assert_allclose(star,generic,atol=2e-6)
        free = (star > lo+1e-6)&(star < hi-1e-6)
        shift = (star-v)[free]
        if len(shift) > 1:
            assert np.ptp(shift) < 1e-7


def test_redundant_constraints_and_infeasibility():
    A = np.array([[1.,1],[2,2]])
    y = project_box([0,0],[-10,-10],[10,10],A,np.array([2.,4]))
    assert_allclose(y,[1,1])
    with pytest.raises(ValueError):
        reconcile([Forecast(0),Forecast(0)],[[],[]],A,[2,5])


def test_maxmin_known_solution_beta_zero_and_cold_start():
    r = reconcile([Forecast(0),Forecast(0)],[[0,1,2,3]]*2,
                  np.ones((1,2)),[4])
    assert r.beta == 1
    assert_allclose(r.values,[2,2])
    assert r.raw_min_centrality == .5
    r = reconcile([Forecast(0),Forecast(0)],[[1],[1]],
                  np.ones((1,2)),[6])
    assert r.beta == 0
    assert_allclose(r.values,[3,3])
    r = reconcile([Forecast(1),Forecast(3)],[[],[]],
                  np.ones((1,2)),[8])
    assert r.beta == 1
    assert_allclose(r.values,[3,5])


def test_parent_reassignment_mixed_interfaces_and_cold_node():
    f = [Forecast(1),Forecast(2,"dq",0,4),Forecast(4),Forecast(10)]
    h = [[-2,-1,0,1],[0,.1,.2,.3],[],[-2,-1,0,1]]
    A1 = np.array([[-1,-1,0,1],[0,0,1,0]],float)
    A2 = np.array([[-1,0,-1,1],[0,1,0,0]],float)
    for A,c in [(A1,[0,4]),(A2,[0,3])]:
        r = reconcile(f,h,A,c)
        assert_allclose(A@r.values,c,atol=1e-6)


def test_union_reference_global_tie_and_guard():
    f = [Forecast(0,"unsigned_dq",-1,1)]*2
    h = [[0,1,2,3]]*2
    r = reconcile(f,h,np.ones((1,2)),[0])
    assert r.beta == 1
    assert_allclose(np.sort(r.values),[-1,1])
    with pytest.raises(UnsupportedScaleError):
        reconcile(f*10,h*10,np.vstack([np.ones(20),np.zeros(20)]),[0,0],max_combinations=4)


def test_sum_tails_global_secondary_projection_and_guard():
    f,h = [Forecast(0)]*2,[[0,1,2,3]]*2
    result = sum_reference(f,h,np.ones((1,2)),[100])
    # At most one node can have positive compatibility at this total.
    assert result["objective"] == 1.
    assert_allclose(np.sort(result["values"]),[2,98],atol=1e-7)
    with pytest.raises(UnsupportedScaleError):
        sum_reference(f*10,h*10,np.ones((1,20)),[0],max_combinations=100)
    # Sum tie-break compares all globally optimal cells, not first MILP branch.
    result = sum_reference(f,h,np.ones((1,2)),[3])
    assert result["objective"] == 2.
    assert_allclose(result["values"],[1.5,1.5])


@pytest.mark.parametrize("kind",["pt","dq","magnitude","qmag","unsigned_dq"])
def test_sum_milp_secondary_matches_exhaustive_oracle(kind):
    rng = np.random.default_rng(614)
    for _ in range(5):
        forecasts = [Forecast(float(v),kind,float(v-2),float(v+3))
                     for v in rng.normal(size=3)]
        histories = [np.sort(rng.uniform(-1,2,4)) if kind in {"pt","dq"} else
                     np.sort(rng.uniform(0,2,4)) for _ in forecasts]
        target = float(rng.normal()*5)
        oracle = sum_reference(forecasts,histories,np.ones((1,3)),[target])
        result = reconcile(forecasts,histories,np.ones((1,3)),[target],aggregation="sum")
        assert_allclose(result.primary_objective,oracle["objective"],atol=1e-8)
        assert_allclose(result.squared_adjustment,oracle["squared_adjustment"],rtol=1e-6,atol=1e-6)
        assert result.secondary_lower_bound <= oracle["squared_adjustment"]+1e-6
        assert result.secondary_gap <= 1e-6*max(1.,result.squared_adjustment)


@pytest.mark.parametrize("kind",["magnitude","qmag","unsigned_dq"])
def test_interval_milp_projection_matches_exhaustive_oracle(kind):
    rng = np.random.default_rng(324)
    for _ in range(8):
        forecasts = [Forecast(float(v),kind,float(v-2),float(v+3))
                     for v in rng.normal(size=3)]
        histories = [np.sort(rng.uniform(0,2,4)) for _ in forecasts]
        target = float(rng.normal()*5)
        oracle = reconcile(forecasts,histories,np.ones((1,3)),[target])
        result = reconcile(forecasts,histories,np.ones((1,3)),[target],max_combinations=1)
        assert_allclose(result.beta,oracle.beta,atol=1e-6)
        assert_allclose(result.squared_adjustment,oracle.squared_adjustment,rtol=1e-6,atol=1e-6)
        assert_allclose(result.values.sum(),target,atol=1e-8)


def test_interval_propagation_matches_cartesian_feasibility():
    from forecast_reconciliation.core import _fixed_sum_bands
    from itertools import product
    rng = np.random.default_rng(82)
    for _ in range(50):
        cells = []
        for i in range(5):
            centers = np.sort(rng.normal(size=2)*4)
            cells.append([(v,v+.3,0.) for v in centers])
        target = float(rng.normal()*10)
        expected = any(sum(x[0] for x in choice) <= target <= sum(x[1] for x in choice)
                       for choice in product(*cells))
        actual = _fixed_sum_bands(cells,np.zeros(5),target)
        assert (actual is not None) == expected
    tails = [[(-np.inf,-2.,0.),(2.,np.inf,0.)]]*3
    assert _fixed_sum_bands(tails,np.zeros(3),-10000.) is not None


def test_tree_response_matches_affine_qp_with_fixed_and_infinite_bounds():
    from forecast_reconciliation import TreeHierarchy
    rng = np.random.default_rng(53)
    for trial in range(40):
        n = 12
        parents = np.r_[-1,[rng.integers(i) if rng.random() > .15 else -1
                           for i in range(1,n)]]
        tree = TreeHierarchy(parents)
        truth = rng.normal(size=n)
        for i in reversed(tree.order):
            if tree.children[i]:
                truth[i] = truth[tree.children[i]].sum()
        fixed = {tree.roots[0]:truth[tree.roots[0]]} if trial%2 else {}
        tree = TreeHierarchy(parents,fixed)
        lo,hi = truth-rng.uniform(.1,3,n),truth+rng.uniform(.1,3,n)
        if trial%3 == 0:
            lo[::3] = -np.inf;hi[1::3] = np.inf
        point = rng.normal(size=n)
        rows,c = [],[]
        for i,ch in enumerate(tree.children):
            if ch:
                row = np.zeros(n);row[i]=1;row[ch]=-1;rows.append(row);c.append(0.)
        for i,v in fixed.items():
            row = np.zeros(n);row[i]=1;rows.append(row);c.append(v)
        oracle = project_box(point,lo,hi,np.asarray(rows),c)
        actual = tree.project(point,lo,hi)
        assert_allclose(actual,oracle,atol=3e-5)


def test_tree_calibration_and_large_star():
    from forecast_reconciliation import TreeHierarchy,reconcile_tree
    tree = TreeHierarchy(np.array([-1,0,0]),{0:10.})
    forecasts = [Forecast(10),Forecast(3),Forecast(4,"dq",2,7)]
    histories = [[-2,-1,0,1,2]]*3
    result = reconcile_tree(forecasts,histories,tree)
    A = np.array([[1,-1,-1],[1,0,0]])
    oracle = reconcile(forecasts,histories,A,[0.,10.])
    assert_allclose(result.values,oracle.values,atol=1e-5)
    assert_allclose(result.beta,oracle.beta,atol=1e-6)
    n = 20001
    large = TreeHierarchy(np.r_[-1,np.zeros(n-1,dtype=int)],{0:20000.})
    projected = large.project(np.zeros(n),np.full(n,-np.inf),np.full(n,np.inf))
    assert_allclose(projected[1:],1.,atol=1e-9)
    with pytest.raises(ValueError,match="cycle"):
        TreeHierarchy(np.array([1,0]))
    assert tree.bounds([0,20,20],[10,30,30]) is None


@pytest.mark.parametrize("target",[-40.,3.,40.])
def test_sum_presolve_ties_variable_histories_and_cold_start(target):
    forecasts = [Forecast(0),Forecast(2,"dq",0,5),Forecast(-1)]
    histories = [np.array([0.,0.,1.,2.,3.]),np.array([-1.,0.,2.]),np.array([])]
    result = reconcile(forecasts,histories,np.ones((1,3)),[target],aggregation="sum")
    oracle = sum_reference(forecasts,histories,np.ones((1,3)),[target])
    assert_allclose(result.primary_objective,oracle["objective"],atol=1e-8)
    assert_allclose(result.squared_adjustment,oracle["squared_adjustment"],rtol=1e-6,atol=1e-6)
    # No empty histories: exercise both directions of the primary presolve.
    histories[2] = np.array([-2.,0.,0.,1.,4.,5.])
    result = reconcile(forecasts,histories,np.ones((1,3)),[target],aggregation="sum")
    oracle = sum_reference(forecasts,histories,np.ones((1,3)),[target])
    assert_allclose(result.primary_objective,oracle["objective"],atol=1e-8)
    assert_allclose(result.squared_adjustment,oracle["squared_adjustment"],rtol=1e-6,atol=1e-6)


def test_sum_secondary_searches_beyond_primary_selected_box(monkeypatch):
    import forecast_reconciliation.core as core
    # This optimal-primary box has a worse Euclidean projection (29 vs 25).
    monkeypatch.setattr(core,"_sum_primary",lambda *args:
                        (np.array([[1.,2.,1.],[14.,16.,.5]]),1.5))
    result = reconcile([Forecast(0),Forecast(10)],[[0,1,2,3],[0,2,4,6]],
                       np.ones((1,2)),[17.],aggregation="sum")
    assert_allclose(result.values,[3,14],atol=1e-6)
    assert_allclose(result.squared_adjustment,25.,atol=1e-6)


def test_sum_large_denominator_fallback_and_unbounded_tails():
    lengths = [97,101,103,107]
    histories = [np.linspace(0,1,n) for n in lengths]
    result = reconcile([Forecast(0)]*4,histories,np.ones((1,4)),[10000.],
                       aggregation="sum")
    peaks = np.array([(n-1)/n for n in lengths])
    # At this total one zero-compatibility unbounded tail is necessary.
    assert_allclose(result.primary_objective,peaks.sum()-peaks.min(),atol=1e-8)
    assert result.primary_upper_bound-result.primary_objective < 1e-7


@pytest.mark.parametrize("gap",[2.,-.1])
def test_integer_primary_gap_checked_before_rescaling(monkeypatch,gap):
    import forecast_reconciliation.core as core
    from types import SimpleNamespace
    from time import monotonic
    monkeypatch.setattr(core,"_milp",lambda *args,**kwargs:
                        SimpleNamespace(x=np.ones(2),fun=-100000000.,
                                        mip_dual_bound=-100000000.-gap))
    cells = [[(-1.,1.,.5)]]*2
    with pytest.raises(RuntimeError,match="lattice precision"):
        core._select_intervals(cells,np.zeros(2),0.,monotonic()+10,
                               maximize=True,objective_scale=100000000)


def test_source_sum_uses_selected_plateau_box(monkeypatch):
    import forecast_reconciliation.core as core
    # The source SUM baseline projects within the selected primary-optimal box.
    monkeypatch.setattr(core,"_sum_primary",lambda *args:
                        (np.array([[1.,2.,1.],[14.,16.,.5]]),1.5))
    result = reconcile([Forecast(0),Forecast(10)],[[0,1,2,3],[0,2,4,6]],
                       np.ones((1,2)),[17.],aggregation="sum",tie_break="selected_box")
    assert_allclose(result.values,[2.,15.])
    assert_allclose(result.squared_adjustment,29.)
    assert result.primary_objective == 1.5
    assert result.secondary_scope == "selected_box"
    assert result.secondary_lower_bound is None
    with pytest.raises(ValueError,match="only for SUM"):
        reconcile([Forecast(0)],[[0,1]],np.ones((1,1)),[1.],tie_break="selected_box")
