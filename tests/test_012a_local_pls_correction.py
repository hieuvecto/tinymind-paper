"""Synthetic tests for source-only index, tie breaking and paired inference."""
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace

import numpy as np
import pytest

E = run_path(str(Path(__file__).resolve().parents[1] / "experiments/012a_local_pls_correction.py"))


def test_index_stable_ties_and_source_only():
    ids = np.arange(100,120)[::-1]
    x = np.repeat([[1.,0.]],20,axis=0)
    y = np.repeat([[0.,1.]],20,axis=0)
    index = E["LocalIndex"].from_pairs(ids,x,y)
    ix = index.neighbors(np.array([[1.,0.]]))[0]
    np.testing.assert_array_equal(index.ids[ix], np.arange(100,116))
    np.testing.assert_array_equal(index.residuals[ix], np.repeat([[-1.,1.]],16,axis=0))
    model = SimpleNamespace(x_mean=np.zeros(2),x_projection=np.eye(2))
    gallery = np.eye(2)
    query = np.array([[1.,0.], [1.,1.]])
    correction = E["scorer"](model,gallery,index=index,residuals=index.residuals)
    expected = correction(query)
    np.testing.assert_array_equal(expected[1][0], [1,0])
    new_queries = np.vstack([query[0],[2.,1.],query[1]])
    np.testing.assert_array_equal(correction(new_queries)[2][[0,2]],expected[2])
    assert E["batch_check"](correction,query,expected)["ranking_mismatches"]==0
    np.testing.assert_array_equal(index.keys,x)
    base = E["scorer"](model,gallery)(query)
    np.testing.assert_array_equal(base[1][0],[0,1])


def test_shuffle_bijections_fixed_per_seed_and_distinct():
    permutations = [E["derangement"](60611,256,i) for i in range(10)]
    assert len({p.tobytes() for p in permutations})==10
    for i,p in enumerate(permutations):
        np.testing.assert_array_equal(np.sort(p), np.arange(256))
        assert np.all(p!=np.arange(256))
        np.testing.assert_array_equal(p,E["derangement"](60611,256,i))
    np.testing.assert_array_equal(E["derangement"](60611,800,0),E["derangement"](60613,800,0))


def test_nonfinite_and_cancelled_norm_fail():
    with pytest.raises(ValueError,match="norm"):
        E["unit"](np.array([[0.,0.]]))
    with pytest.raises(ValueError,match="norm"):
        E["unit"](np.array([[np.nan,.8]]))
    with pytest.raises(ValueError,match="unique"):
        E["LocalIndex"].from_pairs(np.ones(16),np.eye(16),np.eye(16))


@pytest.mark.parametrize(("delta","lo","hi","expected"),[
    (.02,.001,.04,"PASS"),(.02,0,.04,"INCONCLUSIVE"),
    (.01,-.01,.0199,"FAIL"),(.01,-.01,.02,"INCONCLUSIVE"),(np.nan,0,.03,"INVALID")
])
def test_decision_boundaries(delta,lo,hi,expected):
    assert E["A"]["decision"](delta,lo,hi)==expected


def test_paired_image_group_and_locality_requires_both_controls():
    groups={(m,s):np.full(200,hits) for m,hits in
            (("M4",2.),("disabled",2.),("local",3.),("global",2.),("deranged_mean",3.)) for s in E["SEEDS"]}
    r=E["inference"](groups)
    assert r["status"]=="PASS"
    assert r["primary"]["ci95"]==pytest.approx([.2,.2])
    assert not r["locality_attribution"]
    for s in E["SEEDS"]:
        groups["deranged_mean",s]=np.full(200,2.1)
    assert E["inference"](groups)["locality_attribution"]
