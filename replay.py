"""Run from repository root with assertions enabled."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
BASE = "revision-withheld"
P, F, I = "PASS", "FAIL", "INCONCLUSIVE"


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with open(path) as file:
        return list(csv.DictReader(file))


def label(row, i):
    key = next(row[k] for k in ('method','arm','depth','rate') if k in row)
    if i == '016b' and key != 'T':
        key += row['student_pairs']
    if i == '016c' and key != 'T':
        key += row['pairs']
    if 'mode' in row:
        key = row['mode']+'_'+key
    return key


def counts(i, n):
    prefix = 'results/'+i
    groups = defaultdict(dict)
    for r in rows(prefix+('_primary' if i=='015a' else '')+'_groups.csv'):
        j = int(next(r[k] for k in r if 'image' in k))
        values = r.items() if i=='018d' else [(label(r,i),r.get('hits',r.get('hits_at_1')))]
        for name,v in values:
            if name in ('draw','image','deranged') or r.get('pairs','256')!='256' and i=='012a':
                continue
            k = name,r.get('draw',r.get('seed'))
            assert j not in groups[k] and 0 <= float(v) <= 5 and (name=='deranged_mean' or float(v).is_integer()), (i,k,j)
            groups[k][j] = float(v)
    arrays = defaultdict(list)
    metrics = rows(prefix+'_metrics.csv')
    for (name,seed),g in sorted(groups.items()):
        assert set(g)==set(range(n))
        a = np.array([g[j] for j in range(n)])
        matches = [m for m in metrics if label(m,i)==name and m.get('draw',m.get('seed'))==seed
                   and (i not in ('012a','013a','015a') or (m['pairs'],m['dimension'])==('256','32'))]
        assert len(matches)==1 and abs(a.mean()/5-float(matches[0]['recall_at_1']))<1e-12,(i,name,seed)
        arrays[name].append(a)
    return {k:np.stack(v) for k,v in arrays.items()}


def verdict(good,bad):
    return P if good else F if bad else I


def quality(lo,hi,margin=-1,inclusive=False):
    return verdict(lo>=margin if inclusive else lo>margin,hi<margin)


def effect(a,b,idx):
    d = (a-b)*20
    x = d.mean(axis=0)
    return [x.mean(),*np.percentile(x[idx].mean(axis=1),[2.5,97.5])]


def timing(i,a,b,screen,out):
    data = rows(next(Path('results').glob(i+'*timings.csv')))
    def times(k,rd=None):
        return np.array([float(r['seconds']) for r in data if label(r,'')==k and
                         (rd is None or int(r['round'])==rd)])
    speed = np.median(times(b))/np.median(times(a))
    out['speed'] = speed
    limit = 1.4 if i=='018c' else 1.2
    size_ok = True
    if i.startswith('016'):
        cost = read('results/'+i+'_cost.json')
        workers = cost.get('workers',cost.get('image_workers'))
        size = {k:sum(v['deployment'].values()) for k,v in workers.items()}
        out['size_ratio'] = size[a]/size[b]
        limit = 5 if i=='016d' else 2
        size_ok = size[a]<=size[b]/4 if limit==5 else size[a]<size[b]
    if i in ('018c','018e','018f'):
        if i=='018c':
            images = list(dict.fromkeys(int(r['image']) for r in data))
            seed = 61804
            ref = screen['full_over'][a]['ci95']
        else:
            schedule = read('manifests/'+i+'_schedule.json')
            images = schedule['images']
            seed = 61854 if i=='018e' else 61864
            ref = screen['ci95_ratio']
            for rd,plan in enumerate(schedule['rounds'],1):
                assert [[j,d,r] for j,d,k in plan for r in (k,175-k)]==[[int(r[k]) for k in ('image','draw','rate')] for r in data if int(r['round'])==rd]
            out['rounds'] = [np.median(times(b,j))/np.median(times(a,j)) for j in range(1,6)]
            np.testing.assert_allclose(out['rounds'],[r['ratio'] for r in screen['rounds']],rtol=1e-12)
        ix = np.random.default_rng(seed).integers(60,size=(10000,60))
        def med(k):
            block = np.array([[float(r['seconds']) for r in data if label(r,'')==k and int(r['image'])==j] for j in images])
            return np.median(block[ix],axis=(1,2))
        out['speed_ci'] = np.percentile(med(b)/med(a),[2.5,97.5]).tolist()
        np.testing.assert_allclose(out['speed_ci'],ref,rtol=1e-12)
    out['cost_rule'] = f'>={limit}x'+(' and size <=25%' if limit==5 else ' and smaller' if limit==2 else '')
    return P if speed>=limit and size_ok else F


def audit(out):
    i,a,b = (out[k] for k in ('id','candidate','baseline'))
    s = read('results/'+i+'_screen.json')
    n = 1000 if i=='015b' or i>='017a' else 200
    g = counts(i,n)
    idx = np.random.default_rng(int(out['seed'])).integers(n,size=(5000 if i=='015a' else 10000,n))
    x,l,h = effect(g[a],g[b],idx)
    out['delta_lo_hi_pp'] = [x,l,h]
    out['rule'] = 'point >=2 and L>0 / U<2'
    decision = verdict(x>=2 and l>0,h<2)
    gates = {}
    if i<'016a':
        ref = s['primary']
    elif i.startswith('016'):
        if i=='016a':
            ref = s['contrasts']['S-T']
        elif i=='016b':
            ref = s['primary_contrast']
        elif i=='016c':
            ref = s['contrasts']['3200']['S_minus_S800']
        else:
            ref = s['contrasts']['Large_minus_Small']
        q = effect(g[a],g['T'],idx)
        out['vs_T_pp'] = q
        gates['quality'] = quality(*q[1:],-2,i<='016b')
        if i!='016c':
            gates['efficiency' if i<'016d' else 'cost'] = timing(i,'Large' if i=='016d' else 'S','T',s,out)
        if i=='016a':
            decision = gates['quality']
            out['rule'] = 'quality L>=-2 / U<-2'
    elif i=='017a':
        ref = s['Large-Small']
    elif i=='018d':
        ref = s['contrasts']['G_pixel']
        decision = verdict(h<0,l>0)
        out['rule'] = 'U<0 / L>0'
    else:
        ref = s if i>='018e' else s['versus_12']['9'] if i=='018a' else s['versus_100']['75'] if i=='018b' else s['adaptive_minus']['horizontal']
        out['rule'] = 'quality L>-1 / U<-1 and cost'
        if i=='018c':
            gates['benefit'] = verdict(l>0,h<=0)
            out['rule'] += ' and benefit L>0 / U<=0'
            b = 'full'
        out['quality_pp'] = effect(g[a],g[b],idx)
        gates['quality'] = quality(*out['quality_pp'][1:])
        gates['cost'] = timing(i,a,b,s,out)
        decision = verdict(set(gates.values())=={P},F in gates.values())
    expected = [ref['pp'],*ref['ci95_pp']] if 'pp' in ref else np.array([ref['delta'],*ref['ci95']])*100
    np.testing.assert_allclose([x,l,h],expected,atol=1e-10,rtol=0)
    reported = next(s[k] for k in ('status','overall','decision','primary','quality') if isinstance(s.get(k),str))
    assert reported==decision
    for k,v in gates.items():
        assert s.get(k,s.get('quality_vs_T'))==v
    out.update(reported=reported,replayed=decision,gates=gates)
    out['endpoint'] = 'paired text-to-image R@1, percentage points'
    out['gallery'] = ('008a' if n==200 else '017a' if '017a'<=i<='018d' else i)
    out['images'] = n
    out['arm_means_pct'] = {k:20*v.mean() for k,v in g.items()}
    out['secondary_rule'] = 'diagnostic only'
    if i in ('012a','013a','016a','016b'):
        controls = {'012a':['global','deranged_mean'],'013a':['shuffled_Z'],
                    '016a':['D','C','SHUFFLED'],'016b':['T_TEXT800','T_SHUFFLED800']}[i]
        field = {'012a':'locality_attribution','013a':'attribution_supported',
                 '016a':'image_targets_added_value','016b':'image_target_effect'}[i]
        diffs = {k:effect(g[a],g[k],idx) for k in controls}
        out['control_effects_pp'] = diffs
        supported = all(round(v[1],10)>0 for v in diffs.values())
        if i<'016a':
            supported = supported and decision==P
        out['secondary_rule'] = field+' requires all control L>0'+(' and primary PASS' if i<'016a' else '')
        out[field] = bool(supported)
        assert out[field]==s[field]
    if i in ('015a','015b'):
        shuffle = 'M6' if i=='015a' else 'shuffled_pls'
        chance = .501 if i=='015a' else .1
        out['secondary_rule'] = 'flag shuffle >= chance +2 pp or >= candidate'
        out['flag'] = bool(g[shuffle].mean()*20>=min(chance+2,g[a].mean()*20))
    if i.startswith('016'):
        out['teacher_rule'] = 'L>=-2 / U<-2' if i<='016b' else 'L>-2 / U<-2'
    if i=='018d':
        out['original_gap_pp'] = effect(g['original_horizontal'],g['original_vertical'],idx)
        out['secondary_rule'] = 'reversal requires original L>0 and pixel U<0'
        out['reversal'] = bool(out['original_gap_pp'][1]>0 and h<0)
        assert out['reversal']==s['reversal']


"""Run from export root with Python 3.12 and NumPy 2.3.5."""
import hashlib
import os


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    os.chdir(ROOT)
    # Anchor all payload entries independently of the manifest's self-referential runner entry.
    entries = []
    for path in sorted(ROOT.rglob("*"), key=lambda p: p.as_posix()):
        name = path.relative_to(ROOT).as_posix()
        if name.split("/")[0] == ".git":
            continue
        assert not path.is_symlink(), name
        if path.is_dir() or name == "SHA256SUMS":
            continue
        entries.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
    assert Path("SHA256SUMS").read_bytes() == "".join(entries).encode(), "Inventory or checksum mismatch"
    payload = "".join(line for line in entries if not line.endswith("  replay.py\n"))
    assert hashlib.sha256(payload.encode()).hexdigest() == "4a87ec1a5d32981e36c7f92a5eafb4b2906c0f4241e12501a6b827e9dc6f00db", "Unexpected payload"
    expected = {
        "012a": F, "013a": F, "015a": I, "015b": P, "016a": F, "016b": F,
        "016c": I, "016d": I, "017a": I, "018a": F, "018b": P, "018c": F,
        "018d": F, "018e": P,
    }
    claims = read("claims.json")
    assert [c["id"] for c in claims] == [*expected, "018f"]
    assert claims[-1]["reported"] == I and "replayed" not in claims[-1]
    for claim in claims[:-1]:
        actual = {k: claim[k] for k in ("id", "candidate", "baseline", "seed")}
        audit(actual)
        for field, value in actual.items():
            if isinstance(value, (float, list)):
                np.testing.assert_allclose(value, claim[field], atol=1e-10, rtol=0)
            else:
                assert value == claim[field], (claim["id"], field, value)
        assert actual["replayed"] == expected[actual["id"]]
        print(actual["id"], actual["replayed"], json.dumps(actual["delta_lo_hi_pp"]), actual["gates"])


    print("018f UNAVAILABLE for public numerical replay (historical INCONCLUSIVE, two observation tables withheld)")


if __name__ == "__main__":
    main()
