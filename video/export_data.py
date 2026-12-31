"""Run 3PHUPFFM and write the numbers and maps that the video draws. Usage: export_data.py <hero|sweep|day|wall>"""
import json, sys, glob, time
from pathlib import Path
part = sys.argv[1]; REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO/'model'), str(REPO)]
import numpy as np, pandas as pd, torch
torch.set_num_threads(1)
from threephupffm.inference import predict, predict_samples, predict_settled
from threephupffm.model import ThreePhaseUPFFM
from threephupffm.physics import cci_solve, settle
from threephupffm.smartds import load_smartds, read_network
from threephupffm.corpus import split_of
OUT = Path(__file__).resolve().parent/'data'
CK = REPO/'model/checkpoints/3phupffm-v0.4.0rc2.pt'
HERO = REPO/'networks/examples/p3rhs0_1247--p3rdt999.pkl'
r4 = lambda a: np.round(np.asarray(a, float), 5).tolist()

def bus_vm(f, V, order):
    """per bus: |V| on phases 1..3 (nan if absent)"""
    b = f.buses; out = np.full((len(order), 3), np.nan); pos = {i: k for k, i in enumerate(order)}
    for i, ph, t in zip(b['bus_index'], b['bus_phase'], b['bus_terminal']):
        if t >= 0 and ph in (1, 2, 3) and i in pos: out[pos[i], ph-1] = abs(V[t])
    return out
lo = lambda a: np.where(np.isnan(a).all(1), np.nan, np.nanmin(np.where(np.isnan(a), 9, a), 1))
clean = lambda a: [None if not np.isfinite(x) else round(float(x), 5) for x in np.ravel(a)]

def geometry(net, f):
    b = f.buses; live = sorted({int(i) for i, t in zip(b['bus_index'], b['bus_terminal']) if t >= 0})
    g = net['bus_geo'].groupby(level=0)[net['bus_geo'].columns.tolist()].first()
    c = np.cos(np.radians(37.9)) * 111.32 if 'Longitude' in g.columns else 1
    P = {i: (g.loc[i].iloc[0], g.loc[i].iloc[1]) for i in live}
    return live, P, g.columns.tolist()

if part == 'hero':
    net = read_network(HERO); f = load_smartds(HERO); m, _ = ThreePhaseUPFFM.load(CK)
    live, P, _ = geometry(net, f); pos = {i: k for k, i in enumerate(live)}
    lon0, lat0 = np.mean([p[0] for p in P.values()]), np.mean([p[1] for p in P.values()])
    km = lambda q: [round((q[0]-lon0)*111.32*np.cos(np.radians(lat0)), 4), round((q[1]-lat0)*110.57, 4)]
    kv = net['bus'].vn_kv.groupby(level=0).first()
    lines = []
    for i, gl in net['line'].groupby(level=0):
        r = gl.iloc[0]
        if not r.in_service or r.from_bus not in pos or r.to_bus not in pos: continue
        co = net['line_geo'].loc[i].iloc[0].coords
        lines.append({'a': pos[r.from_bus], 'b': pos[r.to_bus], 'ph': sorted({int(x) for x in gl.from_phase if x in (1,2,3)}),
                      'mv': bool(kv[r.from_bus] > 1), 'p': [km(q) for q in co]})
    tr = []
    for i, gt in net['trafo1ph'].groupby(level=0):
        bs = [int(x) for x in gt.index.get_level_values('bus').unique() if int(x) in pos]
        if len(bs) == 2: tr.append({'a': pos[bs[0]], 'b': pos[bs[1]]})
    sg = net['asymmetric_sgen']; pv = sorted({pos[int(x)] for x in sg.bus if int(x) in pos})
    capb = sorted({pos[int(x)] for x in net['asymmetric_shunt'].bus if int(x) in pos})
    src = [pos[int(net['ext_grid_sequence'].bus.iloc[0])]] if int(net['ext_grid_sequence'].bus.iloc[0]) in pos else []
    p, s = f.baseline_powers, f.baseline_source
    o = predict(m, f, p, s); ex, it, ok, _ = cci_solve(f, f.base_voltage(s), p)
    err = np.abs(np.abs(o['V'])-np.abs(ex))[f.monitored]
    vm = bus_vm(f, o['V'], live)
    st = predict_settled(m, f, p, s); xs = settle(f, p, s)
    out = dict(name=f.name, terminals=f.n, buses=len(live), loads=int(f.inj_is_load.sum()), voltvar=len(f.ctl_a), xy=[km(P[i]) for i in live],
        mv=[bool(kv[i] > 1) for i in live], lines=lines, trafos=tr, pv=pv, caps=capb, src=src,
        regs=sorted({pos[int(r[1])] for r in f.reg_row}), vm=clean(vm), vmin=clean(lo(vm)), p=o['p_converge'], energized=int(np.isfinite(vm).sum()),
        mae=float(err.mean()), maxerr=float(err.max()), exact_ok=bool(ok), rng=[float(np.nanmin(vm)), float(np.nanmax(vm))],
        settled=dict(vmin=clean(lo(bus_vm(f, st['V'], live))), rng=[float(np.nanmin(bus_vm(f, st['V'], live))), float(np.nanmax(bus_vm(f, st['V'], live)))],
            tap0=f.saved_state.tap.tolist(), tap=st['state'].tap.tolist(), cap0=f.saved_state.cap.tolist(), cap=st['state'].cap.tolist(),
            xtap=xs.state.tap.tolist(), xcap=xs.state.cap.tolist(), passes=int(st['passes']), xpasses=int(xs.passes), holds=bool(st['settled']), handed=bool(st['exact']),
            mae=float(np.abs(np.abs(st['V'])-np.abs(xs.voltage))[f.monitored].mean())))
    json.dump(out, open(OUT/'hero.json', 'w'))
    print({k: v for k, v in out.items() if k not in ('xy','mv','lines','trafos','pv','caps','vm','vmin','settled','regs')}, len(lines), len(tr), 'pv', len(pv), 'caps', capb, 'regs', out['regs']); print({k: v for k, v in out['settled'].items() if k != 'vmin'})

if part == 'sweep':
    net = read_network(HERO); f = load_smartds(HERO); m, _ = ThreePhaseUPFFM.load(CK); live, P, _ = geometry(net, f)
    p, s = f.baseline_powers, f.baseline_source; res = []
    for k in np.round(np.arange(1, 5.01, .125), 3):
        q = np.where(f.inj_is_load, k, 1.)*p; o = predict(m, f, q, s); ex, it, ok, _ = cci_solve(f, f.base_voltage(s), q)
        vb = bus_vm(f, o['V'], live)
        res.append(dict(k=float(k), p=o['p_converge'], ok=bool(ok), it=int(it), pmin=float(np.nanmin(vb)), xmin=float(np.abs(ex[f.monitored]).min()) if ok else None,
            mae=float(np.abs(np.abs(o['V'])-np.abs(ex))[f.monitored].mean()) if ok else None, vmin=clean(lo(vb)) if o['p_converge'] >= .5 else None))
        print(k, round(o['p_converge'],3), ok, it, round(res[-1]['pmin'],4), res[-1]['xmin'], res[-1]['mae'], flush=True)
    json.dump(res, open(OUT/'sweep.json', 'w'))

if part == 'day':
    net = read_network(HERO); f = load_smartds(HERO); m, _ = ThreePhaseUPFFM.load(CK); live, P, _ = geometry(net, f)
    p, s = f.baseline_powers, f.baseline_source
    daily = np.array([.72,.69,.66,.65,.66,.72,.84,.92,.94,.92,.90,.89,.90,.91,.92,.94,.98,1.05,1.08,1.04,.98,.90,.82,.76])  # notebook/smartds.ipynb
    H = np.arange(0, 24, .5); L = 1.42*np.interp(H, np.arange(25), np.r_[daily, daily[0]]); G = 1.03*np.maximum(0, np.sin(np.pi*(H-6)/12))**1.8
    ss = [(f, f.make_sample(np.where(f.inj_is_load, l, g)*p, s)) for l, g in zip(L, G)]
    res = [None]*len(H)
    for k, V, pr in predict_samples(m, ss, 'cpu', max_nodes=8000):
        vb = bus_vm(f, V, live); ex, it, ok, _ = cci_solve(f, f.base_voltage(s), ss and np.where(f.inj_is_load, L[k], G[k])*p)
        res[k] = dict(h=float(H[k]), load=float(L[k]), pv=float(G[k]), p=float(pr), lo=float(np.nanmin(vb)), hi=float(np.nanmax(vb)), mean=float(np.nanmean(vb)),
                      ok=bool(ok), xlo=float(np.abs(ex[f.monitored]).min()), vmin=clean(lo(vb)), under=int((vb < .95).sum()))
    json.dump(res, open(OUT/'day.json', 'w')); print([(r['h'], round(r['lo'],4), round(r['hi'],4), round(r['p'],3), r['ok'], round(r['xlo'],4)) for r in res[::4]])

if part == 'wall':
    ix = pd.read_csv(REPO/'networks/synthetic_v05/index.csv'); ix = ix[ix.status == 'ok']; ix = ix[(ix.terminals > 250) & (ix.terminals < 1500)]
    pick = ix.groupby(['mv', 'region'], group_keys=False).head(1).sample(frac=1, random_state=3).head(60); out = []
    for r in pick.itertuples():
        net = read_network(REPO/f'networks/synthetic_v05/{r.network}.pkl'); g = net['bus_geo'].groupby(level=0).first(); P = g.iloc[:, :2].to_numpy(float); pos = {i: k for k, i in enumerate(g.index)}
        P = P - (P.min(0)+P.max(0))/2; P = P/np.abs(P).max(); seg = []
        kv = net['bus'].vn_kv.groupby(level=0).first()
        for i, gl in net['line'].groupby(level=0):
            q = gl.iloc[0]
            if q.from_bus in pos and q.to_bus in pos: seg.append([*np.round(P[pos[q.from_bus]],3).tolist(), *np.round(P[pos[q.to_bus]],3).tolist(), int(kv[q.from_bus] > 1), gl.from_phase.isin([1,2,3]).sum().item()])
        out.append(dict(split=split_of(r.network), name=r.network, mv=str(r.mv), lv=str(r.lv), hz=int(r.hz), region=r.region, seg=seg))
    json.dump(out, open(OUT/'wall.json', 'w')); print(len(out), g.columns.tolist(), [len(o['seg']) for o in out][:20], g.head(3))
