# ===== header =====
import os, json, zipfile, time
BASE = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('kw')
DATA = os.path.join(BASE, 'rafem_data')

def zip_and_upload(folder, zipname):
    zp = os.path.join(BASE, zipname)
    with zipfile.ZipFile(zp, 'w', zipfile.ZIP_DEFLATED) as z:
        for root, _, files in os.walk(folder):
            for fn in files:
                p = os.path.join(root, fn); z.write(p, os.path.relpath(p, BASE))
    print('zip written:', zp, round(os.path.getsize(zp) / 1e6, 2), 'MB')
    try:
        import requests
        from kaggle_secrets import UserSecretsClient
        s = UserSecretsClient()
        cid, csec = s.get_secret('DRIVE_CLIENT_ID'), s.get_secret('DRIVE_CLIENT_SECRET')
        rtok, fid = s.get_secret('DRIVE_REFRESH_TOKEN'), s.get_secret('DRIVE_FOLDER_ID')
        tok = requests.post('https://oauth2.googleapis.com/token', data={
            'client_id': cid, 'client_secret': csec, 'refresh_token': rtok,
            'grant_type': 'refresh_token'}, timeout=60).json()['access_token']
        meta = {'name': zipname, 'parents': [fid]}
        with open(zp, 'rb') as fh:
            r = requests.post('https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart',
                              headers={'Authorization': 'Bearer ' + tok},
                              files={'metadata': ('metadata', json.dumps(meta), 'application/json; charset=UTF-8'),
                                     'file': (zipname, fh, 'application/zip')}, timeout=600)
        print('Drive upload:', r.status_code, r.json().get('id', r.text[:200]))
    except Exception as e:
        print('Drive upload skipped (' + str(e)[:120] + '). Download the zip from the Output panel instead.')
# ===== RA-FedEM  Cell 9: (A) probe-split scheduling - triggered references correct the drift, a few randomly
# =====   timed probes calibrate the error band; (B) self-configuring reference interval for a target error
# =====   (UCI Air Quality, real drift, hourly certified reference). Needs Cell 1 data. Runtime about 5 min.
import numpy as np, pandas as pd
from scipy.stats import norm as _norm
from sklearn.linear_model import Ridge

OUT = os.path.join(BASE, 'rafem_results', 'E8_probe_selfconfig'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
ALPHA, GAMMA, RHO = 0.10, 0.05, 0.2
Z90 = _norm.ppf(1 - ALPHA / 2)

def run(g, r, Q, Rn, P0, mode, B=None, ph=0, sched=None, tau=None, probe=None, eps2=None, seed=0):
    """Gain/offset Kalman with innovation-adaptive drift and adaptive conformal (ACI) band.
    mode 'periodic' | 'random' | 'triggered'  : ACI learns from every reference (as in Cell 8)
    mode 'split'  : references are requested when the band is too wide (state update only);
                    independently, randomly timed probes (Bernoulli schedule 'probe') update the state AND are the
                    only feedback used by ACI, so ACI feedback times are independent of the signal.
    mode 'selfcfg': next reference time chosen online so the mean squared error between references meets eps2;
                    E[e^2 | gap] = c0 + q*gap is fitted by forgetting-weighted least squares to the innovations."""
    T = len(g); x = np.array([0.0, 1.0]); P = P0.copy(); last = 0; at = ALPHA; m = 1.0
    pred = np.full(T, np.nan); hw = np.full(T, np.nan); isA = np.zeros(T, bool); pending = False
    rng = np.random.default_rng(seed); explore = [6, 24, 12, 48, 6, 24]; nA = 0; lastA = 0; nextA = explore[0]
    Sw = np.zeros((2, 2)); Sy = np.zeros(2); dlog = []
    for t in range(T):
        if not np.isfinite(g[t]): continue
        P = P + Q * np.clip(m, 0.2, 50.0) * (t - last); last = t
        h = np.array([1.0, g[t]]); yh = h @ x; S = h @ P @ h + Rn
        z = _norm.ppf(1 - np.clip(at, 1e-3, 0.999) / 2)
        pred[t] = yh; hw[t] = z * np.sqrt(S)
        isprobe = False
        if mode == 'periodic': want = (t - ph) % B == 0 or pending
        elif mode == 'random': want = sched[t] or pending
        elif mode == 'triggered': want = hw[t] > tau or pending
        elif mode == 'split':
            isprobe = bool(probe[t]) and np.isfinite(r[t])
            want = isprobe or hw[t] > tau or pending
        else: want = (t - lastA) >= nextA or pending
        if not want: continue
        if not np.isfinite(r[t]):
            pending = True; continue
        e = r[t] - yh; isA[t] = True; pending = False
        if mode != 'split' or isprobe: at = at + GAMMA * (ALPHA - float(abs(e) > hw[t]))
        m = (1 - RHO) * m + RHO * (e * e / S)
        K = P @ h / S; x = x + K * e; P = P - np.outer(K, h @ P)
        if mode == 'selfcfg':
            gap = t - lastA; lastA = t; nA += 1
            if nA > 1:
                v = np.array([1.0, gap]); Sw = 0.97 * Sw + np.outer(v, v); Sy = 0.97 * Sy + v * e * e
            if nA < len(explore): nextA = explore[nA]
            else:
                try: c0, q = np.linalg.solve(Sw + 1e-9 * np.eye(2), Sy)
                except np.linalg.LinAlgError: c0, q = Sy[0] / max(Sw[0, 0], 1e-9), 0.0
                c0 = max(c0, 1e-6); q = max(q, 1e-6)
                D = np.clip(2 * (eps2 - c0) / q - 1, 2, 168)
                nextA = int(max(1, round(rng.uniform(0.5, 1.5) * D)))   # jittered, so timing is not tied to a phase
                dlog.append(D)
    return pred, hw, isA, dlog

def evaluate(pred, hw, isA, r, s):
    m = np.isfinite(pred) & np.isfinite(r) & ~isA
    e = (pred[m] - r[m]) * s
    return dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e * e))),
                coverage=float(np.mean(np.abs(pred[m] - r[m]) <= hw[m])), width=float(np.mean(2 * hw[m]) * s),
                anchors=int(isA.sum()), steps=int(np.isfinite(pred).sum()))

# ---- data and calibration exactly as in Cells 2 and 8 ----
os.makedirs(DATA, exist_ok=True)
if not os.path.exists(os.path.join(DATA, 'AirQualityUCI.csv')):          # data folder is lost when a Kaggle session ends
    import urllib.request, io
    print('Downloading UCI Air Quality ...')
    raw = urllib.request.urlopen('https://archive.ics.uci.edu/static/public/360/air+quality.zip', timeout=180).read()
    with zipfile.ZipFile(io.BytesIO(raw)) as zz:
        open(os.path.join(DATA, 'AirQualityUCI.csv'), 'wb').write(zz.read('AirQualityUCI.csv'))
df = pd.read_csv(os.path.join(DATA, 'AirQualityUCI.csv'), sep=';', decimal=',')
df = df.loc[:, ~df.columns.str.startswith('Unnamed')].dropna(how='all')
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S')
df = df.drop(columns=['Date', 'Time']).set_index('ts').sort_index()
df = df[~df.index.duplicated()].replace(-200, np.nan)
df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq='h'))
INP = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
TC = {'CO': 'CO(GT)', 'NOx': 'NOx(GT)', 'NO2': 'NO2(GT)'}
X = df[INP].to_numpy(float); n = len(df); CAL = 720; cal = np.arange(CAL)
blocks = np.array_split(np.arange(CAL, n), 4)
Z = (X - np.nanmean(X[cal], 0)) / np.nanstd(X[cal], 0); okZ = np.all(np.isfinite(Z), 1)
GRID = [(qa, qb, rn, p0) for qa in [1e-4, 1e-3, 1e-2, 1e-1] for qb in [1e-6, 1e-5, 1e-4, 1e-3]
        for rn in [0.5, 1.0, 2.0] for p0 in [0.1, 1.0]]

def loglik(g, r, qa, qb, rn, p0):
    Q = np.diag([qa, qb]); P = np.diag([p0, 0.05 * p0]); x = np.array([0.0, 1.0]); last = 0; ll = 0.0
    for t in range(0, len(g), 6):
        if not (np.isfinite(g[t]) and np.isfinite(r[t])): continue
        P = P + Q * (t - last); last = t; h = np.array([1.0, g[t]]); S = h @ P @ h + rn; e = r[t] - h @ x
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S); K = P @ h / S; x = x + K * e; P = P - np.outer(K, h @ P)
    return ll

rows = []; drows = []
CS = [1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0]; PIS = [0.01, 0.02, 0.04]   # probe rate per hour (1/100, 1/50, 1/25)
for tname, tcol in TC.items():
    r_ = df[tcol].to_numpy(float); mm = okZ[cal] & np.isfinite(r_[cal])
    mdl = Ridge(alpha=1.0).fit(Z[cal][mm], r_[cal][mm]); f = np.full(n, np.nan); f[okZ] = mdl.predict(Z[okZ])
    res = r_[cal][mm] - mdl.predict(Z[cal][mm]); s = float(np.std(res)); mf = float(np.mean(mdl.predict(Z[cal][mm])))
    G = (f - mf) / s; Rr = (r_ - mf) / s
    LL = {j: np.array([loglik(G[blocks[j]], Rr[blocks[j]], *gp) for gp in GRID]) for j in range(4)}
    for k, b in enumerate(blocks):
        qa, qb, rn, p0 = GRID[int(np.argmax(sum(LL[j] for j in range(4) if j != k)))]
        Q = np.diag([qa, qb]); P0 = np.diag([p0, 0.05 * p0]); g, r = G[b], Rr[b]; T = len(g)
        base = dict(target=tname, client=k + 1)
        per = {}
        for B in [6, 12, 24, 48, 96, 168]:
            for seed in range(4):
                pr, hw, isA, _ = run(g, r, Q, rn, P0, 'periodic', B=B, ph=(seed * 5) % B)
                ev = evaluate(pr, hw, isA, r, s); per.setdefault(B, []).append(ev['RMSE'])
                rows.append({**base, 'method': 'Periodic', 'setting': B, 'probe_rate': 0, 'seed': seed, **ev})
                sched = np.random.default_rng(seed + 31 * B).random(T) < 1.0 / B
                pr, hw, isA, _ = run(g, r, Q, rn, P0, 'random', sched=sched)
                rows.append({**base, 'method': 'Random', 'setting': B, 'probe_rate': 0, 'seed': seed, **evaluate(pr, hw, isA, r, s)})
        for c in CS:
            pr, hw, isA, _ = run(g, r, Q, rn, P0, 'triggered', tau=c * Z90)
            rows.append({**base, 'method': 'Triggered', 'setting': c, 'probe_rate': 0, 'seed': 0, **evaluate(pr, hw, isA, r, s)})
            for pi in PIS:
                for seed in range(4):
                    probe = np.random.default_rng(1000 + seed + int(pi * 1e4)).random(T) < pi
                    pr, hw, isA, _ = run(g, r, Q, rn, P0, 'split', tau=c * Z90, probe=probe)
                    rows.append({**base, 'method': 'Probe-split', 'setting': c, 'probe_rate': pi, 'seed': seed,
                                 **evaluate(pr, hw, isA, r, s)})
        for B in [12, 24, 48]:
            target = float(np.mean(per[B])) / s                        # ask for the error of a fixed B-hour schedule
            for seed in range(4):
                pr, hw, isA, dl = run(g, r, Q, rn, P0, 'selfcfg', eps2=target ** 2, seed=seed)
                ev = evaluate(pr, hw, isA, r, s)
                rows.append({**base, 'method': 'Self-configuring', 'setting': B, 'probe_rate': 0, 'seed': seed,
                             'target_RMSE': target * s, **ev})
                drows.append({**base, 'target_of_B': B, 'seed': seed, 'median_interval': float(np.median(dl)) if dl else np.nan,
                              'p10_interval': float(np.percentile(dl, 10)) if dl else np.nan,
                              'p90_interval': float(np.percentile(dl, 90)) if dl else np.nan})
        print(tname, 'client', k + 1, 'done', round(time.time() - t0, 1), 's')
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E8_long.csv'), index=False)
pd.DataFrame(drows).to_csv(os.path.join(OUT, 'E8_selfconfig_intervals.csv'), index=False)

# ---- summaries ----
A = R.groupby(['target', 'method', 'setting', 'probe_rate'])[['MAE', 'RMSE', 'coverage', 'width', 'anchors']].mean().reset_index()
A.to_csv(os.path.join(OUT, 'E8_summary.csv'), index=False)
# equal-budget comparison: interpolate each method's MAE and coverage at the reference counts of the periodic grid
eq = []
for tname in TC:
    a = A[A.target == tname]
    for B in [12, 24, 48, 96]:
        nref = float(a[(a.method == 'Periodic') & (a.setting == B)].anchors.iloc[0]); row = {'target': tname, 'B': B, 'refs_per_site': nref}
        for meth, pi in [('Periodic', 0), ('Random', 0), ('Triggered', 0)] + [('Probe-split', p) for p in PIS]:
            c = a[(a.method == meth) & (a.probe_rate == pi)].sort_values('anchors')
            lab = meth if meth != 'Probe-split' else f'Probe-split {pi}'
            if nref < c.anchors.min() or nref > c.anchors.max():
                row[lab + ' MAE'] = np.nan; row[lab + ' cov'] = np.nan; continue
            row[lab + ' MAE'] = float(np.interp(nref, c.anchors, c.MAE)); row[lab + ' cov'] = float(np.interp(nref, c.anchors, c.coverage))
        eq.append(row)
EQ = pd.DataFrame(eq); EQ.to_csv(os.path.join(OUT, 'E8_equal_budget.csv'), index=False)
SC = R[R.method == 'Self-configuring'].groupby(['target', 'setting'])[['target_RMSE', 'RMSE', 'anchors', 'coverage']].mean()
SC['refs_fixed'] = [float(A[(A.target == t) & (A.method == 'Periodic') & (A.setting == B)].anchors.iloc[0]) for t, B in SC.index]
SC['RMSE_over_target'] = SC.RMSE / SC.target_RMSE; SC.to_csv(os.path.join(OUT, 'E8_selfconfig_summary.csv'))
pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
print(EQ.round(3)); print(SC.round(3))
json.dump({'alpha': ALPHA, 'gamma': GAMMA, 'rho': RHO, 'trigger_c': CS, 'probe_rates': PIS, 'forgetting': 0.97,
           'runtime_s': round(time.time() - t0, 1)}, open(os.path.join(OUT, 'E8_info.json'), 'w'), indent=1)
zip_and_upload(OUT, 'RAFEM_E8_probe_selfconfig.zip')
