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
# ===== RA-FedEM  Cell 8: self-correcting uncertainty (adaptive conformal + innovation-adaptive drift) and
# =====                   error-triggered reference scheduling (UCI Air Quality + eICU-CRD demo) =====
import numpy as np, pandas as pd
from scipy.stats import norm as _norm
from sklearn.linear_model import Ridge

OUT = os.path.join(BASE, 'rafem_results', 'E7_scheduling'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
ALPHA, GAMMA, RHO = 0.10, 0.05, 0.2        # target miscoverage, conformal step, innovation smoothing

def run_filter(g, r, mf0, Q, Rn, P0, policy, adaptQ=False, aci=False, tau=None, B=None, ph=0, sched=None):
    """Gain/offset Kalman (r = a + b g + e) predicting every step from past anchors only.
    adaptQ: drift rate scaled by the smoothed normalised innovation (speeds up during drift bursts).
    aci: adaptive conformal inference on the interval multiplier using anchor hits/misses (long-run coverage guarantee).
    policy: 'periodic' (every B steps), 'random' (given schedule), 'triggered' (request when half-width > tau)."""
    T = len(g); x = np.array([mf0, 1.0]); P = P0.copy(); last = 0; at = ALPHA; m = 1.0
    pred = np.full(T, np.nan); hw = np.full(T, np.nan); isA = np.zeros(T, bool); pending = False
    for t in range(T):
        if not np.isfinite(g[t]): continue
        k = np.clip(m, 0.2, 50.0) if adaptQ else 1.0
        P = P + Q * k * (t - last); last = t
        h = np.array([1.0, g[t]]); yh = h @ x; S = h @ P @ h + Rn
        z = _norm.ppf(1 - np.clip(at, 1e-3, 0.999) / 2) if aci else _norm.ppf(1 - ALPHA / 2)
        pred[t] = yh; hw[t] = z * np.sqrt(S)
        if policy == 'periodic': want = (t - ph) % B == 0 or pending
        elif policy == 'random': want = sched[t] or pending
        else: want = hw[t] > tau or pending
        if want:
            if np.isfinite(r[t]):
                e = r[t] - yh; isA[t] = True; pending = False
                if aci: at = at + GAMMA * (ALPHA - float(abs(e) > hw[t]))
                if adaptQ: m = (1 - RHO) * m + RHO * (e * e / S)
                K = P @ h / S; x = x + K * e; P = P - np.outer(K, h @ P)
            else:
                pending = True
    return pred, hw, isA

def evaluate(pred, hw, isA, r, s):
    m = np.isfinite(pred) & np.isfinite(r) & ~isA
    e = (pred[m] - r[m]) * s
    return dict(MAE=float(np.mean(np.abs(e))), coverage=float(np.mean(np.abs(pred[m] - r[m]) <= hw[m])),
                width=float(np.mean(2 * hw[m]) * s), anchors=int(isA.sum()), steps=int(np.isfinite(pred).sum()))

# ======================= Part A: UCI Air Quality, real drift with hourly reference =======================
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

rowsA = []
for tname, tcol in TC.items():
    r_ = df[tcol].to_numpy(float); m = okZ[cal] & np.isfinite(r_[cal])
    mdl = Ridge(alpha=1.0).fit(Z[cal][m], r_[cal][m]); f = np.full(n, np.nan); f[okZ] = mdl.predict(Z[okZ])
    res = r_[cal][m] - mdl.predict(Z[cal][m]); s = float(np.std(res)); mf = float(np.mean(mdl.predict(Z[cal][m])))
    G = (f - mf) / s; Rr = (r_ - mf) / s
    LL = {j: np.array([loglik(G[blocks[j]], Rr[blocks[j]], *gp) for gp in GRID]) for j in range(4)}
    for k, b in enumerate(blocks):
        qa, qb, rn, p0 = GRID[int(np.argmax(sum(LL[j] for j in range(4) if j != k)))]   # federated prior (leave-one-client-out)
        Q = np.diag([qa, qb]); P0 = np.diag([p0, 0.05 * p0]); g, r = G[b], Rr[b]
        base = dict(target=tname, client=k + 1)
        ms = np.isfinite(g) & np.isfinite(r)
        rowsA.append({**base, 'method': 'Static calibration', 'policy': 'none', 'setting': 0, 'seed': 0,
                      'MAE': float(np.mean(np.abs(g[ms] - r[ms])) * s), 'coverage': np.nan, 'width': np.nan, 'anchors': 0, 'steps': int(ms.sum())})
        VARS = [('Kalman, fixed drift rate', False, False), ('Kalman + innovation-adaptive drift', True, False),
                ('Kalman + adaptive drift + adaptive conformal', True, True)]
        for B in [6, 12, 24, 48, 96, 168]:
            for seed in range(4):
                ph = (seed * 5) % B
                for vn, aq, ac in VARS:
                    pr, hw, isA = run_filter(g, r, 0.0, Q, rn, P0, 'periodic', aq, ac, B=B, ph=ph)
                    rowsA.append({**base, 'method': vn, 'policy': 'periodic', 'setting': B, 'seed': seed, **evaluate(pr, hw, isA, r, s)})
                rng = np.random.default_rng(seed + 31 * B)
                sched = rng.random(len(g)) < 1.0 / B
                pr, hw, isA = run_filter(g, r, 0.0, Q, rn, P0, 'random', True, True, sched=sched)
                rowsA.append({**base, 'method': 'Kalman + adaptive drift + adaptive conformal', 'policy': 'random', 'setting': B,
                              'seed': seed, **evaluate(pr, hw, isA, r, s)})
        for c in [0.9, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]:
            for vn, aq, ac in VARS[1:]:
                pr, hw, isA = run_filter(g, r, 0.0, Q, rn, P0, 'triggered', aq, ac, tau=c * _norm.ppf(1 - ALPHA / 2))
                rowsA.append({**base, 'method': vn, 'policy': 'triggered', 'setting': c, 'seed': 0, **evaluate(pr, hw, isA, r, s)})
    print('Air quality', tname, 'done', round(time.time() - t0, 1), 's')
RA = pd.DataFrame(rowsA); RA.to_csv(os.path.join(OUT, 'E7A_airquality_long.csv'), index=False)

# ======================= Part B: eICU-CRD demo, spot-check scheduling under injected faults =======================
S_ = ['HR', 'RR', 'SpO2', 'SBP', 'Temp']; NS = 5; H = 72
LO = np.array([20, 3, 50, 40, 30.0]); HI = np.array([250, 60, 100, 250, 43.0])
ANC_SD = np.array([3, 2, 1.5, 6, 0.2]); RANGE = np.array([60, 20, 12, 80, 3.0])
p = pd.read_csv(os.path.join(DATA, 'eicu', 'patient.csv.gz'))
age = pd.to_numeric(p['age'].astype(str).str.replace('> 89', '90'), errors='coerce')
p = p[(age >= 18) & (p['unitdischargeoffset'] >= 24 * 60)]
vp = pd.read_csv(os.path.join(DATA, 'eicu', 'vitalPeriodic.csv.gz'),
                 usecols=['patientunitstayid', 'observationoffset', 'heartrate', 'respiration', 'sao2', 'systemicsystolic', 'temperature'])
va = pd.read_csv(os.path.join(DATA, 'eicu', 'vitalAperiodic.csv.gz'), usecols=['patientunitstayid', 'observationoffset', 'noninvasivesystolic'])
for d_ in (vp, va): d_['h'] = d_['observationoffset'] // 60
vp = vp[vp.patientunitstayid.isin(p.patientunitstayid) & (vp.h >= 0) & (vp.h < H)]
va = va[va.patientunitstayid.isin(p.patientunitstayid) & (va.h >= 0) & (va.h < H)]
a = vp.groupby(['patientunitstayid', 'h'])[['heartrate', 'respiration', 'sao2', 'systemicsystolic', 'temperature']].median()
bb_ = va.groupby(['patientunitstayid', 'h'])['noninvasivesystolic'].median()
hosp = dict(zip(p.patientunitstayid, p.hospitalid)); STAYS = {}
for sid, gg in a.groupby(level=0):
    arr = np.full((H, NS), np.nan); hh = gg.index.get_level_values(1).astype(int)
    for j, c in enumerate(['heartrate', 'respiration', 'sao2', 'systemicsystolic', 'temperature']): arr[hh, j] = gg[c]
    if sid in bb_.index.get_level_values(0):
        sb = bb_.loc[sid]; nb = np.full(H, np.nan); nb[sb.index.astype(int)] = sb.values; arr[:, 3] = np.where(np.isfinite(arr[:, 3]), arr[:, 3], nb)
    arr[(arr < LO) | (arr > HI)] = np.nan; STAYS[sid] = arr
ids = np.array(sorted(STAYS)); np.random.default_rng(0).shuffle(ids); TRN, TST = ids[:len(ids) // 2], ids[len(ids) // 2:]

def inject(arr, rate, rng):
    x = arr.copy(); faulty = np.zeros((H, NS), bool)
    for j in range(NS):
        if rng.random() >= rate: continue
        obs = np.where(np.isfinite(arr[:, j]))[0]
        if len(obs) < 6: continue
        t0_ = int(rng.integers(0, H - 24)); u = rng.random(); tt = np.arange(H)
        if u < 0.5:
            d = np.where(tt >= t0_, rng.uniform(0.01, 0.02) * RANGE[j] * rng.choice([-1, 1]) * (tt - t0_), 0.0)
            x[:, j] = np.where(tt >= t0_, arr[:, j] * (1 + rng.uniform(-0.05, 0.05)) + d, arr[:, j])
        elif u < 0.75:
            sp = rng.choice(obs, size=min(4, len(obs)), replace=False); x[sp, j] = arr[sp, j] + rng.choice([-1, 1], len(sp)) * rng.uniform(0.4, 0.8, len(sp)) * RANGE[j]
        else:
            o2 = obs[obs >= t0_]
            if len(o2): x[t0_:, j] = np.where(np.isfinite(arr[t0_:, j]), arr[o2[0], j], np.nan)
    x = np.clip(x, LO, HI); x[~np.isfinite(arr)] = np.nan
    return x, (np.abs(x - arr) > 0.1 * RANGE) & np.isfinite(arr)

def offset_filter(x, arr, q, rng, policy, adaptQ, aci, every=4, tau=None):
    """Offset Kalman per sensor with spot checks (reference = true value + measurement noise) taken on schedule or when
    the interval half-width exceeds tau (in units of the check's noise SD)."""
    d = np.zeros(NS); P = np.zeros(NS); at = np.full(NS, ALPHA); mm = np.ones(NS); ph = int(rng.integers(0, every))
    y = np.full((H, NS), np.nan); hw = np.full((H, NS), np.nan); chk = np.zeros((H, NS), bool)
    for t in range(H):
        k = np.clip(mm, 0.2, 50) if adaptQ else 1.0
        P = P + q * k; Sv = P + ANC_SD ** 2
        z = _norm.ppf(1 - np.clip(at, 1e-3, 0.999) / 2) if aci else _norm.ppf(1 - ALPHA / 2)
        y[t] = x[t] - d; hw[t] = z * np.sqrt(P + 1e-12)
        ok = np.isfinite(x[t]) & np.isfinite(arr[t])
        want = np.full(NS, (t - ph) % every == 0) if policy == 'periodic' else (hw[t] > tau * ANC_SD)
        want &= ok
        if want.any():
            ref = arr[t] + rng.normal(0, 1, NS) * ANC_SD; e = (x[t] - ref) - d
            miss = np.abs(y[t] - arr[t]) > hw[t]
            at = np.where(want & aci, at + GAMMA * (ALPHA - miss), at) if aci else at
            mm = np.where(want, (1 - RHO) * mm + RHO * (e * e / Sv), mm) if adaptQ else mm
            Kg = P / Sv; d = np.where(want, d + Kg * e, d); P = np.where(want, (1 - Kg) * P, P); chk[t] = want
    return y, hw, chk

# federated drift prior: log-likelihood of spot-check innovations over a grid, summed over training stays
rngP = np.random.default_rng(1); Qg = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]); ll = np.zeros((len(Qg), NS))
TRD = {sid: inject(STAYS[sid], 0.4, rngP) for sid in TRN}
for qi, qr in enumerate(Qg):
    q = qr * ANC_SD ** 2
    for sid in TRN:
        x, _ = TRD[sid]; arr = STAYS[sid]; d = np.zeros(NS); P = np.zeros(NS)
        for t in range(0, H):
            P = P + q
            if t % 4 == 0:
                ok = np.isfinite(x[t]) & np.isfinite(arr[t])
                ref = arr[t] + rngP.normal(0, 1, NS) * ANC_SD; Sv = P + ANC_SD ** 2; e = (x[t] - ref) - d
                ll[qi] += np.where(ok, -0.5 * (np.log(2 * np.pi * Sv) + e * e / Sv), 0)
                Kg = P / Sv; d = np.where(ok, d + Kg * e, d); P = np.where(ok, (1 - Kg) * P, P)
qfed = Qg[np.argmax(ll, 0)] * ANC_SD ** 2
rowsB = []
for rate in [0.2, 0.4]:
    rngI = np.random.default_rng(int(rate * 100)); TD = {sid: inject(STAYS[sid], rate, rngI) for sid in TST}
    configs = [('periodic', e_, f'every {e_} h', 'Kalman, fixed drift rate', False, False) for e_ in [2, 4, 8, 12, 24]]
    configs += [('periodic', e_, f'every {e_} h', 'Kalman + adaptive drift + adaptive conformal', True, True) for e_ in [2, 4, 8, 12, 24]]
    configs += [('triggered', c, f'width > {c}', 'Kalman + adaptive drift + adaptive conformal', True, True) for c in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]
    configs += [('triggered', c, f'width > {c}', 'Kalman + innovation-adaptive drift', True, False) for c in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]]
    for policy, par, label, vn, aq, ac in configs:
        rng = np.random.default_rng(7); errs, errf, cov, nchk, nhr = [], [], [], 0, 0
        for sid in TST:
            x, fm = TD[sid]; arr = STAYS[sid]
            y, hw, chk = offset_filter(x, arr, qfed, rng, policy, aq, ac, every=par if policy == 'periodic' else 4,
                                       tau=par if policy == 'triggered' else None)
            m = np.isfinite(arr) & np.isfinite(y) & ~chk
            errs.append((np.abs(y - arr) / RANGE)[m]); errf.append((np.abs(y - arr) / RANGE)[m & fm]); cov.append((np.abs(y - arr) <= hw)[m])
            nchk += chk.sum(); nhr += np.isfinite(x).sum()
        rowsB.append({'rate': rate, 'policy': policy, 'setting': label, 'method': vn,
                      'MAE_all_norm': float(np.concatenate(errs).mean()), 'MAE_faulty_norm': float(np.concatenate(errf).mean()),
                      'coverage': float(np.concatenate(cov).mean()), 'checks_per_sensor_day': float(nchk / max(nhr, 1) * 24)})
    rx = []
    for sid in TST:
        x, fm = TD[sid]; arr = STAYS[sid]; m = np.isfinite(arr) & np.isfinite(x)
        rx.append(((np.abs(x - arr) / RANGE)[m & fm]))
    rowsB.append({'rate': rate, 'policy': 'none', 'setting': '-', 'method': 'No correction', 'MAE_all_norm': np.nan,
                  'MAE_faulty_norm': float(np.concatenate(rx).mean()), 'coverage': np.nan, 'checks_per_sensor_day': 0.0})
    print('clinical rate', rate, 'done', round(time.time() - t0, 1), 's')
RB = pd.DataFrame(rowsB); RB.to_csv(os.path.join(OUT, 'E7B_clinical_scheduling.csv'), index=False)

pd.set_option('display.width', 240); pd.set_option('display.max_rows', 200)
summ = RA.groupby(['target', 'method', 'policy', 'setting'])[['anchors', 'MAE', 'coverage', 'width']].mean().round(3)
summ.to_csv(os.path.join(OUT, 'E7A_summary.csv')); print(summ)
print(RB.round(3))
json.dump({'alpha': ALPHA, 'gamma': GAMMA, 'rho': RHO, 'q_fed_rel': (qfed / ANC_SD ** 2).tolist(),
           'runtime_s': round(time.time() - t0, 1)}, open(os.path.join(OUT, 'E7_info.json'), 'w'), indent=1)
zip_and_upload(OUT, 'RAFEM_E7_scheduling.zip')
