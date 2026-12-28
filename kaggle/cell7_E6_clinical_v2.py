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
# ===== RA-FedEM  Cell 7: ICU early warning v2 - learned spike threshold + anchor-verified aggregation (eICU-CRD demo -> MIMIC-IV demo) =====
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = os.path.join(BASE, 'rafem_results', 'E6_clinical_v2'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
S = ['HR', 'RR', 'SpO2', 'SBP', 'Temp']; NS = len(S); H = 72
LO = np.array([20, 3, 50, 40, 30.0]); HI = np.array([250, 60, 100, 250, 43.0])
CEN = np.array([85, 18, 96, 120, 37.0]); SCL = np.array([20, 6, 4, 25, 1.0])
RED_LO = np.array([40, 8, 91, 90, 35.0]); RED_HI = np.array([131, 25, np.inf, 220, np.inf])
ANC_SD = np.array([3, 2, 1.5, 6, 0.2])                 # noise of a manual reference (spot-check) measurement
RANGE = np.array([60, 20, 12, 80, 3.0])                 # 1st-99th percentile spans used for fault sizes

# ---------- hourly series ----------
def hourly(df, idcol, hcol, cols):
    df = df[(df[hcol] >= 0) & (df[hcol] < H)]
    return df.groupby([idcol, hcol])[cols].median()

def build_eicu():
    p = pd.read_csv(os.path.join(DATA, 'eicu', 'patient.csv.gz'))
    age = pd.to_numeric(p['age'].astype(str).str.replace('> 89', '90'), errors='coerce')
    p = p[(age >= 18) & (p['unitdischargeoffset'] >= 24 * 60)]
    vp = pd.read_csv(os.path.join(DATA, 'eicu', 'vitalPeriodic.csv.gz'),
                     usecols=['patientunitstayid', 'observationoffset', 'heartrate', 'respiration', 'sao2',
                              'systemicsystolic', 'temperature'])
    va = pd.read_csv(os.path.join(DATA, 'eicu', 'vitalAperiodic.csv.gz'),
                     usecols=['patientunitstayid', 'observationoffset', 'noninvasivesystolic'])
    for d in (vp, va): d['h'] = d['observationoffset'] // 60
    vp = vp[vp.patientunitstayid.isin(p.patientunitstayid)]; va = va[va.patientunitstayid.isin(p.patientunitstayid)]
    a = hourly(vp, 'patientunitstayid', 'h', ['heartrate', 'respiration', 'sao2', 'systemicsystolic', 'temperature'])
    b = hourly(va, 'patientunitstayid', 'h', ['noninvasivesystolic'])
    hosp = dict(zip(p.patientunitstayid, p.hospitalid)); out = {}
    for sid, g in a.groupby(level=0):
        arr = np.full((H, NS), np.nan); hh = g.index.get_level_values(1).astype(int)
        arr[hh, 0] = g['heartrate']; arr[hh, 1] = g['respiration']; arr[hh, 2] = g['sao2']
        arr[hh, 3] = g['systemicsystolic']; arr[hh, 4] = g['temperature']
        if sid in b.index.get_level_values(0):
            gb = b.loc[sid]; hb = gb.index.astype(int); nb = np.full(H, np.nan); nb[hb] = gb['noninvasivesystolic']
            arr[:, 3] = np.where(np.isfinite(arr[:, 3]), arr[:, 3], nb)
        out[sid] = (arr, hosp[sid])
    return out

def build_mimic():
    st_ = pd.read_csv(os.path.join(DATA, 'mimic', 'icustays.csv.gz'), parse_dates=['intime'])
    pt = pd.read_csv(os.path.join(DATA, 'mimic', 'patients.csv.gz'))
    st_ = st_[(st_['los'] >= 1) & st_.subject_id.isin(pt[pt.anchor_age >= 18].subject_id)]
    items = {220045: 0, 220210: 1, 220277: 2, 220050: 3, 220179: 3, 223762: 4, 223761: 4}
    ce = pd.read_csv(os.path.join(DATA, 'mimic', 'chartevents.csv.gz'), usecols=['stay_id', 'charttime', 'itemid', 'valuenum'],
                     parse_dates=['charttime'])
    ce = ce[ce.itemid.isin(items) & ce.stay_id.isin(st_.stay_id)].merge(st_[['stay_id', 'intime']], on='stay_id')
    ce['h'] = ((ce.charttime - ce.intime).dt.total_seconds() // 3600).astype(int)
    ce.loc[ce.itemid == 223761, 'valuenum'] = (ce.loc[ce.itemid == 223761, 'valuenum'] - 32) / 1.8
    ce['s'] = ce.itemid.map(items); ce['art'] = ce.itemid.eq(220050)
    ce = ce[(ce.h >= 0) & (ce.h < H)]
    out = {}
    for sid, g in ce.groupby('stay_id'):
        arr = np.full((H, NS), np.nan)
        sbp_a = g[g.art].groupby('h').valuenum.median(); sbp_n = g[g.itemid == 220179].groupby('h').valuenum.median()
        for s_ in [0, 1, 2, 4]:
            m = g[g.s == s_].groupby('h').valuenum.median(); arr[m.index.values, s_] = m.values
        nb = np.full(H, np.nan); nb[sbp_n.index.values] = sbp_n.values
        ab = np.full(H, np.nan); ab[sbp_a.index.values] = sbp_a.values
        arr[:, 3] = np.where(np.isfinite(ab), ab, nb)
        out[sid] = (arr, 'MIMIC')
    return out

def clean_range(d):
    for k, (arr, h) in d.items():
        arr[(arr < LO) | (arr > HI)] = np.nan
    return d

E = clean_range(build_eicu()); M = clean_range(build_mimic())
print('eICU stays', len(E), '| MIMIC stays', len(M), '|', round(time.time() - t0, 1), 's')

# patient split 70/10/20 and hospital-based clients (each new hospital to the smallest client)
rng0 = np.random.default_rng(0)
ids = np.array(sorted(E)); rng0.shuffle(ids)
ntr, nva = int(0.7 * len(ids)), int(0.1 * len(ids))
TR, VA, TE = ids[:ntr], ids[ntr:ntr + nva], ids[ntr + nva:]
K = 5; cl_of = {}; sizes = np.zeros(K)
hosp_tr = pd.Series({i: E[i][1] for i in TR})
for hsp, cnt in hosp_tr.value_counts().items():
    k = int(np.argmin(sizes)); sizes[k] += cnt
    for i in hosp_tr[hosp_tr == hsp].index: cl_of[i] = k
print('client sizes', sizes.astype(int).tolist())

# ---------- faults, anchors ----------
def inject(arr, rate, rng):
    """Inject faults into whole sensor series of one stay: drift (50%), spike (25%), stuck (25%)."""
    x = arr.copy(); ftype = np.zeros((H, NS), int)        # 1 drift, 2 spike, 3 stuck
    for j in range(NS):
        if rng.random() >= rate: continue
        obs = np.where(np.isfinite(arr[:, j]))[0]
        if len(obs) < 6: continue
        t0_ = int(rng.integers(0, max(1, H - 24))); u = rng.random()
        if u < 0.5:
            rate_h = rng.uniform(0.01, 0.02) * RANGE[j] * rng.choice([-1, 1])   # 1-2% of range per hour
            gain = 1 + rng.uniform(-0.05, 0.05)
            tt = np.arange(H); d = np.where(tt >= t0_, rate_h * (tt - t0_), 0.0)
            x[:, j] = np.where(tt >= t0_, arr[:, j] * gain + d, arr[:, j]); ftype[tt >= t0_, j] = 1
        elif u < 0.75:
            sp = rng.choice(obs, size=min(4, len(obs)), replace=False)
            x[sp, j] = arr[sp, j] + rng.choice([-1, 1], len(sp)) * rng.uniform(0.4, 0.8, len(sp)) * RANGE[j]; ftype[sp, j] = 2
        else:
            o2 = obs[obs >= t0_]
            if len(o2) == 0: continue
            v = arr[o2[0], j]; x[t0_:, j] = np.where(np.isfinite(arr[t0_:, j]), v, np.nan); ftype[t0_:, j] = 3
    x = np.clip(x, LO, HI); x[~np.isfinite(arr)] = np.nan
    mat = (np.abs(x - arr) > 0.1 * RANGE) & np.isfinite(arr)
    return x, ftype * mat

def make_anchors(arr, every, rng):
    a = np.full((H, NS), np.nan)
    ph = int(rng.integers(0, every))
    tt = np.arange(ph, H, every)
    a[tt] = arr[tt] + rng.normal(0, 1, (len(tt), NS)) * ANC_SD
    return a

# ---------- correction layers ----------
def spike_layer(x, tau):
    """Reference-free spike layer: causal median of previous 3 observed hours; flag |x - med| > tau."""
    y = x.copy(); fl = np.zeros_like(x, bool)
    for j in range(NS):
        hist = []
        for t in range(H):
            v = x[t, j]
            if not np.isfinite(v): continue
            if len(hist) >= 3:
                med = np.median(hist[-3:])
                if abs(v - med) > tau[j]:
                    y[t, j] = med; fl[t, j] = True; hist.append(med); continue
            hist.append(v)
    return y, fl

def anchor_layer(x, anc, q):
    """Offset Kalman per sensor: x_obs = x_true + d_t, d random walk (variance q per hour);
    an anchor r observes d through x_obs - r. Causal: hour t uses anchors at hours <= t."""
    d = np.zeros(NS); P = np.full(NS, 0.0); last = np.zeros(NS)
    y = x.copy(); sd = np.full((H, NS), np.nan); since = np.full(H, np.nan); ll = np.zeros(NS); la = -1
    for t in range(H):
        dt = t - last; last = np.full(NS, t); P = P + q * dt
        ha = np.isfinite(anc[t]) & np.isfinite(x[t])
        if ha.any():
            e = (x[t] - anc[t]) - d; Sv = P + ANC_SD ** 2
            ll[ha] += (-0.5 * (np.log(2 * np.pi * Sv) + e * e / Sv))[ha]
            Kg = P / Sv; d = np.where(ha, d + Kg * e, d); P = np.where(ha, (1 - Kg) * P, P); la = t
        y[t] = x[t] - d; sd[t] = np.sqrt(P); since[t] = (t - la) if la >= 0 else H
    return y, sd, since, ll

def last_anchor_offset(x, anc):
    y = x.copy(); off = np.zeros(NS)
    for t in range(H):
        ha = np.isfinite(anc[t]) & np.isfinite(x[t]); off = np.where(ha, anc[t] - x[t], off)
        y[t] = x[t] + off
    return y

def recon_layer(x, models, tauT, tauS):
    """SC-FedRC-style two-view reconstruction (causal temporal view = last observed value;
    cross-sensor view = ridge from the other sensors); replace readings above consensus thresholds."""
    y = x.copy(); fl = np.zeros_like(x, bool)
    z = (x - CEN) / SCL
    lastv = pd.DataFrame(z).ffill().shift(1).to_numpy()
    for j in range(NS):
        o = [k for k in range(NS) if k != j]; w, b0 = models[j]
        zo = np.where(np.isfinite(z[:, o]), z[:, o], 0.0)
        cs = zo @ w + b0
        rT, rS = np.abs(z[:, j] - lastv[:, j]), np.abs(z[:, j] - cs)
        fT, fS = rT > tauT[j], (rS > tauS[j]) & ~(rT > tauT[j])
        fT &= np.isfinite(z[:, j]); fS &= np.isfinite(z[:, j])
        y[fT, j] = lastv[fT, j] * SCL[j] + CEN[j]; y[fS, j] = cs[fS] * SCL[j] + CEN[j]; fl[:, j] = fT | fS
    return y, fl

# ---------- windows and features ----------
def red(v):
    return np.any((v <= RED_LO) | (v >= RED_HI), axis=-1)

def windows(clean, x, rel=None):
    """12 h input, 6 h horizon, 6 h stride. Label and exclusion use the true (clean) values."""
    F, Y, NW = [], [], []
    for s0 in range(0, H - 18 + 1, 6):
        e = s0 + 12; w = x[s0:e]; wc = clean[s0:e]; hz = clean[e:e + 6]
        if np.mean(np.isfinite(wc[:, :4])) < 0.5: continue
        if np.sum(np.isfinite(hz)) < 3: continue
        lastc = wc[-2:]
        if np.any(red(np.where(np.isfinite(lastc), lastc, CEN))): continue
        yl = int(np.any(red(np.where(np.isfinite(hz), hz, CEN))))
        msk = np.isfinite(w).astype(float)
        wf = pd.DataFrame(w).ffill().to_numpy(); wf = np.where(np.isfinite(wf), wf, CEN)
        z = (wf - CEN) / SCL
        lastv = wf[-1]
        exc = np.maximum((RED_LO - lastv) / SCL, np.where(np.isfinite(RED_HI), (lastv - RED_HI) / SCL, -9))
        chg = (wf[-1] - wf[-4]) / SCL
        f = [z.ravel(), msk.ravel(), exc, chg]
        if rel is not None:
            sd_, since_, spk = rel
            f += [np.nan_to_num(sd_[e - 1] / SCL, nan=1.0), [min(since_[e - 1], 24) / 24.0], spk[s0:e].mean(0)]
        F.append(np.concatenate(f)); Y.append(yl); NW.append(float(np.max(exc)))
    return F, Y, NW

# ---------- numpy MLP + FedAvg ----------
def init(d, rng):
    sz = [d, 64, 32, 1]
    return [(rng.normal(0, np.sqrt(2 / a), (a, b)), np.zeros(b)) for a, b in zip(sz[:-1], sz[1:])]

def forward(W, X):
    hs = [X]
    for i, (w, b) in enumerate(W):
        z = hs[-1] @ w + b
        hs.append(np.maximum(z, 0) if i < len(W) - 1 else z)
    return hs

def predict(W, X):
    return 1 / (1 + np.exp(-np.clip(forward(W, X)[-1][:, 0], -30, 30)))

def local_train(W, X, y, epochs, rng, pw, lr=1e-3):
    W = [(w.copy(), b.copy()) for w, b in W]
    m = [(np.zeros_like(w), np.zeros_like(b)) for w, b in W]; v = [(np.zeros_like(w), np.zeros_like(b)) for w, b in W]; t = 0
    for _ in range(epochs):
        idx = rng.permutation(len(y))
        for s0 in range(0, len(y), 64):
            bi = idx[s0:s0 + 64]; hs = forward(W, X[bi]); p = 1 / (1 + np.exp(-np.clip(hs[-1][:, 0], -30, 30)))
            wt = np.where(y[bi] == 1, pw, 1.0)
            g = ((p - y[bi]) * wt / len(bi))[:, None]; t += 1
            for i in range(len(W) - 1, -1, -1):
                gw, gb = hs[i].T @ g, g.sum(0)
                if i > 0: g = (g @ W[i][0].T) * (hs[i] > 0)
                mw, mb = m[i]; vw, vb = v[i]
                mw = 0.9 * mw + 0.1 * gw; mb = 0.9 * mb + 0.1 * gb; vw = 0.999 * vw + 0.001 * gw ** 2; vb = 0.999 * vb + 0.001 * gb ** 2
                m[i] = (mw, mb); v[i] = (vw, vb); c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
                W[i] = (W[i][0] - lr * (mw / c1) / (np.sqrt(vw / c2) + 1e-8), W[i][1] - lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8))
    return W

def fedavg(clients, d, rng, weights=None, rounds=30, epochs=2):
    W = init(d, rng)
    ally = np.concatenate([c[1] for c in clients]); pw = (1 - ally.mean()) / max(ally.mean(), 1e-3)
    n = np.array([len(c[1]) for c in clients], float); w_ = n / n.sum() if weights is None else weights
    for _ in range(rounds):
        loc = [local_train(W, X, y, epochs, rng, pw) for X, y in clients]
        W = [(sum(w_[k] * loc[k][i][0] for k in range(len(loc))), sum(w_[k] * loc[k][i][1] for k in range(len(loc))))
             for i in range(len(W))]
    return W

def metr(y, p):
    y = np.asarray(y)
    if y.min() == y.max(): return np.nan, np.nan
    return float(average_precision_score(y, p)), float(roc_auc_score(y, p))

# ---------- experiment ----------
RATES = [0.2, 0.4]; SEEDS = 5; EVERY = 4
rows, corr_rows, prior_rows, agg_rows = [], [], [], []
Qg = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
for rate in RATES:
    for seed in range(SEEDS):
        rng = np.random.default_rng(10 * seed + int(rate * 100))
        degraded = set(rng.choice(K, 2, replace=False).tolist())
        data = {}
        for split, dd, idl in [('train', E, TR), ('val', E, VA), ('test', E, TE), ('ext', M, sorted(M))]:
            for i in idl:
                arr = dd[i][0]
                rr = min(1.0, 4 * rate) if (split == 'train' and cl_of[i] in degraded) else rate
                x, ft = inject(arr, rr, rng); anc = make_anchors(arr, EVERY, rng)
                data[(split, i)] = (arr, x, ft, anc)
        # consensus thresholds and federated drift prior from the training clients
        # learned spike threshold: each client proposes the 99.9th percentile of |x - median of previous 3 readings|; server takes the median
        props = []
        for k in range(K):
            rs_ = []
            for i in TR:
                if cl_of[i] != k: continue
                x = data[('train', i)][1]
                for j in range(NS):
                    sr = pd.Series(x[:, j]).dropna()
                    if len(sr) > 4: rs_.append(np.column_stack([np.full(len(sr) - 3, j), np.abs(sr.values[3:] - sr.shift(1).rolling(3).median().values[3:])]))
            rs_ = np.vstack(rs_); props.append([np.percentile(rs_[rs_[:, 0] == j, 1], 99.9) for j in range(NS)])
        spk_learn = np.median(np.array(props), 0)
        spk_tau = spk_learn
        # anchor-verified client reliability: mean squared disagreement between raw readings and the client's own anchors
        vrel = np.zeros(K); nk = np.zeros(K)
        for i in TR:
            arr_, x_, _, anc_ = data[('train', i)]; m_ = np.isfinite(anc_) & np.isfinite(x_)
            if m_.any(): vrel[cl_of[i]] += np.sum(((x_[m_] - anc_[m_]) / ANC_SD[np.where(m_)[1]]) ** 2); nk[cl_of[i]] += m_.sum()
        vrel = vrel / np.maximum(nk, 1)
        agg_rows.append({'rate': rate, 'seed': seed, 'degraded': sorted(degraded), **{'v_client%d' % (k + 1): float(vrel[k]) for k in range(K)},
                         **{'spike_tau_%s' % S[j]: float(spk_learn[j]) for j in range(NS)}})
        recon_models = []
        Zs = np.vstack([(data[('train', i)][1] - CEN) / SCL for i in TR]); okr = np.all(np.isfinite(Zs), 1)
        for j in range(NS):
            o = [k for k in range(NS) if k != j]; A = np.column_stack([Zs[okr][:, o], np.ones(okr.sum())])
            sol = np.linalg.lstsq(A.T @ A + 1e-2 * np.eye(A.shape[1]), A.T @ Zs[okr][:, j], rcond=None)[0]
            recon_models.append((sol[:-1], sol[-1]))
        tauT, tauS = [], []
        for k in range(K):
            rT, rS = [], []
            for i in TR:
                if cl_of[i] != k: continue
                z = (data[('train', i)][1] - CEN) / SCL; lv = pd.DataFrame(z).ffill().shift(1).to_numpy()
                rT.append(np.abs(z - lv))
                rS.append(np.column_stack([np.abs(z[:, j] - (np.where(np.isfinite(z[:, [q for q in range(NS) if q != j]]), z[:, [q for q in range(NS) if q != j]], 0) @ recon_models[j][0] + recon_models[j][1])) for j in range(NS)]))
            tauT.append(np.nanpercentile(np.vstack(rT), 97.5, axis=0)); tauS.append(np.nanpercentile(np.vstack(rS), 97.5, axis=0))
        tauT, tauS = np.median(tauT, 0), np.median(tauS, 0)
        llsum = np.zeros((len(Qg), NS))
        for qi, qrel in enumerate(Qg):
            q = qrel * ANC_SD ** 2
            for i in TR:
                _, x, _, anc = data[('train', i)]
                xs, _ = spike_layer(x, spk_tau)
                llsum[qi] += anchor_layer(xs, anc, q)[3]
        qfed = Qg[np.argmax(llsum, 0)] * ANC_SD ** 2; qloc = 0.03 * ANC_SD ** 2
        prior_rows.append({'rate': rate, 'seed': seed, **{'q_rel_' + S[j]: float(Qg[np.argmax(llsum[:, j])]) for j in range(NS)}})

        def process(method, arr, x, anc):
            if method == 'Clean data (oracle)': return arr, None, np.zeros_like(x, bool)
            if method in ('FedAvg (no correction)', 'FedAvg + anchor-verified aggregation'): return x, None, np.zeros_like(x, bool)
            if method == 'SC-FedRC (reference-free)':
                y, fl = recon_layer(x, recon_models, tauT, tauS); return y, None, fl
            if method == 'Last-anchor offset': return last_anchor_offset(x, anc), None, np.zeros_like(x, bool)
            if method in ('RA-FedEM (anchoring + reliability)', 'RA-FedEM + anchor-verified aggregation'):
                y, sd_, since, _ = anchor_layer(x, anc, qfed); return y, (sd_, since, np.zeros_like(x)), np.zeros_like(x, bool)
            if method == 'RA-FedEM + fixed spike threshold':
                xs, fl = spike_layer(x, 0.35 * RANGE)
            else:
                xs, fl = spike_layer(x, spk_learn)
            y, sd_, since, _ = anchor_layer(xs, anc, qfed)
            return y, (sd_, since, fl.astype(float)), fl

        METHODS = ['FedAvg (no correction)', 'FedAvg + anchor-verified aggregation', 'SC-FedRC (reference-free)', 'Last-anchor offset',
                   'RA-FedEM (anchoring + reliability)', 'RA-FedEM + fixed spike threshold', 'RA-FedEM + learned spike threshold',
                   'RA-FedEM + anchor-verified aggregation', 'RA-FedEM full (learned spike + anchor-verified aggregation)', 'Clean data (oracle)']
        for method in METHODS:
            sets = {}; cerr = []
            for (split, i), (arr, x, ft, anc) in data.items():
                y_, rel, fl = process(method, arr, x, anc)
                F, Y, NW = windows(arr, y_, rel)
                if split == 'test' and method != 'Clean data (oracle)':
                    m_ = ft > 0
                    if m_.any(): cerr.append(np.abs((y_[m_] - arr[m_]) / SCL[np.where(m_)[1]]))
                key = (split, cl_of.get(i, -1) if split == 'train' else -1)
                sets.setdefault(key, [[], [], []])
                sets[key][0] += F; sets[key][1] += Y; sets[key][2] += NW
            res = {}
            if True:
                clients = [(np.array(sets[('train', k)][0]), np.array(sets[('train', k)][1])) for k in range(K) if ('train', k) in sets]
                d = clients[0][0].shape[1]
                wts = None
                if 'anchor-verified' in method:
                    nwin = np.array([len(c[1]) for c in clients], float); wts = nwin / np.maximum(vrel, 1.0); wts = wts / wts.sum()
                W = fedavg(clients, d, np.random.default_rng(seed), weights=wts)
                for sp in ['test', 'ext']:
                    Xs, Ys = np.array(sets[(sp, -1)][0]), np.array(sets[(sp, -1)][1])
                    res[sp] = metr(Ys, predict(W, Xs))
            for sp, (ap, au) in res.items():
                rows.append({'rate': rate, 'seed': seed, 'method': method, 'cohort': 'eICU internal' if sp == 'test' else 'MIMIC external',
                             'AUPRC': ap, 'AUROC': au, 'n_windows': len(sets[(sp, -1)][1]), 'prevalence': float(np.mean(sets[(sp, -1)][1]))})
            if cerr:
                ce_ = np.concatenate(cerr); corr_rows.append({'rate': rate, 'seed': seed, 'method': method, 'MAE_corrupted_norm': float(ce_.mean())})
        print('rate', rate, 'seed', seed, 'done', round(time.time() - t0, 1), 's')
        pd.DataFrame(rows).to_csv(os.path.join(OUT, 'E6_prediction_long.csv'), index=False)

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E6_prediction_long.csv'), index=False)
pd.DataFrame(corr_rows).to_csv(os.path.join(OUT, 'E6_correction_error.csv'), index=False)
pd.DataFrame(prior_rows).to_csv(os.path.join(OUT, 'E6_federated_prior.csv'), index=False)
pd.DataFrame(agg_rows).to_csv(os.path.join(OUT, 'E6_aggregation_and_spike.csv'), index=False)
pd.set_option('display.width', 220)
print(R.pivot_table(index='method', columns=['cohort', 'rate'], values='AUPRC', aggfunc='mean').round(3))
print(pd.DataFrame(corr_rows).pivot_table(index='method', columns='rate', values='MAE_corrupted_norm').round(3))
json.dump({'eicu_stays': len(E), 'mimic_stays': len(M), 'client_sizes': sizes.astype(int).tolist(),
           'runtime_s': round(time.time() - t0, 1)}, open(os.path.join(OUT, 'E6_info.json'), 'w'), indent=1)
zip_and_upload(OUT, 'RAFEM_E6_clinical_v2.zip')
