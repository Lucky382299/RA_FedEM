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
# ===== RA-FedEM  Cell 2: real sensor drift with reference labels (UCI Air Quality) =====
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

OUT = os.path.join(BASE, 'rafem_results', 'E1_airquality'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()

# ---------- load ----------
df = pd.read_csv(os.path.join(DATA, 'AirQualityUCI.csv'), sep=';', decimal=',')
df = df.loc[:, ~df.columns.str.startswith('Unnamed')].dropna(how='all')
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S')
df = df.drop(columns=['Date', 'Time']).set_index('ts').sort_index()
df = df[~df.index.duplicated()].replace(-200, np.nan)
df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq='h'))
INP = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
TGT = {'CO': 'CO(GT)', 'NOx': 'NOx(GT)', 'NO2': 'NO2(GT)'}
X = df[INP].to_numpy(float); n = len(df)
print('hours', n, 'from', df.index[0], 'to', df.index[-1])

CAL = 30 * 24                                    # first 30 days: co-location calibration
cal = np.arange(CAL)
rest = np.arange(CAL, n)
blocks = np.array_split(rest, 4)                 # four consecutive periods = four emulated clients
mu, sd = np.nanmean(X[cal], 0), np.nanstd(X[cal], 0)
Z = (X - mu) / sd

# ---------- reference-free layer (two-view reconstruction, consensus thresholds) ----------
okc = np.all(np.isfinite(Z[cal]), 1)
cross = []
for j in range(len(INP)):
    o = [k for k in range(len(INP)) if k != j]
    cross.append((o, Ridge(alpha=1.0).fit(Z[cal][okc][:, o], Z[cal][okc][:, j])))
ar = []
for j in range(len(INP)):
    a = np.column_stack([Z[cal[2:] - 1, j], Z[cal[2:] - 2, j]]); y = Z[cal[2:], j]
    m = np.all(np.isfinite(a), 1) & np.isfinite(y)
    ar.append(Ridge(alpha=1.0).fit(a[m], y[m]))

def views(Zs):
    T = np.full_like(Zs, np.nan); S = np.full_like(Zs, np.nan)
    for j in range(Zs.shape[1]):
        a = np.column_stack([np.r_[np.nan, Zs[:-1, j]], np.r_[np.nan, np.nan, Zs[:-2, j]]])
        m = np.all(np.isfinite(a), 1); T[m, j] = ar[j].predict(a[m])
        o, mdl = cross[j]; b = Zs[:, o]; m = np.all(np.isfinite(b), 1); S[m, j] = mdl.predict(b[m])
    return T, S

VT, VS = views(Z)
RT, RS = np.abs(Z - VT), np.abs(Z - VS)
# each client proposes 97.5th percentiles from its first 10% of hours; server takes the median
tauT = np.median([np.nanpercentile(RT[b[:len(b) // 10]], 97.5, axis=0) for b in blocks], 0)
tauS = np.median([np.nanpercentile(RS[b[:len(b) // 10]], 97.5, axis=0) for b in blocks], 0)
flagT, flagS = RT > tauT, RS > tauS
Zc = Z.copy()
Zc[flagT] = VT[flagT]
m2 = flagS & ~flagT; Zc[m2] = VS[m2]
# spike layer used inside RA-FedEM: temporal view only, stricter consensus threshold (99.5th pct)
tauSp = np.median([np.nanpercentile(RT[b[:len(b) // 10]], 99.5, axis=0) for b in blocks], 0)
flagSp = RT > tauSp
Zsp = Z.copy(); Zsp[flagSp] = VT[flagSp]
rf_score = np.nanmax(np.column_stack([RT / tauT, RS / tauS]), 1)
print('reference-free flag rate', round(np.nanmean(flagT | flagS), 4), '| spike-layer flag rate', round(np.nanmean(flagSp), 4))

# ---------- static multi-sensor calibration on the first 30 days ----------
def kalman_grid(g, r, anchors, mf, s2, QA, QB, P0S, RS_, return_pred=False):
    """Vectorised Kalman over a grid of (qa,qb,p0,rs). State theta=(a,b): r = a + b*g + e.
    Predicts every hour from past anchors only; updates at anchor hours. Returns summed
    one-step-ahead log-likelihood at anchors (and predictions/variances if asked, grid size 1)."""
    G = len(QA)
    a = np.full(G, mf); b = np.ones(G)
    Paa = P0S * s2; Pbb = P0S * 0.05; Pab = np.zeros(G)
    ll = np.zeros(G); last = 0
    isA = np.zeros(len(g), bool); isA[anchors] = True
    pred = np.full(len(g), np.nan) if return_pred else None
    var = np.full(len(g), np.nan) if return_pred else None
    for t in range(len(g)):
        if not np.isfinite(g[t]):
            continue
        dt = t - last; last = t
        Paa = Paa + QA * dt; Pbb = Pbb + QB * dt
        h = g[t]
        yhat = a + b * h
        S = Paa + 2 * h * Pab + h * h * Pbb + RS_ * s2
        if return_pred:
            pred[t] = yhat[0]; var[t] = S[0]
        if isA[t] and np.isfinite(r[t]):
            e = r[t] - yhat
            ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S)
            Ka = (Paa + h * Pab) / S; Kb = (Pab + h * Pbb) / S
            a = a + Ka * e; b = b + Kb * e
            Paa2 = Paa - Ka * (Paa + h * Pab)
            Pab2 = Pab - Ka * (Pab + h * Pbb)
            Pbb2 = Pbb - Kb * (Pab + h * Pbb)
            Paa, Pab, Pbb = Paa2, Pab2, Pbb2
    return (ll, pred, var) if return_pred else ll

qa_g = np.array([1e-5, 1e-4, 1e-3, 1e-2, 1e-1]); qb_g = np.array([1e-7, 1e-6, 1e-5, 1e-4, 1e-3])
p0_g = np.array([0.1, 1.0, 10.0]); rs_g = np.array([0.5, 1.0, 2.0])
GQ = np.array(np.meshgrid(qa_g, qb_g, p0_g, rs_g, indexing='ij')).reshape(4, -1)
DEFAULT = (1e-3, 1e-5, 1.0, 1.0)                 # untuned prior used without federation
BUDGETS = [6, 12, 24, 48, 96, 168]; SEEDS = 10
rows, det_rows, hp_rows, secagg_rows = [], [], [], []
example = None

for tname, tcol in TGT.items():
    r = df[tcol].to_numpy(float)
    okfit = np.all(np.isfinite(Z[cal]), 1) & np.isfinite(r[cal])
    cal_m = Ridge(alpha=1.0).fit(Z[cal][okfit], r[cal][okfit])
    okall = np.all(np.isfinite(Z), 1); okallc = np.all(np.isfinite(Zc), 1); okallsp = np.all(np.isfinite(Zsp), 1)
    f = np.full(n, np.nan); f[okall] = cal_m.predict(Z[okall])
    fc = np.full(n, np.nan); fc[okallc] = cal_m.predict(Zc[okallc])
    fsp = np.full(n, np.nan); fsp[okallsp] = cal_m.predict(Zsp[okallsp])
    res_cal = r[cal][okfit] - cal_m.predict(Z[cal][okfit])
    s2 = float(np.var(res_cal)); rsd = 1.4826 * np.median(np.abs(res_cal - np.median(res_cal)))
    mf = float(np.mean(cal_m.predict(Z[cal][okfit])))
    fault = np.abs(f - r) > 3 * rsd                  # real fault: calibrated sensor disagrees with reference
    g_raw, g_sp = f - mf, fsp - mf
    hampel = np.abs(f - pd.Series(f).rolling(7, center=False, min_periods=3).median().to_numpy())

    # federated prior: each client shares its grid log-likelihood (anchors every 6 h); server sums
    llc = {}
    for k, b in enumerate(blocks):
        anc = np.arange(0, len(b), 6)
        llc[k] = kalman_grid(g_sp[b], r[b], anc, mf, s2, GQ[0] * s2, GQ[1], GQ[2], GQ[3])
    # secure aggregation check: pairwise masks cancel in the sum
    rng = np.random.default_rng(7)
    masks = {(i, j): rng.normal(0, 1e6, GQ.shape[1]) for i in range(4) for j in range(i + 1, 4)}
    masked = [llc[k] + sum(masks[(k, j)] for j in range(k + 1, 4)) - sum(masks[(i, k)] for i in range(k))
              for k in range(4)]
    secagg_rows.append({'target': tname, 'max_abs_diff': float(np.max(np.abs(sum(masked) - sum(llc.values())))),
                        'numbers_shared_per_client': int(GQ.shape[1])})

    for k, b in enumerate(blocks):
        tot = sum(llc[j] for j in range(4) if j != k)        # leave-one-client-out: prior from the other clients
        gi = int(np.argmax(tot)); fed = tuple(GQ[:, gi])
        hp_rows.append({'target': tname, 'client': k + 1, 'qa_rel': fed[0], 'qb': fed[1], 'p0': fed[2], 'rs': fed[3]})
        ev_all = np.where(np.isfinite(f[b]) & np.isfinite(r[b]) & np.isfinite(fc[b]) & np.isfinite(fsp[b]))[0]
        # oracle: gain/offset refit on all reference hours of the period (not causal)
        A = np.column_stack([np.ones(len(ev_all)), g_raw[b][ev_all]])
        th = np.linalg.lstsq(A, r[b][ev_all], rcond=None)[0]
        oracle = th[0] + th[1] * g_raw[b]
        for B in BUDGETS:
            phases = np.random.default_rng(100 + B).choice(B, size=min(SEEDS, B), replace=False)
            for s, ph in enumerate(phases):
                anc = np.arange(ph, len(b), B)
                anc = anc[np.isfinite(r[b][anc]) & np.isfinite(g_raw[b][anc])]
                isA = np.zeros(len(b), bool); isA[anc] = True
                ev = ev_all[~isA[ev_all]]
                P = {}
                P['Static calibration'] = f[b]
                P['Reference-free (SC-FedRC)'] = fc[b]
                # last-anchor offset carried forward
                lo = np.full(len(b), np.nan); off = 0.0
                for t in range(len(b)):
                    lo[t] = f[b][t] + off
                    if isA[t]: off = r[b][t] - f[b][t]
                P['Last-anchor offset'] = lo
                # anchored gain/offset refit without drift model (Q = 0)
                P['Anchored refit (Q=0)'] = kalman_grid(g_raw[b], r[b], anc, mf, s2, np.array([0.0]), np.array([0.0]),
                                                        np.array([10.0]), np.array([1.0]), True)[1]
                # anchoring layer only, untuned local prior
                P['Anchoring only, local prior'] = kalman_grid(g_raw[b], r[b], anc, mf, s2, np.array([DEFAULT[0] * s2]),
                                                               np.array([DEFAULT[1]]), np.array([DEFAULT[2]]),
                                                               np.array([DEFAULT[3]]), True)[1]
                _, pa, va = kalman_grid(g_raw[b], r[b], anc, mf, s2, np.array([fed[0] * s2]), np.array([fed[1]]),
                                        np.array([fed[2]]), np.array([fed[3]]), True)
                P['Anchoring only, federated prior'] = pa
                _, ph_, vh = kalman_grid(g_sp[b], r[b], anc, mf, s2, np.array([fed[0] * s2]), np.array([fed[1]]),
                                         np.array([fed[2]]), np.array([fed[3]]), True)
                P['RA-FedEM (hybrid)'] = ph_
                P['Oracle refit'] = oracle
                for mname, pr in P.items():
                    e = pr[ev] - r[b][ev]
                    rows.append({'target': tname, 'client': k + 1, 'budget_h': B, 'seed': s, 'method': mname,
                                 'n_anchors': int(isA.sum()), 'n_eval': int(np.isfinite(e).sum()),
                                 'MAE': float(np.nanmean(np.abs(e))), 'RMSE': float(np.sqrt(np.nanmean(e * e))),
                                 'MAE_fault': float(np.nanmean(np.abs(e[fault[b][ev]]))) if fault[b][ev].any() else np.nan})
                if B == 24 and s == 0:
                    y = fault[b][ev].astype(int)
                    if 0 < y.sum() < len(y):
                        sc = {'Reference-free residual (SC-FedRC)': rf_score[b][ev],
                              'Hampel filter on calibrated output': hampel[b][ev],
                              'Anchored refit (Q=0)': np.abs(P['Anchored refit (Q=0)'][ev] - f[b][ev]),
                              'RA-FedEM drift estimate': np.abs(ph_[ev] - f[b][ev]) / np.sqrt(vh[ev])}
                        for dn, v in sc.items():
                            m = np.isfinite(v)
                            det_rows.append({'target': tname, 'client': k + 1, 'detector': dn,
                                             'AUROC': float(roc_auc_score(y[m], v[m])), 'fault_rate': float(y.mean())})
                    if tname == 'CO' and k == 1:
                        example = pd.DataFrame({'time': df.index[b], 'reference': r[b], 'static': f[b],
                                                'reference_free': fc[b], 'ra_fedem': ph_, 'ra_var': vh,
                                                'anchor': isA, 'fault': fault[b]})
    print(tname, 'done', round(time.time() - t0, 1), 's')

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E1_errors_long.csv'), index=False)
pd.DataFrame(det_rows).to_csv(os.path.join(OUT, 'E1_detection_auroc.csv'), index=False)
pd.DataFrame(hp_rows).to_csv(os.path.join(OUT, 'E1_federated_prior.csv'), index=False)
pd.DataFrame(secagg_rows).to_csv(os.path.join(OUT, 'E1_secure_aggregation.csv'), index=False)
if example is not None: example.to_csv(os.path.join(OUT, 'E1_example_CO_client2_24h.csv'), index=False)
summ = R.groupby(['target', 'budget_h', 'method'])['MAE'].agg(['mean', 'std']).reset_index()
summ.to_csv(os.path.join(OUT, 'E1_summary.csv'), index=False)
pd.set_option('display.width', 200)
print(summ[summ.budget_h.isin([24, 168])].pivot_table(index='method', columns=['target', 'budget_h'], values='mean').round(3))
print(pd.DataFrame(det_rows).groupby('detector')['AUROC'].mean().round(3))
json.dump({'hours': int(n), 'calibration_hours': CAL, 'clients': [int(len(b)) for b in blocks],
           'flag_rate_reference_free': float(np.nanmean(flagT | flagS)), 'flag_rate_spike_layer': float(np.nanmean(flagSp)), 'runtime_s': round(time.time() - t0, 1)},
          open(os.path.join(OUT, 'E1_info.json'), 'w'), indent=1)
zip_and_upload(OUT, 'RAFEM_E1_airquality.zip')
