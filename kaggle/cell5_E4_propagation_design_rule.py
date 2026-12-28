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
# ===== RA-FedEM  Cell 5: cross-sensor anchor propagation + error-versus-interval rule (UCI Air Quality) =====
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge

OUT = os.path.join(BASE, 'rafem_results', 'E4_propagation'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()
df = pd.read_csv(os.path.join(DATA, 'AirQualityUCI.csv'), sep=';', decimal=',')
df = df.loc[:, ~df.columns.str.startswith('Unnamed')].dropna(how='all')
df['ts'] = pd.to_datetime(df['Date'] + ' ' + df['Time'], format='%d/%m/%Y %H.%M.%S')
df = df.drop(columns=['Date', 'Time']).set_index('ts').sort_index()
df = df[~df.index.duplicated()].replace(-200, np.nan)
df = df.reindex(pd.date_range(df.index[0], df.index[-1], freq='h'))
INP = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
TG = ['CO', 'NOx', 'NO2']; TC = {'CO': 'CO(GT)', 'NOx': 'NOx(GT)', 'NO2': 'NO2(GT)'}
X = df[INP].to_numpy(float); n = len(df); CAL = 720; cal = np.arange(CAL)
blocks = np.array_split(np.arange(CAL, n), 4)
Z = (X - np.nanmean(X[cal], 0)) / np.nanstd(X[cal], 0); okZ = np.all(np.isfinite(Z), 1)

# static calibration per target, in standardised units: r~ = (r - mf)/s, g~ = (f - mf)/s
G, Rr, SC = {}, {}, {}
for t in TG:
    r = df[TC[t]].to_numpy(float); m = okZ[cal] & np.isfinite(r[cal])
    mdl = Ridge(alpha=1.0).fit(Z[cal][m], r[cal][m])
    f = np.full(n, np.nan); f[okZ] = mdl.predict(Z[okZ])
    res = r[cal][m] - mdl.predict(Z[cal][m]); s = float(np.std(res)); mf = float(np.mean(mdl.predict(Z[cal][m])))
    G[t] = (f - mf) / s; Rr[t] = (r - mf) / s; SC[t] = (mf, s)

def kf_joint(gs, rs_, anchors, Q, Rn, P0, return_var=False):
    """Joint Kalman over targets. State = [a_1, b_1, ..., a_K, b_K]; r~_k = a_k + b_k g~_k + e_k.
    gs, rs_: (T, K) arrays; anchors: (T, K) bool (which target is referenced at which hour).
    Q: (2K, 2K) per-hour process covariance (cross-target terms propagate an anchor of one target to the others)."""
    T, K = gs.shape; x = np.zeros(2 * K); x[1::2] = 1.0; P = P0.copy(); last = 0
    pred = np.full((T, K), np.nan); var = np.full((T, K), np.nan)
    for t in range(T):
        if not np.all(np.isfinite(gs[t])): continue
        P = P + Q * (t - last); last = t
        for k in range(K):
            h = np.zeros(2 * K); h[2 * k] = 1; h[2 * k + 1] = gs[t, k]
            pred[t, k] = h @ x; var[t, k] = h @ P @ h + Rn[k]
        for k in np.where(anchors[t] & np.isfinite(rs_[t]))[0]:
            h = np.zeros(2 * K); h[2 * k] = 1; h[2 * k + 1] = gs[t, k]
            Sv = h @ P @ h + Rn[k]; Kg = P @ h / Sv
            x = x + Kg * (rs_[t, k] - h @ x); P = P - np.outer(Kg, h @ P)
    return (pred, var) if return_var else pred

# per-target drift settings (grid, one-step likelihood with anchors every 6 h on the training clients)
def ll_single(g, r, qa, qb, rn, p0):
    Q = np.diag([qa, qb]); P0 = np.diag([p0, 0.05 * p0]); anc = np.zeros((len(g), 1), bool); anc[::6] = True
    pr, va = kf_joint(g[:, None], r[:, None], anc, Q, [rn], P0, True)
    m = anc[:, 0] & np.isfinite(r) & np.isfinite(pr[:, 0])
    e = r[m] - pr[m, 0]; v = va[m, 0]
    return float(np.sum(-0.5 * (np.log(2 * np.pi * v) + e * e / v)))

GRID = [(qa, qb, rn, p0) for qa in [1e-4, 1e-3, 1e-2, 1e-1] for qb in [1e-6, 1e-5, 1e-4, 1e-3]
        for rn in [0.5, 1.0, 2.0] for p0 in [0.1, 1.0]]
rows, corr_rows, theory_rows = [], [], []
LLC = {}
for k, b in enumerate(blocks):
    trn = [bb for j, bb in enumerate(blocks) if j != k]          # leave-one-client-out federated prior
    par = {}
    for t in TG:
        tot = np.zeros(len(GRID))
        for j in range(4):                                       # each client shares its grid log-likelihoods; server sums
            if j == k: continue
            if (j, t) not in LLC: LLC[(j, t)] = np.array([ll_single(G[t][blocks[j]], Rr[t][blocks[j]], *gp) for gp in GRID])
            tot += LLC[(j, t)]
        par[t] = GRID[int(np.argmax(tot))]
    # federated drift correlation across targets: weekly gain/offset refits on training clients,
    # clients share sums of products of weekly increments (21 numbers), server forms the correlation
    inc = {'a': [], 'b': []}
    for bb in trn:
        W = []
        for w0 in range(0, len(bb) - 168, 168):
            idx = bb[w0:w0 + 168]; th = []
            for t in TG:
                m = np.isfinite(G[t][idx]) & np.isfinite(Rr[t][idx])
                if m.sum() < 48: th = None; break
                A = np.column_stack([np.ones(m.sum()), G[t][idx][m]])
                th += list(np.linalg.lstsq(A, Rr[t][idx][m], rcond=None)[0])
            W.append(th)
        for w1, w2 in zip(W[:-1], W[1:]):
            if w1 is not None and w2 is not None:
                d = np.array(w2) - np.array(w1); inc['a'].append(d[0::2]); inc['b'].append(d[1::2])
    Ca = np.corrcoef(np.array(inc['a']).T); Cb = np.corrcoef(np.array(inc['b']).T)
    Ca, Cb = np.nan_to_num(Ca), np.nan_to_num(Cb); np.fill_diagonal(Ca, 1); np.fill_diagonal(Cb, 1)
    corr_rows.append({'client': k + 1, **{'a_corr_%s_%s' % (TG[i], TG[j]): float(Ca[i, j]) for i in range(3) for j in range(i + 1, 3)},
                      **{'b_corr_%s_%s' % (TG[i], TG[j]): float(Cb[i, j]) for i in range(3) for j in range(i + 1, 3)},
                      'n_weekly_increments': len(inc['a'])})
    sa = np.sqrt([par[t][0] for t in TG]); sb = np.sqrt([par[t][1] for t in TG])
    Qind = np.zeros((6, 6)); Qjoint = np.zeros((6, 6))
    for i in range(3):
        Qind[2 * i, 2 * i] = sa[i] ** 2; Qind[2 * i + 1, 2 * i + 1] = sb[i] ** 2
        for j in range(3):
            Qjoint[2 * i, 2 * j] = Ca[i, j] * sa[i] * sa[j]; Qjoint[2 * i + 1, 2 * j + 1] = Cb[i, j] * sb[i] * sb[j]
    ev = np.linalg.eigvalsh(Qjoint); Qjoint += np.eye(6) * max(0, -ev.min() + 1e-12)
    P0 = np.diag(sum([[par[t][3], 0.05 * par[t][3]] for t in TG], []))
    P0j = P0.copy()
    Rn = [par[t][2] for t in TG]
    gs = np.column_stack([G[t][b] for t in TG]); rr = np.column_stack([Rr[t][b] for t in TG])
    okev = np.all(np.isfinite(gs), 1)
    for B in [6, 12, 24, 48, 96, 168]:
        for seed in range(6):
            ph = (seed * 7) % B
            for scheme in ['synchronous', 'rotating', 'CO only']:
                anc = np.zeros(gs.shape, bool)
                if scheme == 'synchronous': anc[ph::B, :] = True
                elif scheme == 'rotating':
                    for j in range(3): anc[(ph + j * B // 3)::B, j] = True
                else: anc[ph::B, 0] = True
                for meth, Q in [('Independent anchoring', Qind), ('Joint anchoring (cross-sensor propagation)', Qjoint)]:
                    pr, va = kf_joint(gs, rr, anc, Q, Rn, P0, True)
                    for j, t in enumerate(TG):
                        m = okev & np.isfinite(rr[:, j]) & ~anc[:, j]
                        e = (pr[m, j] - rr[m, j]) * SC[t][1]
                        rows.append({'client': k + 1, 'budget_h': B, 'seed': seed, 'scheme': scheme, 'method': meth, 'target': t,
                                     'MAE': float(np.mean(np.abs(e))), 'RMSE': float(np.sqrt(np.mean(e * e))),
                                     'pred_RMSE_model': float(np.sqrt(np.mean(va[m, j])) * SC[t][1])})
                m0 = okev
                for j, t in enumerate(TG):
                    m = m0 & np.isfinite(rr[:, j]) & ~anc[:, j]
                    e = (gs[m, j] - rr[m, j]) * SC[t][1]
                    rows.append({'client': k + 1, 'budget_h': B, 'seed': seed, 'scheme': scheme, 'method': 'Static calibration',
                                 'target': t, 'MAE': float(np.mean(np.abs(e))), 'RMSE': float(np.sqrt(np.mean(e * e))), 'pred_RMSE_model': np.nan})
    # closed-form design rule for an offset random walk (variance q per hour), anchors every D hours with noise R:
    # posterior variance P solves P = 1/(1/(P + qD) + 1/R); mean predicted error variance between anchors = P + q(D+1)/2 + R
    for t in TG:
        qa, qb, rn, p0 = par[t]
        for D in [6, 12, 24, 48, 96, 168]:
            P = rn
            for _ in range(500): P = 1 / (1 / (P + qa * D) + 1 / rn)
            theory_rows.append({'client': k + 1, 'target': t, 'budget_h': D,
                                'closed_form_RMSE': float(np.sqrt(P + qa * (D + 1) / 2 + rn) * SC[t][1]),
                                'qa': qa, 'qb': qb, 'rn': rn})
    print('client', k + 1, 'done', round(time.time() - t0, 1), 's')

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E4_propagation_long.csv'), index=False)
pd.DataFrame(corr_rows).to_csv(os.path.join(OUT, 'E4_drift_correlation.csv'), index=False)
TH = pd.DataFrame(theory_rows); TH.to_csv(os.path.join(OUT, 'E4_design_rule.csv'), index=False)
pd.set_option('display.width', 220)
print(pd.DataFrame(corr_rows).round(2))
print(R.pivot_table(index=['scheme', 'method'], columns=['target', 'budget_h'], values='MAE').round(2))
obs = R[(R.scheme == 'synchronous') & (R.method == 'Independent anchoring')].groupby(['target', 'budget_h'])[['RMSE', 'pred_RMSE_model']].mean()
obs = obs.join(TH.groupby(['target', 'budget_h'])['closed_form_RMSE'].mean()); print(obs.round(2))
obs.to_csv(os.path.join(OUT, 'E4_design_rule_check.csv'))
json.dump({'runtime_s': round(time.time() - t0, 1)}, open(os.path.join(OUT, 'E4_info.json'), 'w'))
zip_and_upload(OUT, 'RAFEM_E4_propagation.zip')
