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
# ===== RA-FedEM  Cell 6: anchors that update the classifier, low-rank drift tracking (UCI Gas Sensor Array Drift) =====
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

OUT = os.path.join(BASE, 'rafem_results', 'E5_gas_v2'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()

def load_batch(p):
    ys, xs = [], []
    for line in open(p):
        line = line.strip()
        if not line: continue
        head, *feats = line.split(); ys.append(int(head.split(';')[0])); v = np.zeros(128)
        for ft in feats:
            i, x = ft.split(':'); v[int(i) - 1] = float(x)
        xs.append(v)
    return np.array(xs), np.array(ys)

B = {k: load_batch(os.path.join(DATA, 'gas_drift', 'batch%d.dat' % k)) for k in range(1, 11)}
tr = lambda x: np.sign(x) * np.log1p(np.abs(x))
mu, sd = tr(B[1][0]).mean(0), tr(B[1][0]).std(0) + 1e-9
st = lambda x: (tr(x) - mu) / sd
Z1, y1 = st(B[1][0]), B[1][1]; CL = np.arange(1, 7)
cmean = np.array([Z1[y1 == c].mean(0) for c in CL])
LR = lambda: LogisticRegression(C=1.0, max_iter=3000)
clf1 = LR().fit(Z1, y1)
norm = lambda Z: (Z - Z.mean(0)) / (Z.std(0) + 1e-9)

def lowrank_track(anchor_list, r, q, Rn):
    """Drift of the whole array lies in a low-dimensional subspace: z = mu_c + U beta + e.
    U is re-estimated causally (PCA of anchor residuals seen so far); beta is tracked by a Kalman filter
    across batches, so every anchor informs all 128 features. Returns beta (filtered) per batch and U."""
    res_seen = []; beta = np.zeros(r); P = np.eye(r); out = []
    for Za, ya in anchor_list:
        E = Za - cmean[ya - 1]; res_seen.append(E)
        Ein = np.vstack(res_seen); Ein = Ein - 0 * Ein.mean(0)
        U = np.linalg.svd(Ein, full_matrices=False)[2][:r].T            # 128 x r
        P = P + q * np.eye(r)
        for e in E:
            S = U @ P @ U.T + Rn * np.eye(128)
            Kg = P @ U.T @ np.linalg.inv(S)
            beta = beta + Kg @ (e - U @ beta); P = P - Kg @ U @ P
        out.append((U.copy(), beta.copy()))
    return out

rows = []
for m in [1, 2, 5]:
    for seed in range(10):
        rng = np.random.default_rng(1000 * m + seed)
        anc, rest = {}, {}
        for k in range(2, 11):
            Zk = st(B[k][0]); yk = B[k][1]; idx = []
            for c in CL:
                ic = np.where(yk == c)[0]
                if len(ic) > m: idx += list(rng.choice(ic, m, replace=False))
            idx = np.array(idx, int); msk = np.ones(len(yk), bool); msk[idx] = False
            anc[k] = (Zk[idx], yk[idx]); rest[k] = (Zk[msk], yk[msk])
        trk = lowrank_track([anc[k] for k in range(2, 11)], r=3, q=1.0, Rn=1.0)
        seen = []                                        # (batch, Z_anchor, y_anchor)
        for i, k in enumerate(range(2, 11)):
            Zr, yr = rest[k]; Za, ya = anc[k]; seen.append((k, Za, ya)); U, beta = trk[i]
            P = {}
            P['No compensation'] = clf1.predict(Zr)
            P['Reference-free normalisation'] = clf1.predict(norm(Zr))
            # anchors update the classifier
            Xa = np.vstack([Z1] + [s[1] for s in seen]); Ya = np.concatenate([y1] + [s[2] for s in seen])
            P['Retrain with all anchors'] = LR().fit(Xa, Ya).predict(Zr)
            for lam in [0.5, 1.0]:                                 # drift-aware forgetting: older anchors count less
                w = np.concatenate([np.full(len(y1), np.exp(-lam * (k - 1)))] + [np.full(len(s[2]), np.exp(-lam * (k - s[0]))) for s in seen])
                P['Retrain, drift-aware forgetting (lambda=%.1f)' % lam] = LR().fit(Xa, Ya, sample_weight=w).predict(Zr)
            # low-rank drift tracking: correct features, then classify with the batch-1 model or retrain on corrected anchors
            corr = lambda Z, U_=U, b_=beta: Z - U_ @ b_
            P['Low-rank drift tracking'] = clf1.predict(corr(Zr))
            Xc = np.vstack([Z1] + [corr(s[1], trk[s[0] - 2][0], trk[s[0] - 2][1]) for s in seen])
            P['RA-FedEM: low-rank tracking + retraining'] = LR().fit(Xc, Ya).predict(corr(Zr))
            # reference-free normalisation of each batch, then retrain on normalised anchors
            Xn = np.vstack([norm(Z1)] + [(s[1] - st(B[s[0]][0]).mean(0)) / (st(B[s[0]][0]).std(0) + 1e-9) for s in seen])
            Zrn = (Zr - st(B[k][0]).mean(0)) / (st(B[k][0]).std(0) + 1e-9)
            P['Normalisation + retraining'] = LR().fit(Xn, Ya).predict(Zrn)
            Xcn = np.vstack([norm(Z1)] + [(corr(s[1], trk[s[0] - 2][0], trk[s[0] - 2][1]) - st(B[s[0]][0]).mean(0)) / (st(B[s[0]][0]).std(0) + 1e-9) for s in seen])
            P['RA-FedEM: normalisation + tracking + retraining'] = LR().fit(Xcn, Ya).predict((corr(Zr) - st(B[k][0]).mean(0)) / (st(B[k][0]).std(0) + 1e-9))
            for mn, pr in P.items():
                rows.append({'anchors_per_gas': m, 'seed': seed, 'batch': k, 'method': mn, 'accuracy': float(np.mean(pr == yr))})
    print('anchors per gas', m, 'done', round(time.time() - t0, 1), 's')

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E5_accuracy_long.csv'), index=False)
summ = R[R.batch >= 3].groupby(['anchors_per_gas', 'method'])['accuracy'].agg(['mean', 'std']).reset_index()
summ.to_csv(os.path.join(OUT, 'E5_summary.csv'), index=False)
R.groupby(['anchors_per_gas', 'batch', 'method'])['accuracy'].mean().reset_index().to_csv(os.path.join(OUT, 'E5_by_batch.csv'), index=False)
pd.set_option('display.width', 200)
print(summ.pivot_table(index='method', columns='anchors_per_gas', values='mean').round(3))
json.dump({'runtime_s': round(time.time() - t0, 1)}, open(os.path.join(OUT, 'E5_info.json'), 'w'))
zip_and_upload(OUT, 'RAFEM_E5_gas_v2.zip')
