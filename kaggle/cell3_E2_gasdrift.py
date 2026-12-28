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
# ===== RA-FedEM  Cell 3: long-term drift of a 16-sensor array (UCI Gas Sensor Array Drift) =====
import glob, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

OUT = os.path.join(BASE, 'rafem_results', 'E2_gasdrift'); os.makedirs(OUT, exist_ok=True)
t0 = time.time()

def load_batch(p):
    ys, xs = [], []
    for line in open(p):
        line = line.strip()
        if not line: continue
        head, *feats = line.split()
        ys.append(int(head.split(';')[0]))
        v = np.zeros(128)
        for ft in feats:
            i, x = ft.split(':'); v[int(i) - 1] = float(x)
        xs.append(v)
    return np.array(xs), np.array(ys)

B = {}
for k in range(1, 11):
    B[k] = load_batch(os.path.join(DATA, 'gas_drift', 'batch%d.dat' % k))
    print('batch', k, B[k][0].shape, np.bincount(B[k][1], minlength=7)[1:])

# signed log transform tames the very different feature scales; batch 1 defines the reference space
tr = lambda x: np.sign(x) * np.log1p(np.abs(x))
X1, y1 = tr(B[1][0]), B[1][1]
mu, sd = X1.mean(0), X1.std(0) + 1e-9
st = lambda x: (tr(x) - mu) / sd
Z1 = st(B[1][0])
CL = np.arange(1, 7)
cmean = np.array([Z1[y1 == c].mean(0) if (y1 == c).any() else np.zeros(128) for c in CL])   # reference response per gas
wvar = np.mean([Z1[y1 == c].var(0) for c in CL if (y1 == c).sum() > 1], 0) + 1e-3
clf = LogisticRegression(C=1.0, max_iter=3000).fit(Z1, y1)

def kalman_track(anchor_sets, qa, qb, p0, collect_ll=False):
    """Per-feature state (alpha, beta): observed z = alpha + beta * mu_c + e, random walk between batches.
    anchor_sets: list over batches of (Z_anchor, y_anchor). Returns the (alpha, beta) used for each batch
    BEFORE its own anchors are applied (predicted) and AFTER (filtered), plus log-likelihood."""
    a = np.zeros(128); b = np.ones(128)
    Paa = np.full(128, p0); Pbb = np.full(128, p0 * 0.1); Pab = np.zeros(128)
    pred, filt, ll = [], [], 0.0
    for Za, ya in anchor_sets:
        Paa = Paa + qa; Pbb = Pbb + qb
        pred.append((a.copy(), b.copy()))
        for z, c in zip(Za, ya):
            h = cmean[c - 1]
            yhat = a + b * h; S = Paa + 2 * h * Pab + h * h * Pbb + wvar
            e = z - yhat
            if collect_ll: ll += float(np.sum(-0.5 * (np.log(2 * np.pi * S) + e * e / S)))
            Ka = (Paa + h * Pab) / S; Kb = (Pab + h * Pbb) / S
            a = a + Ka * e; b = b + Kb * e
            Paa, Pab, Pbb = Paa - Ka * (Paa + h * Pab), Pab - Ka * (Pab + h * Pbb), Pbb - Kb * (Pab + h * Pbb)
        filt.append((a.copy(), b.copy()))
    return pred, filt, ll

def correct(Z, ab):
    a, b = ab; b = np.where(np.abs(b) < 0.2, np.sign(b + 1e-12) * 0.2, b)
    return (Z - a) / b

def affine_fit(Za, ya, lam=1.0):
    """Anchored refit on the current batch only: ridge toward (alpha, beta) = (0, 1)."""
    H = cmean[ya - 1]; n_ = len(ya)
    Shh, Sh, Sz, Shz = (H * H).sum(0), H.sum(0), Za.sum(0), (H * Za).sum(0)
    A11, A12, A22 = n_ + lam, Sh, Shh + lam
    r1, r2 = Sz, Shz + lam
    det = A11 * A22 - A12 * A12
    return (r1 * A22 - A12 * r2) / det, (A11 * r2 - A12 * r1) / det

GRID = [(qa, qb, p0) for qa in [1e-3, 1e-2, 1e-1, 1.0] for qb in [1e-4, 1e-3, 1e-2, 1e-1] for p0 in [0.1, 1.0]]
rows = []
for m in [1, 2, 5]:
    for seed in range(10):
        rng = np.random.default_rng(1000 * m + seed)
        anchors, rest = {}, {}
        for k in range(2, 11):
            Zk = st(B[k][0]); yk = B[k][1]; idx = []
            for c in CL:
                ic = np.where(yk == c)[0]
                if len(ic) > m: idx += list(rng.choice(ic, m, replace=False))
            idx = np.array(idx, int); msk = np.ones(len(yk), bool); msk[idx] = False
            anchors[k] = (Zk[idx], yk[idx]); rest[k] = (Zk[msk], yk[msk])
        # drift dynamics chosen on batch 2 anchors only (one-step-ahead likelihood); batches 3-10 are the test
        best = max(GRID, key=lambda g: kalman_track([anchors[2]], *g, collect_ll=True)[2])
        pred, filt, _ = kalman_track([anchors[k] for k in range(2, 11)], *best)
        seenZ, seenY = [Z1], [y1]
        for i, k in enumerate(range(2, 11)):
            Zr, yr = rest[k]; Za, ya = anchors[k]
            P = {}
            P['No compensation'] = clf.predict(Zr)
            zs = (Zr - Zr.mean(0)) / (Zr.std(0) + 1e-9)          # reference-free: per-batch standardisation
            P['Reference-free normalisation'] = clf.predict(zs)
            P['Anchored refit, current batch'] = clf.predict(correct(Zr, affine_fit(Za, ya)))
            P['Anchoring, carried forward (no update)'] = clf.predict(correct(Zr, pred[i]))
            P['RA-FedEM tracking'] = clf.predict(correct(Zr, filt[i]))
            seenZ.append(Za); seenY.append(ya)
            ft = LogisticRegression(C=1.0, max_iter=3000).fit(np.vstack(seenZ), np.concatenate(seenY))
            P['Classifier retrained with anchors'] = ft.predict(Zr)
            Zall, yall = st(B[k][0]), B[k][1]
            P['Oracle affine (all labels)'] = clf.predict(correct(Zr, affine_fit(Zall, yall, lam=1e-3)))
            for mn, pr in P.items():
                rows.append({'anchors_per_gas': m, 'seed': seed, 'batch': k, 'method': mn,
                             'accuracy': float(np.mean(pr == yr)), 'n_test': int(len(yr)),
                             'q_alpha': best[0], 'q_beta': best[1], 'p0': best[2]})
    print('anchors per gas', m, 'done', round(time.time() - t0, 1), 's')

R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, 'E2_accuracy_long.csv'), index=False)
test = R[R.batch >= 3]
summ = test.groupby(['anchors_per_gas', 'method'])['accuracy'].agg(['mean', 'std']).reset_index()
summ.to_csv(os.path.join(OUT, 'E2_summary.csv'), index=False)
R.groupby(['anchors_per_gas', 'batch', 'method'])['accuracy'].mean().reset_index().to_csv(os.path.join(OUT, 'E2_by_batch.csv'), index=False)
pd.set_option('display.width', 200)
print(summ.pivot_table(index='method', columns='anchors_per_gas', values='mean').round(3))
json.dump({'batches': {k: int(len(B[k][1])) for k in B}, 'runtime_s': round(time.time() - t0, 1)},
          open(os.path.join(OUT, 'E2_info.json'), 'w'), indent=1)
zip_and_upload(OUT, 'RAFEM_E2_gasdrift.zip')
