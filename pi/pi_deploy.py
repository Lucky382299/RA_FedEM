# ===== RA-FedEM  E9: real edge deployment on a Raspberry Pi (or several) =====
# One aggregation server + 4 site clients talking over real TCP sockets. Each client:
#   1. agrees pairwise keys with every other client (Diffie-Hellman, RFC 3526 2048-bit group),
#   2. sends its spike-threshold percentiles (federated consensus threshold),
#   3. sends its drift-prior log-likelihood grid as a fixed-point vector hidden by pairwise masks (mod 2^64);
#      the server only ever sees the sum, and if a client drops out the survivors send the mask terms they
#      shared with it so the sum over the survivors is still exact,
#   4. streams its own year segment of UCI Air Quality hour by hour through the spike layer and the
#      reference-anchored Kalman filter (adaptive drift + adaptive conformal band), requesting reference readings
#      from the reference service over the network (probe-split scheduling).
# Everything needs only Python 3 + numpy:   sudo apt install python3-numpy
#
# Run everything on one Pi (default, 4 clients as separate processes):
#     python3 pi_deploy.py
# Same, but one client drops out during secure aggregation (tests recovery):
#     python3 pi_deploy.py --drop 4
# Several devices: on the server (laptop or Pi)   python3 pi_deploy.py --role server
#                  on each Pi                     python3 pi_deploy.py --role client --id 1 --server 192.168.1.20
# Output: folder rafem_pi_deploy/ and rafem_pi_deploy.zip  -> send the zip back.
import argparse, base64, csv, hashlib, io, json, os, platform, resource, secrets, socket, struct, sys, threading
import time, urllib.request, zipfile, multiprocessing as mp
from datetime import datetime
import numpy as np

URL = 'https://archive.ics.uci.edu/static/public/360/air+quality.zip'
INP = ['PT08.S1(CO)', 'PT08.S2(NMHC)', 'PT08.S3(NOx)', 'PT08.S4(NO2)', 'PT08.S5(O3)', 'T', 'RH', 'AH']
TC = {'CO': 'CO(GT)', 'NOx': 'NOx(GT)', 'NO2': 'NO2(GT)'}
CAL, NCLI, HIST = 720, 4, 540            # calibration hours, sites, history hours per site used for the prior
GRID = [(qa, qb, rn, p0) for qa in [1e-4, 1e-3, 1e-2, 1e-1] for qb in [1e-6, 1e-5, 1e-4, 1e-3]
        for rn in [0.5, 1.0, 2.0] for p0 in [0.1, 1.0]]
ALPHA, GAMMA, RHO = 0.10, 0.05, 0.2
Z90 = 1.6448536269514722
FX = 2 ** 20                              # fixed-point scale for secure aggregation
P_DH = int('FFFFFFFFFFFFFFFFC90FDAA22168C234C4C6628B80DC1CD129024E088A67CC74020BBEA63B139B22514A08798E3404DD'
           'EF9519B3CD3A431B302B0A6DF25F14374FE1356D6D51C245E485B576625E7EC6F44C42E9A637ED6B0BFF5CB6F406B7ED'
           'EE386BFB5A899FA5AE9F24117C4B1FE649286651ECE45B3DC2007CB8A163BF0598DA48361C55D39A69163FA8FD24CF5F'
           '83655D23DCA3AD961C62F356208552BB9ED529077096966D670C354E4ABC9804F1746C08CA18217C32905E462E36CE3B'
           'E39E772C180E86039B2783A2EC07A28FB5C55DF06F4C52C9DE2BCBF6955817183995497CEA956AE515D2261898FA0510'
           '15728E5A8AACAA68FFFFFFFFFFFFFFFF', 16)

# ---------------------------------------------------------------- data (stdlib + numpy only)
def get_data(path):
    if not os.path.exists(path):
        print('Downloading UCI Air Quality ...'); raw = urllib.request.urlopen(URL, timeout=120).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            open(path, 'wb').write(z.read('AirQualityUCI.csv'))
    rows = list(csv.reader(open(path, encoding='latin-1'), delimiter=';'))
    hdr = rows[0]; idx = {h: i for i, h in enumerate(hdr)}
    recs = []
    for r in rows[1:]:
        if len(r) < 3 or not r[0].strip(): continue
        ts = datetime.strptime(r[0] + ' ' + r[1], '%d/%m/%Y %H.%M.%S')
        def val(c):
            s = r[idx[c]].strip().replace(',', '.')
            try: v = float(s)
            except ValueError: return np.nan
            return np.nan if v == -200 else v
        recs.append((ts, [val(c) for c in INP], [val(c) for c in TC.values()]))
    recs.sort(key=lambda z: z[0]); t0 = recs[0][0]
    n = int((recs[-1][0] - t0).total_seconds() // 3600) + 1
    X = np.full((n, len(INP)), np.nan); Y = np.full((n, 3), np.nan); seen = set()
    for ts, xv, yv in recs:
        k = int((ts - t0).total_seconds() // 3600)
        if k in seen: continue
        seen.add(k); X[k] = xv; Y[k] = yv
    return X, Y

def prepare(X, Y):
    n = len(X); cal = np.arange(CAL)
    Z = (X - np.nanmean(X[cal], 0)) / np.nanstd(X[cal], 0); okZ = np.all(np.isfinite(Z), 1)
    blocks = np.array_split(np.arange(CAL, n), NCLI); out = {}
    for gi, gas in enumerate(TC):
        r_ = Y[:, gi]; m = okZ[cal] & np.isfinite(r_[cal]); A = Z[cal][m]; y = r_[cal][m]
        am, ym = A.mean(0), y.mean()                                  # ridge(alpha=1) with intercept
        w = np.linalg.solve((A - am).T @ (A - am) + np.eye(A.shape[1]), (A - am).T @ (y - ym)); b0 = ym - am @ w
        fit = A @ w + b0; s = float(np.std(y - fit)); mf = float(np.mean(fit))
        out[gas] = dict(w=w, b0=b0, s=s, mf=mf)
    return Z, blocks, out

def loglik(g, r, qa, qb, rn, p0):
    Q = np.diag([qa, qb]); P = np.diag([p0, 0.05 * p0]); x = np.array([0.0, 1.0]); last = 0; ll = 0.0
    for t in range(0, len(g), 6):
        if not (np.isfinite(g[t]) and np.isfinite(r[t])): continue
        P = P + Q * (t - last); last = t; h = np.array([1.0, g[t]]); S = h @ P @ h + rn; e = r[t] - h @ x
        ll += -0.5 * (np.log(2 * np.pi * S) + e * e / S); K = P @ h / S; x = x + K * e; P = P - np.outer(K, h @ P)
    return ll

def zq(a):   # normal quantile for ACI (Acklam approximation, no scipy needed)
    p = 1 - np.clip(a, 1e-3, 0.999) / 2
    c = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00]
    d = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01]
    e = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00]
    f = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00]
    if p > 0.97575:
        q = np.sqrt(-2 * np.log(1 - p))
        return -(((((e[0]*q+e[1])*q+e[2])*q+e[3])*q+e[4])*q+e[5]) / ((((f[0]*q+f[1])*q+f[2])*q+f[3])*q+1)
    q = p - 0.5; r = q * q
    return (((((c[0]*r+c[1])*r+c[2])*r+c[3])*r+c[4])*r+c[5])*q / (((((d[0]*r+d[1])*r+d[2])*r+d[3])*r+d[4])*r+1)

class Anchor:
    """Online reference-anchored gain/offset Kalman filter with innovation-adaptive drift and ACI band."""
    def __init__(self, qa, qb, rn, p0):
        self.Q = np.diag([qa, qb]); self.P = np.diag([p0, 0.05 * p0]); self.R = rn
        self.x = np.array([0.0, 1.0]); self.last = 0; self.at = ALPHA; self.m = 1.0
    def predict(self, t, g):
        self.P = self.P + self.Q * np.clip(self.m, 0.2, 50.0) * (t - self.last); self.last = t
        self.h = np.array([1.0, g]); self.yh = float(self.h @ self.x); self.S = float(self.h @ self.P @ self.h + self.R)
        self.hw = zq(self.at) * np.sqrt(self.S); return self.yh, self.hw
    def update(self, r, calibrate):
        e = r - self.yh
        if calibrate: self.at += GAMMA * (ALPHA - float(abs(e) > self.hw))
        self.m = (1 - RHO) * self.m + RHO * e * e / self.S
        K = self.P @ self.h / self.S; self.x = self.x + K * e; self.P = self.P - np.outer(K, self.h @ self.P)

# ---------------------------------------------------------------- messaging
class Link:
    def __init__(self, sock): self.s = sock; self.tx = 0; self.rx = 0
    def send(self, obj):
        b = json.dumps(obj).encode(); self.s.sendall(struct.pack('>I', len(b)) + b); self.tx += len(b) + 4
    def recv(self):
        hdr = self._exact(4); n = struct.unpack('>I', hdr)[0]; b = self._exact(n); self.rx += n + 4
        return json.loads(b.decode())
    def _exact(self, n):
        buf = b''
        while len(buf) < n:
            c = self.s.recv(n - len(buf))
            if not c: raise ConnectionError('closed')
            buf += c
        return buf

b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()
unb64 = lambda s, dt: np.frombuffer(base64.b64decode(s), dtype=dt).copy()

def pair_mask(secret_int, size):
    seed = int.from_bytes(hashlib.sha256(secret_int.to_bytes(256, 'big')).digest(), 'big')
    return np.random.Generator(np.random.PCG64(seed)).bit_generator.random_raw(size).astype(np.uint64)

def sysinfo():
    d = {'machine': platform.machine(), 'python': platform.python_version(), 'numpy': np.__version__, 'cpus': os.cpu_count()}
    try: d['model'] = open('/proc/device-tree/model').read().strip('\x00')
    except Exception: d['model'] = platform.processor() or 'unknown'
    return d

def cpu_temp():
    try: return int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
    except Exception: return None

# ---------------------------------------------------------------- client
def client(cid, host, port, data_path, drop, c_trig, probe_rate, rate, outdir):
    T0 = time.perf_counter(); tim = {}
    X, Y = get_data(data_path); Z, blocks, cal = prepare(X, Y); b = blocks[cid - 1]
    hist, live = b[:HIST], b[HIST:]
    for _ in range(50):
        try: sock = socket.create_connection((host, port), timeout=300); break
        except OSError: time.sleep(0.2)
    L = Link(sock); tim['load_and_calibrate_s'] = time.perf_counter() - T0
    # 1) key agreement
    t = time.perf_counter(); a = secrets.randbits(256); pk = pow(2, a, P_DH); tim['dh_keygen_ms'] = (time.perf_counter() - t) * 1e3
    L.send({'type': 'HELLO', 'id': cid, 'pk': hex(pk)}); pks = {int(k): int(v, 16) for k, v in L.recv()['pks'].items()}
    t = time.perf_counter(); shared = {j: pow(pkj, a, P_DH) for j, pkj in pks.items() if j != cid}
    tim['dh_shared_ms'] = (time.perf_counter() - t) * 1e3
    # 2) spike-threshold consensus (99.5th percentile of the one-step temporal residual, per input)
    Zh = Z[hist]; res = np.abs(Zh[3:] - np.median(np.stack([Zh[2:-1], Zh[1:-2], Zh[:-3]]), 0))
    L.send({'type': 'THR', 'p995': np.nanpercentile(res, 99.5, axis=0).tolist()}); thr = np.array(L.recv()['thr'])
    if drop == cid:
        L.s.close(); print(f'client {cid}: dropped out on purpose'); return
    # 3) drift prior: log-likelihood grid, fixed point, pairwise masks
    t = time.perf_counter(); ll = []
    G = {}; Rr = {}
    for gi, gas in enumerate(TC):
        c = cal[gas]; f = np.full(len(Z), np.nan); ok = np.all(np.isfinite(Z), 1); f[ok] = Z[ok] @ c['w'] + c['b0']
        G[gas] = (f - c['mf']) / c['s']; Rr[gas] = (Y[:, gi] - c['mf']) / c['s']
        ll.append([loglik(G[gas][hist], Rr[gas][hist], *gp) for gp in GRID])
    ll = np.array(ll).ravel(); tim['loglik_grid_ms'] = (time.perf_counter() - t) * 1e3
    t = time.perf_counter(); enc = np.round(ll * FX).astype(np.int64).view(np.uint64); masks = {}
    for j, sj in shared.items():
        mj = pair_mask(sj, ll.size); masks[j] = mj if cid < j else (np.uint64(0) - mj)
    masked = enc.copy()
    for mj in masks.values(): masked = masked + mj
    tim['masking_ms'] = (time.perf_counter() - t) * 1e3
    t = time.perf_counter(); L.send({'type': 'MASKED', 'v': b64(masked), 'plain_for_check': ll.tolist()})
    msg = L.recv()
    if msg['type'] == 'RECOVER':
        rec = np.zeros(ll.size, np.uint64)
        for j in msg['dropped']: rec = rec + masks[int(j)]
        L.send({'type': 'RECOVERED', 'v': b64(rec)}); msg = L.recv()
    tim['aggregation_round_ms'] = (time.perf_counter() - t) * 1e3
    prior = msg['prior']
    # 4) streaming
    F = {gas: Anchor(*GRID[prior[gas]]) for gas in TC}; rng = np.random.default_rng(100 + cid)
    pend = {gas: False for gas in TC}; rows = []; comp = []; rtt = []; nspk = 0; temps = []
    win = [Z[live[0] - k] for k in (3, 2, 1)]
    for k, ti in enumerate(live):
        tc0 = time.perf_counter()
        z = Z[ti].copy(); med = np.median(np.stack(win), 0)
        flag = np.isfinite(z) & np.isfinite(med) & (np.abs(z - med) > thr); nspk += int(flag.sum()); z[flag] = med[flag]
        win = win[1:] + [z]
        need = []
        if np.all(np.isfinite(z)):
            for gas in TC:
                c = cal[gas]; g = (float(z @ c['w'] + c['b0']) - c['mf']) / c['s']
                yh, hw = F[gas].predict(k, g); probe = rng.random() < probe_rate
                need.append((gas, yh, hw, probe, probe or hw > c_trig * Z90 or pend[gas]))
        comp.append((time.perf_counter() - tc0) * 1e6)
        for gas, yh, hw, probe, want in need:
            r = np.nan
            if want:
                t = time.perf_counter(); L.send({'type': 'REQ', 't': int(ti), 'gas': gas}); r = L.recv()['r']
                rtt.append((time.perf_counter() - t) * 1e3); r = np.nan if r is None else (r - cal[gas]['mf']) / cal[gas]['s']
                if np.isfinite(r): F[gas].update(r, calibrate=probe); pend[gas] = False
                else: pend[gas] = True
            truth = Rr[gas][ti]
            rows.append((int(ti), gas, yh * cal[gas]['s'] + cal[gas]['mf'], hw * cal[gas]['s'],
                         truth * cal[gas]['s'] + cal[gas]['mf'] if np.isfinite(truth) else np.nan, int(want and np.isfinite(r)), int(probe)))
        if k % 250 == 0:
            tp = cpu_temp(); temps.append(tp) if tp is not None else None
        if rate > 0: time.sleep(1.0 / rate)
    tim['stream_wall_s'] = time.perf_counter() - T0 - tim['load_and_calibrate_s']
    with open(os.path.join(outdir, f'client{cid}_stream.csv'), 'w') as fo:
        fo.write('hour,gas,pred,half_width,reference,anchored,probe\n')
        for rw in rows: fo.write(','.join(str(v) for v in rw) + '\n')
    met = {}
    for gas in TC:
        R = np.array([(p, h, y, a) for (_, gg, p, h, y, a, _) in rows if gg == gas], float)
        m = np.isfinite(R[:, 2]) & (R[:, 3] == 0); e = R[m, 0] - R[m, 2]
        met[gas] = dict(MAE=float(np.mean(np.abs(e))), RMSE=float(np.sqrt(np.mean(e * e))),
                        coverage=float(np.mean(np.abs(e) <= R[m, 1])), references=int(R[:, 3].sum()), hours=int(len(R)))
    comp = np.array(comp); rtt = np.array(rtt) if rtt else np.array([np.nan])
    rep = dict(id=cid, hours_streamed=len(live), spike_repairs=nspk, accuracy=met, timings=tim,
               per_hour_compute_us=dict(mean=float(comp.mean()), p50=float(np.percentile(comp, 50)),
                                        p95=float(np.percentile(comp, 95)), p99=float(np.percentile(comp, 99)), max=float(comp.max())),
               reference_rtt_ms=dict(n=int(np.isfinite(rtt).sum()), p50=float(np.nanpercentile(rtt, 50)), p95=float(np.nanpercentile(rtt, 95))),
               bytes_sent=L.tx, bytes_received=L.rx, peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
               cpu_time_s=resource.getrusage(resource.RUSAGE_SELF).ru_utime + resource.getrusage(resource.RUSAGE_SELF).ru_stime,
               cpu_temp_C=dict(max=max(temps), mean=float(np.mean(temps))) if temps else None)
    L.send({'type': 'DONE', 'report': rep}); L.s.close()
    print(f'client {cid}: done  ' + '  '.join(f"{g} MAE {met[g]['MAE']:.3f} refs {met[g]['references']}" for g in TC))

# ---------------------------------------------------------------- server (aggregator + reference service)
def server(port, nexp, data_path, outdir, ready=None):
    X, Y = get_data(data_path); gidx = {g: i for i, g in enumerate(TC)}
    srv = socket.socket(); srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); srv.bind(('0.0.0.0', port)); srv.listen(16)
    if ready is not None: ready.set()
    print(f'server: listening on port {port}, waiting for {nexp} clients'); links = {}
    while len(links) < nexp:
        s, _ = srv.accept(); s.settimeout(600); L = Link(s); m = L.recv(); links[m['id']] = (L, int(m['pk'], 16))
    pks = {i: hex(pk) for i, (L, pk) in links.items()}
    for i, (L, _) in links.items(): L.send({'type': 'PKS', 'pks': pks})
    thr = {}
    for i, (L, _) in links.items(): thr[i] = L.recv()['p995']
    th = np.median(np.array(list(thr.values())), 0).tolist()
    for i, (L, _) in links.items(): L.send({'type': 'THRESH', 'thr': th})
    t = time.perf_counter(); masked = {}; plain = {}; dropped = []
    for i, (L, _) in links.items():
        try:
            L.s.settimeout(120); m = L.recv(); masked[i] = unb64(m['v'], np.uint64); plain[i] = np.array(m['plain_for_check'])
        except (ConnectionError, socket.timeout, OSError):
            dropped.append(i)
    total = np.zeros(len(next(iter(masked.values()))), np.uint64)
    for v in masked.values(): total = total + v
    if dropped:
        for i in masked: links[i][0].send({'type': 'RECOVER', 'dropped': dropped})
        for i in masked: total = total - unb64(links[i][0].recv()['v'], np.uint64)
    agg = total.view(np.int64).astype(float) / FX; agg_ms = (time.perf_counter() - t) * 1e3
    ref = sum(plain.values()); per = agg.reshape(3, -1); refp = ref.reshape(3, -1)
    prior = {g: int(np.argmax(per[k])) for k, g in enumerate(TC)}
    check = dict(max_abs_error=float(np.max(np.abs(agg - ref))), same_choice=all(int(np.argmax(refp[k])) == prior[g] for k, g in enumerate(TC)),
                 survivors=sorted(masked), dropped=dropped, upload_bytes_raw_vector=int(per.size * 8),
                 server_aggregation_ms=agg_ms, chosen=dict((g, GRID[prior[g]]) for g in TC))
    print('server: secure aggregation', 'exact' if check['same_choice'] else 'MISMATCH', f"max error {check['max_abs_error']:.2e}",
          'dropped', dropped)
    for i in masked: links[i][0].send({'type': 'PRIOR', 'prior': prior})
    reports = {}; lock = threading.Lock()
    def serve(i, L):
        L.s.settimeout(None)
        while True:
            m = L.recv()
            if m['type'] == 'REQ':
                v = Y[m['t'], gidx[m['gas']]]; L.send({'r': None if not np.isfinite(v) else float(v)})
            elif m['type'] == 'DONE':
                with lock: reports[i] = m['report']
                return
    th_ = [threading.Thread(target=serve, args=(i, links[i][0])) for i in masked]
    [x.start() for x in th_]; [x.join() for x in th_]
    try:
        import subprocess; thr_flag = subprocess.run(['vcgencmd', 'get_throttled'], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception: thr_flag = None
    out = dict(system=sysinfo(), throttled=thr_flag, secure_aggregation=check, spike_thresholds=th, clients=reports,
               settings=dict(trigger_c=ARGS.c, probe_rate=ARGS.probe, history_h=HIST, rate_hours_per_s=ARGS.rate))
    json.dump(out, open(os.path.join(outdir, 'rafem_pi_deploy_results.json'), 'w'), indent=1, default=str)
    return out

def summarise(out):
    print('\n================ RA-FedEM deployment summary ================')
    print('device:', out['system'].get('model'), '| throttled:', out['throttled'])
    sa = out['secure_aggregation']; print(f"secure aggregation exact: {sa['same_choice']}  (max error {sa['max_abs_error']:.1e}, dropped {sa['dropped']})")
    for i, r in sorted(out['clients'].items(), key=lambda z: int(z[0])):
        pc = r['per_hour_compute_us']; tm = r['timings']
        print(f"client {i}: per-hour compute p50 {pc['p50']:.0f} us p99 {pc['p99']:.0f} us | ref RTT p50 {r['reference_rtt_ms']['p50']:.2f} ms | "
              f"loglik {tm['loglik_grid_ms']:.0f} ms DH {tm['dh_keygen_ms'] + tm['dh_shared_ms']:.0f} ms mask {tm['masking_ms']:.1f} ms | "
              f"RSS {r['peak_rss_MB']:.0f} MB | sent {r['bytes_sent']} B")
        print('          ' + '  '.join(f"{g}: MAE {a['MAE']:.3f} cov {a['coverage']:.2f} refs {a['references']}" for g, a in r['accuracy'].items()))

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--role', default='all', choices=['all', 'server', 'client'])
    ap.add_argument('--id', type=int, default=1); ap.add_argument('--server', default='127.0.0.1'); ap.add_argument('--port', type=int, default=5055)
    ap.add_argument('--data', default='AirQualityUCI.csv'); ap.add_argument('--drop', type=int, default=0)
    ap.add_argument('--c', type=float, default=2.0, help='trigger tolerance in units of the 90%% band')
    ap.add_argument('--probe', type=float, default=0.02, help='probe rate per hour (random reference for calibration)')
    ap.add_argument('--rate', type=float, default=0, help='hours streamed per second (0 = as fast as possible)')
    ap.add_argument('--out', default='rafem_pi_deploy')
    ARGS = ap.parse_args(); os.makedirs(ARGS.out, exist_ok=True)
    if ARGS.role == 'client':
        client(ARGS.id, ARGS.server, ARGS.port, ARGS.data, ARGS.drop, ARGS.c, ARGS.probe, ARGS.rate, ARGS.out); sys.exit()
    get_data(ARGS.data)                                   # download once before starting processes
    if ARGS.role == 'server':
        out = server(ARGS.port, NCLI, ARGS.data, ARGS.out)
    else:
        ready = threading.Event(); res = {}
        st = threading.Thread(target=lambda: res.update(o=server(ARGS.port, NCLI, ARGS.data, ARGS.out, ready))); st.start(); ready.wait()
        ps = [mp.Process(target=client, args=(i, '127.0.0.1', ARGS.port, ARGS.data, ARGS.drop, ARGS.c, ARGS.probe, ARGS.rate, ARGS.out))
              for i in range(1, NCLI + 1)]
        [p.start() for p in ps]; [p.join() for p in ps]; st.join(); out = res['o']
    summarise(out)
    tag = '_drop' if ARGS.drop else ''
    zn = f'rafem_pi_deploy{tag}.zip'
    with zipfile.ZipFile(zn, 'w', zipfile.ZIP_DEFLATED) as z:
        for f in os.listdir(ARGS.out): z.write(os.path.join(ARGS.out, f), f)
    print(f'\nSaved {zn} - send this file back.')
