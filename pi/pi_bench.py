# ===== RA-FedEM  Raspberry Pi 4B benchmark (run on the Pi: python3 pi_bench.py) =====
# Needs only numpy (sudo apt install python3-numpy). Writes rafem_pi_results.json in the current folder.
import time, json, platform, os, resource
import numpy as np

NS, H = 5, 72
ANC_SD = np.array([3, 2, 1.5, 6, 0.2]); RANGE = np.array([60, 20, 12, 80, 3.0])
rng = np.random.default_rng(0)

def spike_step(hist, v, tau):
    med = np.median(hist[-3:], axis=0)
    fl = np.abs(v - med) > tau
    return np.where(fl, med, v), fl

def kalman_step(d, P, q, x, anc, has_anchor):
    P = P + q
    if has_anchor:
        e = (x - anc) - d; S = P + ANC_SD ** 2; K = P / S
        d = d + K * e; P = (1 - K) * P
    return d, P, x - d

def mlp_init(dims):
    return [(rng.normal(0, 0.1, (a, b)).astype(np.float32), np.zeros(b, np.float32)) for a, b in zip(dims[:-1], dims[1:])]

def mlp(W, x):
    for i, (w, b) in enumerate(W):
        x = x @ w + b
        if i < len(W) - 1: x = np.maximum(x, 0)
    return 1 / (1 + np.exp(-x))

def bench(fn, n):
    for _ in range(min(200, n)): fn()
    t = time.perf_counter()
    for _ in range(n): fn()
    return (time.perf_counter() - t) / n * 1e6   # microseconds per call

out = {'machine': platform.machine(), 'processor': platform.processor(), 'python': platform.python_version(),
       'numpy': np.__version__, 'node': platform.node()}
try:
    out['model'] = open('/proc/device-tree/model').read().strip('\x00')
except Exception:
    out['model'] = 'unknown'

hist = [rng.normal(80, 5, NS) for _ in range(3)]; tau = 0.35 * RANGE
d, P, q = np.zeros(NS), np.zeros(NS), 0.03 * ANC_SD ** 2
x = rng.normal(80, 5, NS); anc = x + rng.normal(0, 1, NS)
out['spike_layer_us_per_hour_all_sensors'] = bench(lambda: spike_step(hist, x, tau), 20000)
out['anchor_layer_us_per_hour_no_anchor'] = bench(lambda: kalman_step(d, P, q, x, anc, False), 20000)
out['anchor_layer_us_per_hour_with_anchor'] = bench(lambda: kalman_step(d, P, q, x, anc, True), 20000)
W = mlp_init([141, 64, 32, 1]); xin = rng.normal(0, 1, (1, 141)).astype(np.float32)
out['predictor_params'] = int(sum(w.size + b.size for w, b in W))
out['predictor_us_per_window'] = bench(lambda: mlp(W, xin), 20000)
XB = rng.normal(0, 1, (256, 141)).astype(np.float32)
out['predictor_us_per_window_batch256'] = bench(lambda: mlp(W, XB), 500) / 256
# one full stay (72 h, 5 sensors, anchors every 4 h) through both correction layers
def stay():
    h = [rng.normal(80, 5, NS) for _ in range(3)]; dd, PP = np.zeros(NS), np.zeros(NS)
    for t in range(H):
        v = rng.normal(80, 5, NS); v, _ = spike_step(h, v, tau); h.append(v)
        dd, PP, _ = kalman_step(dd, PP, q, v, v, t % 4 == 0)
out['full_72h_stay_correction_ms'] = bench(stay, 300) / 1000
out['uplink_bytes_per_round_prior'] = int(7 * NS * 8)           # summed log-likelihood grid (7 values x 5 sensors, float64)
out['uplink_bytes_per_round_model'] = int(out['predictor_params'] * 4)
out['peak_rss_MB'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
try:
    out['cpu_temp_C'] = int(open('/sys/class/thermal/thermal_zone0/temp').read()) / 1000
except Exception:
    pass
json.dump(out, open('rafem_pi_results.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
print('\nSaved rafem_pi_results.json - send this file back.')
