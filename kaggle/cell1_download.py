# ===== RA-FedEM  Cell 1: download all datasets (run once; Internet must be ON) =====
import os, io, zipfile, gzip, shutil, time, json, urllib.request

BASE = '/kaggle/working' if os.path.isdir('/kaggle/working') else os.path.abspath('kw')
DATA = os.path.join(BASE, 'rafem_data'); os.makedirs(DATA, exist_ok=True)

def fetch(url, dest, tries=4):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print('have', os.path.basename(dest)); return
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req, timeout=120) as r, open(dest + '.part', 'wb') as f:
                shutil.copyfileobj(r, f)
            os.replace(dest + '.part', dest); print('got ', os.path.basename(dest), os.path.getsize(dest)); return
        except Exception as e:
            print('retry', k + 1, url, e); time.sleep(5)
    raise RuntimeError('could not download ' + url)

# 1) UCI Air Quality (metal-oxide sensors beside a certified reference analyser)
z = os.path.join(DATA, 'air_quality.zip')
fetch('https://archive.ics.uci.edu/static/public/360/air+quality.zip', z)
with zipfile.ZipFile(z) as f:
    for n in f.namelist():
        if n.endswith('AirQualityUCI.csv'):
            open(os.path.join(DATA, 'AirQualityUCI.csv'), 'wb').write(f.read(n))

# 2) UCI Gas Sensor Array Drift (16 sensors, 36 months, 10 batches)
z = os.path.join(DATA, 'gas_drift.zip')
fetch('https://archive.ics.uci.edu/static/public/224/gas+sensor+array+drift+dataset.zip', z)
gd = os.path.join(DATA, 'gas_drift'); os.makedirs(gd, exist_ok=True)
with zipfile.ZipFile(z) as f:
    for n in f.namelist():
        b = os.path.basename(n)
        if b.startswith('batch') and b.endswith('.dat'):
            open(os.path.join(gd, b), 'wb').write(f.read(n))

# 3) eICU-CRD demo 2.0.1 (open access, no credentialing)
ed = os.path.join(DATA, 'eicu'); os.makedirs(ed, exist_ok=True)
for fn in ['patient.csv.gz', 'vitalPeriodic.csv.gz', 'vitalAperiodic.csv.gz']:
    fetch('https://physionet.org/files/eicu-crd-demo/2.0.1/' + fn, os.path.join(ed, fn))

# 4) MIMIC-IV demo 2.2 (open access, no credentialing)
md = os.path.join(DATA, 'mimic'); os.makedirs(md, exist_ok=True)
for fn in ['icu/icustays.csv.gz', 'icu/chartevents.csv.gz', 'hosp/patients.csv.gz']:
    fetch('https://physionet.org/files/mimic-iv-demo/2.2/' + fn, os.path.join(md, os.path.basename(fn)))

print('\nFiles ready in', DATA)
for root, _, files in os.walk(DATA):
    for fn in sorted(files):
        if not fn.endswith('.zip'):
            print(' ', os.path.relpath(os.path.join(root, fn), DATA), os.path.getsize(os.path.join(root, fn)))
