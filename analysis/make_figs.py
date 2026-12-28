import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

import os
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results') + '/'
F = os.path.join(HERE, '..', 'figures') + '/'
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600', magenta='#ee7fac',
         green='#008a17', violet='#6a4ce2', red='#ec4647', gray='#8c8c8c', dark='#191919')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666666', 'axes.labelcolor': '#191919', 'xtick.color': '#444444',
                     'ytick.color': '#444444', 'axes.grid': True, 'grid.color': '#e6e6e6', 'grid.linewidth': 0.6,
                     'legend.frameon': False, 'lines.linewidth': 1.6, 'lines.markersize': 4.5, 'savefig.bbox': 'tight',
                     'pdf.fonttype': 42})
TU = {'CO': 'mg m$^{-3}$', 'NOx': 'ppb', 'NO2': '$\\mu$g m$^{-3}$'}
TL = {'CO': 'CO', 'NOx': 'NO$_x$', 'NO2': 'NO$_2$'}

def panel(ax, letter):
    ax.text(-0.16, 1.04, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom')

# ---------------- Fig 1: framework ----------------
fig, ax = plt.subplots(figsize=(7.2, 3.3)); ax.set_xlim(0, 100); ax.set_ylim(0, 46); ax.axis('off')
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=col + '22', ec=col, lw=1.2))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=6.9, fontweight='bold', color=C['dark'])
    ax.text(x + w / 2, y + h - 6.2, body, ha='center', va='top', fontsize=6.6, color='#333333', linespacing=1.25)
def arrow(x1, y1, x2, y2, col='#555555', ls='-'):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=9, color=col, lw=1.0, linestyle=ls))
ax.text(1, 44.5, 'Site k (edge device)', fontsize=7.6, color='#444444', fontweight='bold')
box(1, 23, 16, 18, 'Raw sensors', 'multi-sensor\nreadings $x_t$\n(spikes, stuck,\ndrift)', C['gray'])
box(21, 23, 17, 18, '(1) Spike layer', 'causal median\nof last 3 readings;\nconsensus\nthreshold $\\tau$', C['orange'])
box(42, 23, 19, 18, '(2) Anchoring', 'gain/offset Kalman\nstate $\\theta_t$, updated\nonly at sparse\nreference readings', C['blue'])
box(65, 23, 16, 18, '(3) Error band', 'innovation-adaptive\ndrift + adaptive\nconformal\ninterval $\\pm h_t$', C['violet'])
box(85, 23, 14, 18, '(4) Task model', 'reliability-aware\npredictor or\nclassifier with\nforgetting', C['green'])
for x1, x2 in [(17.8, 20.2), (38.8, 41.2), (61.8, 64.2), (81.8, 84.2)]: arrow(x1, 32, x2, 32)
box(42, 3, 19, 13, 'Reference $r_t$', 'co-located analyser,\nnurse spot check or\nlabelled sample', C['aqua'])
arrow(51.5, 16.6, 51.5, 22.4, C['aqua'])
arrow(73, 22.4, 61.8, 10, C['violet'], '--')
ax.text(75.5, 20.5, 'request next\nreference when\n$h_t$ > tolerance;\nrandom probes\ntune the band', fontsize=6.4, color=C['violet'], ha='left', va='top')
box(3, 3, 32, 13, 'Federated server', 'secure sums of grid log-likelihoods\n-> shared drift prior; median of\nthreshold proposals; FedAvg weights', C['magenta'])
arrow(35.6, 9.5, 41.2, 27, C['magenta'], '--'); arrow(28, 16.6, 28, 22.4, C['magenta'], '--')
fig.savefig(F + 'Fig1.pdf'); plt.close(fig)

# ---------------- Fig 2: E1 MAE vs reference interval ----------------
e1 = pd.read_csv(R + 'E1_airquality/E1_summary.csv')
M2 = [('Static calibration', 'Static calibration', C['gray'], '--', None),
      ('Reference-free (SC-FedRC)', 'Reference-free (SC-FedRC)', C['orange'], '-', 's'),
      ('Last-anchor offset', 'Last-reference offset', C['yellow'], '-', '^'),
      ('Anchored refit (Q=0)', 'Anchored refit, no drift model', C['violet'], '-', 'D'),
      ('Anchoring only, federated prior', 'RA-FedEM anchoring (federated prior)', C['blue'], '-', 'o'),
      ('Oracle refit', 'Oracle fixed refit (not causal)', C['dark'], ':', None)]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for ax, t, L in zip(axs, ['CO', 'NOx', 'NO2'], 'abc'):
    for m, lab, col, ls, mk in M2:
        d = e1[(e1.target == t) & (e1.method == m)].sort_values('budget_h')
        ax.plot(d.budget_h, d['mean'], color=col, ls=ls, marker=mk, label=lab, lw=2 if 'RA-FedEM' in lab else 1.3)
    ax.set_xscale('log'); ax.set_xticks([6, 12, 24, 48, 96, 168]); ax.set_xticklabels(['6', '12', '24', '48', '96', '168'])
    ax.minorticks_off(); ax.set_xlabel('Hours between reference readings'); ax.set_ylabel('MAE (%s)' % TU[t]); ax.set_title(TL[t], fontsize=8.5)
    panel(ax, L)
axs[0].legend(loc='upper center', bbox_to_anchor=(1.75, -0.28), ncol=3, fontsize=7)
fig.subplots_adjust(wspace=0.38); fig.savefig(F + 'Fig2.pdf'); plt.close(fig)

# ---------------- Fig 3: E1 example trace ----------------
ex = pd.read_csv(R + 'E1_airquality/E1_example_CO_client2_24h.csv', parse_dates=['time'])
ex = ex[(ex.time >= ex.time.iloc[0] + pd.Timedelta(days=40)) & (ex.time < ex.time.iloc[0] + pd.Timedelta(days=54))]
fig, ax = plt.subplots(figsize=(7.2, 2.3))
hw = 1.645 * np.sqrt(ex.ra_var)
ax.fill_between(ex.time, ex.ra_fedem - hw, ex.ra_fedem + hw, color=C['blue'], alpha=0.15, lw=0, label='RA-FedEM 90% band (model-based)')
ax.plot(ex.time, ex.reference, color=C['dark'], lw=1.0, label='Reference analyser')
ax.plot(ex.time, ex.static, color=C['gray'], lw=1.0, ls='--', label='Static calibration')
ax.plot(ex.time, ex.reference_free, color=C['orange'], lw=0.9, label='Reference-free (SC-FedRC)')
ax.plot(ex.time, ex.ra_fedem, color=C['blue'], lw=1.3, label='RA-FedEM')
a = ex[ex.anchor]; ax.scatter(a.time, a.reference, s=18, color=C['aqua'], zorder=5, edgecolor='white', lw=0.6, label='Reference reading used (every 24 h)')
ax.set_ylabel('CO (mg m$^{-3}$)'); ax.legend(ncol=3, fontsize=6.6, loc='upper center', bbox_to_anchor=(0.5, -0.18))
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.DayLocator(interval=3)); ax.xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
fig.savefig(F + 'Fig3.pdf'); plt.close(fig)

# ---------------- Fig 4: design rule ----------------
dr = pd.read_csv(R + 'E4_propagation/E4_design_rule_check.csv')
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
for ax, t, L in zip(axs, ['CO', 'NOx', 'NO2'], 'abc'):
    d = dr[dr.target == t].sort_values('budget_h')
    ax.plot(d.budget_h, d.RMSE, color=C['dark'], marker='o', label='Observed RMSE')
    ax.plot(d.budget_h, d.pred_RMSE_model, color=C['blue'], marker='s', label='Filter-predicted RMSE')
    ax.plot(d.budget_h, d.closed_form_RMSE, color=C['violet'], ls='--', marker='^', label='Closed-form rule')
    ax.set_xscale('log'); ax.set_xticks([6, 12, 24, 48, 96, 168]); ax.set_xticklabels(['6', '12', '24', '48', '96', '168']); ax.minorticks_off()
    ax.set_xlabel('Hours between reference readings'); ax.set_ylabel('RMSE (%s)' % TU[t]); ax.set_title(TL[t], fontsize=8.5); panel(ax, L)
axs[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=3, fontsize=7)
fig.subplots_adjust(wspace=0.38); fig.savefig(F + 'Fig4.pdf'); plt.close(fig)

# ---------------- Fig 5: scheduling ----------------
e7 = pd.read_csv(R + 'E7_scheduling/E7A_airquality_long.csv')
g7 = e7.groupby(['target', 'method', 'policy', 'setting'])[['anchors', 'MAE', 'coverage']].mean().reset_index()
S5 = [('Kalman, fixed drift rate', 'periodic', 'Fixed schedule', C['gray'], 'o', '--'),
      ('Kalman + adaptive drift + adaptive conformal', 'random', 'Random schedule', C['yellow'], 'v', '-'),
      ('Kalman + innovation-adaptive drift', 'triggered', 'Error-triggered (adaptive drift)', C['blue'], 's', '-'),
      ('Kalman + adaptive drift + adaptive conformal', 'triggered', 'Error-triggered (adaptive drift + ACI)', C['violet'], 'D', '-')]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for ax, t, L in zip(axs, ['CO', 'NOx', 'NO2'], 'abc'):
    for m, pol, lab, col, mk, ls in S5:
        d = g7[(g7.target == t) & (g7.method == m) & (g7.policy == pol)].dropna(subset=['MAE']).sort_values('anchors')
        d = d[d.anchors <= 520]
        ax.plot(d.anchors, d.MAE, color=col, marker=mk, ls=ls, label=lab, lw=2 if 'adaptive drift)' in lab else 1.3)
    ax.set_xscale('log'); ax.set_xlabel('Reference readings used per client'); ax.set_ylabel('MAE (%s)' % TU[t]); ax.set_title(TL[t], fontsize=8.5); panel(ax, L)
axs[0].legend(loc='upper center', bbox_to_anchor=(1.75, -0.28), ncol=2, fontsize=7)
fig.subplots_adjust(wspace=0.38); fig.savefig(F + 'Fig5.pdf'); plt.close(fig)

# ---------------- Fig 6: coverage ----------------
P6 = [('Kalman, fixed drift rate', 'periodic', 'Fixed drift,\nfixed schedule', C['gray']),
      ('Kalman + innovation-adaptive drift', 'periodic', 'Adaptive drift,\nfixed schedule', C['aqua']),
      ('Kalman + adaptive drift + adaptive conformal', 'periodic', 'Adaptive drift + ACI,\nfixed schedule', C['violet']),
      ('Kalman + adaptive drift + adaptive conformal', 'random', 'Adaptive drift + ACI,\nrandom schedule', C['blue'])]
fig, ax = plt.subplots(figsize=(7.2, 2.3)); w = 0.19
for i, (m, pol, lab, col) in enumerate(P6):
    vals = [g7[(g7.target == t) & (g7.method == m) & (g7.policy == pol)].coverage.mean() for t in ['CO', 'NOx', 'NO2']]
    xs = np.arange(3) + (i - 1.5) * (w + 0.02)
    ax.bar(xs, vals, width=w, color=col, label=lab, edgecolor='white', lw=0.8)
    for x, v in zip(xs, vals): ax.text(x, v + 0.004, '%.2f' % v, ha='center', va='bottom', fontsize=6.2, color='#333333')
ax.axhline(0.9, color=C['dark'], ls=':', lw=1); ax.text(-0.5, 0.902, 'target 0.90', fontsize=6.5, va='bottom', ha='left')
ax.set_ylim(0.78, 0.96); ax.set_xticks(range(3)); ax.set_xticklabels([TL[t] for t in ['CO', 'NOx', 'NO2']])
ax.set_ylabel('Coverage of 90% band'); ax.legend(ncol=4, fontsize=6.6, loc='upper center', bbox_to_anchor=(0.5, -0.12)); ax.grid(axis='x', visible=False)
fig.savefig(F + 'Fig6.pdf'); plt.close(fig)

# ---------------- Fig 7: clinical ----------------
e3 = pd.read_csv(R + 'E3_clinical/E3_prediction_long.csv'); c3 = pd.read_csv(R + 'E3_clinical/E3_correction_error.csv')
s3 = pd.read_csv(R + 'E3_clinical/E3_anchor_interval.csv')
fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.8)); axs = axs.ravel()
M7 = [('FedAvg (no correction)', 'No correction', C['gray'], '--', 'o'), ('SC-FedRC (reference-free)', 'SC-FedRC (reference-free)', C['orange'], '-', 's'),
      ('Last-anchor offset', 'Last-reference offset', C['yellow'], '-', '^'), ('RA-FedEM, local prior', 'RA-FedEM, local prior', C['aqua'], '-', 'v'),
      ('RA-FedEM', 'RA-FedEM', C['blue'], '-', 'D'), ('Clean data (oracle)', 'Fault-free data', C['dark'], ':', None)]
ax = axs[0]
for m, lab, col, ls, mk in M7[:-1]:
    d = c3[c3.method == m].groupby('rate').MAE_corrupted_norm.mean()
    ax.plot(d.index * 100, d.values, color=col, ls=ls, marker=mk, label=lab)
ax.set_xlabel('Faulty series (%)'); ax.set_ylabel('Error on faulty readings\n(scaled units)'); panel(ax, 'a')
for ax, coh, L in [(axs[1], 'eICU internal', 'b'), (axs[2], 'MIMIC external', 'c')]:
    for m, lab, col, ls, mk in M7:
        d = e3[(e3.method == m) & (e3.cohort == coh)].groupby('rate').AUPRC.mean()
        ax.plot(d.index * 100, d.values, color=col, ls=ls, marker=mk, label=lab)
    ax.set_xlabel('Faulty series (%)'); ax.set_ylabel('AUPRC'); ax.set_title(coh.replace(' internal', ' (internal)').replace(' external', ' (external)'), fontsize=8); panel(ax, L)
ax = axs[3]
for coh, col, mk in [('eICU internal', C['blue'], 'o'), ('MIMIC external', C['violet'], 's')]:
    d = s3[s3.cohort == coh].groupby('anchor_every_h').AUPRC.mean()
    ax.plot(d.index, d.values, color=col, marker=mk, label=coh.split()[0])
ax.set_xlabel('Hours between spot checks'); ax.set_ylabel('AUPRC (RA-FedEM, 20% faults)'); ax.legend(fontsize=6.6); panel(ax, 'd')
axs[2].legend(loc='upper center', bbox_to_anchor=(1.1, -0.22), ncol=3, fontsize=7)
fig.subplots_adjust(wspace=0.32, hspace=0.45); fig.savefig(F + 'Fig8.pdf'); plt.close(fig)

# ---------------- Fig 8: gas by batch ----------------
gb = pd.read_csv(R + 'E5_gas_v2/E5_by_batch.csv'); gb = gb[gb.anchors_per_gas == 2]
M8 = [('No compensation', 'No compensation', C['gray'], '--', 'o'), ('Reference-free normalisation', 'Reference-free normalisation', C['orange'], '-', 's'),
      ('Low-rank drift tracking', 'Low-rank feature tracking', C['aqua'], '-', 'v'), ('Retrain with all anchors', 'Retrain with all references', C['yellow'], '-', '^'),
      ('Retrain, drift-aware forgetting (lambda=0.5)', 'RA-FedEM update (forgetting, $\\lambda$=0.5)', C['blue'], '-', 'D')]
fig, ax = plt.subplots(figsize=(7.2, 2.4))
for m, lab, col, ls, mk in M8:
    d = gb[gb.method == m].sort_values('batch'); ax.plot(d.batch, d.accuracy, color=col, ls=ls, marker=mk, label=lab, lw=2 if 'RA-FedEM' in lab else 1.3)
ax.set_xlabel('Batch (months 1-36; batch 1 = training)'); ax.set_ylabel('Accuracy (2 references per gas)'); ax.set_xticks(range(2, 11))
ax.legend(ncol=3, fontsize=6.8, loc='upper center', bbox_to_anchor=(0.5, -0.2)); fig.savefig(F + 'Fig9.pdf'); plt.close(fig)
print('figures done')

# ---------------- Fig 7: probe-split scheduling and self-configuring interval ----------------
A8 = pd.read_csv(R + 'E8_probe_selfconfig/E8_summary.csv')
L7 = pd.read_csv(R + 'E7_scheduling/E7A_airquality_long.csv')
T7 = L7[(L7.policy == 'triggered') & (L7.method == 'Kalman + innovation-adaptive drift')].groupby(['target', 'setting'])[['MAE', 'coverage', 'anchors']].mean().reset_index()
L8 = pd.read_csv(R + 'E8_probe_selfconfig/E8_long.csv')
SCm = L8[L8.method == 'Self-configuring'].groupby(['target', 'setting'])[['MAE', 'coverage', 'anchors']].mean().reset_index()
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.6))
for j, t in enumerate(['CO', 'NOx', 'NO2']):
    a = A8[A8.target == t]
    series = [('Fixed', a[a.method == 'Periodic'].sort_values('anchors'), C['gray'], 'o', '-'),
              ('Random', a[a.method == 'Random'].sort_values('anchors'), C['yellow'], 's', '-'),
              ('Triggered', T7[(T7.target == t) & (T7.anchors < 1500)].dropna().sort_values('anchors'), C['orange'], '^', '-'),
              ('Probe-split ($\\pi$ = 0.02)', a[(a.method == 'Probe-split') & (a.probe_rate == 0.02) & (a.anchors < 1500)].dropna().sort_values('anchors'), C['blue'], 'D', '-')]
    for lab, d, col, mk, ls in series:
        d = d[(d.anchors >= 10) & (d.anchors <= 400)]
        axs[0, j].plot(d.anchors, d.MAE, color=col, marker=mk, ls=ls, label=lab)
        axs[1, j].plot(d.anchors, d.coverage, color=col, marker=mk, ls=ls, label=lab)
    s = SCm[SCm.target == t]
    axs[0, j].scatter(s.anchors, s.MAE, marker='*', s=70, color=C['violet'], zorder=5, edgecolor='white', linewidth=0.6, label='Self-configuring')
    axs[1, j].scatter(s.anchors, s.coverage, marker='*', s=70, color=C['violet'], zorder=5, edgecolor='white', linewidth=0.6, label='Self-configuring')
    for i in range(2):
        axs[i, j].set_xscale('log'); axs[i, j].set_xticks([10, 20, 50, 100, 200, 400]); axs[i, j].set_xticklabels(['10', '20', '50', '100', '200', '400'])
        axs[i, j].minorticks_off()
    axs[1, j].axhline(0.9, color=C['dark'], ls=':', lw=1); axs[1, j].set_ylim(0.8, 0.96)
    axs[0, j].set_title(TL[t], fontsize=8.5); axs[0, j].set_ylabel('MAE (' + TU[t] + ')'); axs[1, j].set_ylabel('Coverage of 90% band')
    axs[1, j].set_xlabel('References per site')
    panel(axs[0, j], 'abc'[j]); panel(axs[1, j], 'def'[j])
axs[1, 1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.3), ncol=5, fontsize=6.8)
fig.subplots_adjust(wspace=0.42, hspace=0.35); fig.savefig(F + 'Fig7.pdf'); plt.close(fig)
