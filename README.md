# RA-FedEM: Reference-Anchored Federated Mitigation of Sensor Drift

Code and raw results for the manuscript *"Reference-Anchored Federated Mitigation of Sensor Drift in Multi-Sensor IoT Monitoring: Predictable Error and Error-Triggered Reference Scheduling"* (L. K. Lonkar, B. Malarkodi), submitted to *Pervasive and Mobile Computing* (Elsevier).

Repository: https://github.com/Lucky382299/RA_FedEM

RA-FedEM combines a reference-free spike layer (federated consensus threshold) with a reference-anchored gain/offset Kalman filter, learns a shared drift prior from summed grid log-likelihoods (compatible with secure aggregation), gives each corrected value a self-correcting error band (innovation-adaptive drift + adaptive conformal inference) and requests the next reference when that band exceeds a tolerance (probe-split scheduling keeps a few random probes for calibrating the band; a self-configuring rule chooses the interval for a target error).

## Data (all public)
| Dataset | Source |
|---|---|
| UCI Air Quality | https://doi.org/10.24432/C59K5F |
| UCI Gas Sensor Array Drift | https://archive.ics.uci.edu/dataset/224 |
| eICU-CRD demo 2.0.1 | https://doi.org/10.13026/4mxk-na84 |
| MIMIC-IV demo 2.2 | https://doi.org/10.13026/dp1f-ex47 |

`kaggle/cell1_download.py` downloads everything into `/kaggle/working/rafem_data`.

## Reproduce
Run the cells in a Kaggle notebook (CPU, Internet on) in this order. Each cell writes CSV files to `/kaggle/working/rafem_results/<experiment>` and a zip of them.

| Cell | Experiment | Manuscript | Time |
|---|---|---|---|
| `cell1_download.py` | data download | - | ~3 min |
| `cell2_E1_airquality.py` | E1: real drift, reference intervals, detection, secure aggregation | Tables 3-4, Figs. 2-3 | ~2 min |
| `cell3_E2_gasdrift.py` | E2: per-feature drift tracking on the gas array | Table 10 (feature tracking) | ~2 min |
| `cell4_E3_clinical.py` | E3: federated ICU early warning with injected faults | Table 8, Fig. 8 | ~45 min |
| `cell5_E4_propagation_design_rule.py` | E4: cross-sensor propagation, predicted vs observed error | Table 11, Fig. 4 | ~2 min |
| `cell6_E5_gas_classifier_update.py` | E5: classifier update with forgetting | Table 10, Fig. 9 | ~5 min |
| `cell7_E6_clinical_v2.py` | E6: learned spike threshold, anchor-verified aggregation | Table 9 | ~25 min |
| `cell8_E7_scheduling_coverage.py` | E7: error-triggered scheduling, adaptive conformal coverage | Table 5, Figs. 5-6 | ~15 min |
| `cell9_E8_probe_split_selfconfig.py` | E8: probe-split scheduling, self-configuring interval (downloads its own data) | Tables 6-7, Fig. 7 | ~10 min |
| `pi/pi_bench.py` | micro-benchmark of each layer (run on the device) | Table 12 | ~2 min |
| `pi/pi_deploy.py` | E9: 4 sites + server over TCP: Diffie-Hellman pairwise masks, secure aggregation with dropout recovery, live streaming with reference requests (`--drop 4` for the dropout test) | Table 12, Section "Edge cost and deployment" | ~5 min |

`results/` contains the raw outputs used in the manuscript. `python analysis/make_figs.py` regenerates every figure into `figures/` from these files.

## Licence
MIT (code). Datasets keep their own licences.


`figures/fig1_drawio.py` redraws the framework diagram (Fig. 1).
