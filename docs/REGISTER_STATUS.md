# Change register status

"Tool ready" means code exists but has not been run on the real data needed for a result.

| ID | Status | Note |
|---|---|---|
| D-01 | Needs data | Verify a local exoTrain.csv with `python -m src.audit_data` |
| D-02 | Partial | URL and hashes recorded; version and download date unknown |
| D-03 | Blocked | Public CSVs have no identifiers |
| D-04 | Partial | Secondary sources only |
| D-05 | Tool ready | `src/labels.py`; needs per-target evidence |
| D-06, D-07 | Tool ready | `src.audit_data`, `src.artifact_check`; cause of zero median still unknown |
| D-08 | Partial | Original preparation is undocumented upstream |
| D-09 | Blocked | Needs light curves from MAST and target IDs |
| D-10 | Done | Raw read-only; processed layer has a manifest |
| L-01, L-02 | Tool ready | `src/splits.py`, `--groups`; needs IDs |
| L-03, L-05 | Blocked | Needs IDs and new, never-inspected data |
| L-04 | Done | Disclosed |
| P-01 | Open | Investigation needs the source files |
| P-02, P-03, P-04 | Done | `configs/preprocessing.json` |
| P-05, P-08 | Done | Baseline values unchanged |
| P-06, P-07 | Tool ready | `src.injection` |
| P-09 | Done | Python/JavaScript test |
| M-01, M-02 | Done | Model unchanged; architecture checked against ONNX |
| M-03 | Partial | Checkpoint provenance not recorded at training time |
| M-04 to M-08, M-10 | Tool ready | `src.train` options; needs training runs |
| M-09 | Done | Model card and run record |
| M-11 | Tool ready | `src.diagnose_cnn`, `src.artifact_check` |
| E-01 to E-05 | Done for OOF | `src.report_oof` |
| E-06 | Done | Evaluation reads the saved threshold |
| E-07 | Blocked | Needs a new holdout |
| E-08 | Tool ready | `src.injection` |
| E-09 | Blocked | Needs other campaigns |
| E-10 | Done | README marks recorded and reproduced values |
| A-01 to A-07 | Tool ready | `src/diagnostics.py`, flux-only and approximate |
| A-08, A-09, A-10 | Blocked | Need catalogue, pixel and centroid data |
| A-11, S-03, S-04 | Done | Wording |
| S-01, S-02, S-05, S-07, S-08 | Done | |
| S-06 | Partial | Parity test needs `models/model.keras`; one star matches the app score |
| S-09 | Done | ONNX smoke test and CI (CI not yet run) |
| S-10 | Partial | Copies configs; image not built here |
| S-11, S-12 | Done | New runs go to `runs/` |
| Research extensions | Not started | Literature review first |
| H100/H200 LLM plan | Not started | No corpus or task defined |
| Publication (Phase 6) | Not started | |
