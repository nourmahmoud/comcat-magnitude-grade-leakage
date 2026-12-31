# Data and code: target leakage in ComCat magnitude quality grades

Snapshot of the USGS ComCat catalog, minimum magnitude 4.5, worldwide, 1 January 2015 to 10 December 2025, retrieved on 5 December 2026
(81,237 events, 22 fields; 78,522 after cleaning: 56,440 training, 22,082 test).
SHA-256 of the snapshot: 8329c3d267b9fd975af1ee9e2d18bb0996afc2e29d836e8326ccc8b3140a73a6

## data
- comcat_snapshot_2026-12-05.csv: all retrieved events with every field as returned
- event_ids_split_grade.csv: identifier, split and grade of the modelled events
- lookup_table.csv: the lookup rule (class counts in training, predicted class) for each magnitude type and magNst
- station_magnitude_sample.csv: 490 sampled events with the scatter of their station mb values

## code (Python 3.11, requirements.txt)
Set CSV to the snapshot and OUT to an output folder with the sub folders pathA, review and rev2.
Main analysis: `python 09_pathA_analysis.py CSV OUT/pathA PART`, with PART one of data, temporal, seeds, cv and shap, then `python 12_pathA_figures.py CSV OUT/pathA FIGURES`.
Checks: `python 19_review_data.py CSV OUT/review`, `python 20_review_models.py CSV OUT/review pred,seeds,dnnT,nst,tune,pca,thr,clean,spatial`.
Revision: `python 26_rev_data.py CSV OUT/rev2`, `python 27_rev_models.py CSV OUT/rev2 tune,weight,pca,thr,boot`,
`python 28_station_magnitudes.py CSV OUT/rev2` (needs the internet), `python 29_station_weights.py OUT/rev2`, `python 30_rev_figures.py ROOT`.
Figure 1: `python 37_fig1_design.py CSV FIGURES`. The figures were drawn in a separate environment with matplotlib 3.11.2.
Script 27 also reads the results of script 20. XGBoost uses the GPU (tree_method gpu_hist).
DNN runs are not bitwise reproducible across thread settings: two runs of the tuned S1 network gave 94.67% and 94.82%.
