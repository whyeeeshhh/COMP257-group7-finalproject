# Group7_comp257Project

COMP 257 final project - face recognition on the UMIST cropped dataset.

Group 7: Abdallah Fardin Divkar, Aswin Aji, Vaishnavi Aju, Wilfred Monye

## Setup

Put `umist_cropped.mat` in this folder (it is not committed). Python 3.10+ with
numpy, pandas, matplotlib, seaborn, scipy, scikit-learn, tensorflow, joblib, umap-learn, opencv-python.

## Run order

| script | what it does |
|---|---|
| `data_preparation.py` | loads the .mat into a DataFrame, removes duplicates, stratified 70/15/15 split, fits the StandardScaler on train |
| `eda_and_pca_clustering.py` | data exploration (histograms, outliers, duplicates), PCA, K-Means, DBSCAN, hierarchical, GMM |
| `clustering_w_pca.py` | clustering experiments and tuning on PCA features, saves results to `results/pca` |
| `brightness_experiment.py` | effect of brightness normalisation on clustering |
| `clustering_summary.py` | PCA 10/20/50/100 comparison and the final clustering figures for the report |
| `autoencoder_clustering.py` | autoencoder vs PCA, autoencoder + K-Means / DBSCAN |
| `Wilfred_UMAP_KMeans.py` | UMAP + K-Means |
| `neural_network.py` | first CNN, ANN, LSTM, GRU and SOM experiments |
| `ann_clustering_enhancement.py` | ANN with K-Means distance features |
| `final_classifier.py` | final CNN: hyperparameter search, metrics on validation / test, cluster-feature version |

`data_preparation.py` has to run first, the other scripts read `data/processed/umist_split.npz`.
The notebooks (`COMP257_Group_7_FinalProject.ipynb`, `AE_KM_DB.ipynb`) are the same work as the matching scripts, with outputs.

## Outputs

- `models/` trained models and the fitted pixel scaler
- `results/` figures and csv tables used in the report
- `Group7_COMP257_Project_Report.docx` project report
