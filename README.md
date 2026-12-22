# Smart Grid Stability Classifier

Predicts whether a 4-node decentralised smart grid (one producer, three consumers) is **stable** or **unstable** from 11 design parameters, with a Streamlit app and SHAP explanations.

## Dataset provenance
Arzamasov, V. (2018). *Electrical Grid Stability Simulated Data*. UCI Machine Learning Repository. https://doi.org/10.24432/C5PG66. License: CC BY 4.0. The data are simulated (10,000 rows), so real grids may behave differently.

## Project layout
- `notebooks/Grid_Stability_Datta.ipynb`: the full workflow (Sections 01 to 08).
- `features.py`: feature engineering and input validation shared by the notebook and the app.
- `app.py`: Streamlit app.
- `models/`: saved pipeline (`grid_pipeline.joblib`), `metadata.json`, `background.csv`.
- `data/`: place the original UCI file as `data/electrical_grid_stability.csv`; the notebook writes `data/grid_clean.csv`.

## Run it locally
```
pip install -r requirements.txt
streamlit run app.py
```
Run the commands from the project folder. To rebuild the model, run the notebook from top to bottom (about 10 minutes).

## Result (held-out test set, used once)
MLP (128 hidden units) with isotonic calibration: F1 0.987, recall 0.989, ROC-AUC 0.998. Errors occur only for designs very close to the stability boundary.

## Limitations
Simulated data; valid only inside the documented input ranges; borderline designs should be confirmed by a full simulation. Regression uncertainty and clustering outputs do not apply to this classification task.
