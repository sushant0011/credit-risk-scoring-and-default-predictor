# Credit Risk Scoring & Default Predictor

Customer ke data se predict karta hai ki woh 2 saal me serious delinquency (default) karega ya nahi,
aur ek **credit score (300-850)** + **risk band** deta hai.

## Quick start
```bash
pip install -r requirements.txt
python run_pipeline.py        
streamlit run app.py          
```

## Real dataset use karna (recommended for submission)
Kaggle "Give Me Some Credit" ka `cs-training.csv` download karke `data/` folder me rakho.
Code automatically use karega (schema same hai). Warna synthetic data banta hai.

## Structure
| File | Kaam |
|---|---|
| `src/data.py` | data load, synthetic generator, cleaning, feature engineering |
| `src/scorecard.py` | WoE/IV binning, PDO scaling, risk bands, scorecard points |
| `src/evaluate.py` | AUC, Gini, KS, PR-AUC, threshold tuning, PSI |
| `run_pipeline.py` | poora pipeline |
| `app.py` | Streamlit app |
| `outputs/` | plots, model_comparison.csv, information_value.csv, scorecard_points.csv, risk_bands.csv |

## Methodology
1. Stratified split: train / validation / test (60/20/20) - split pehle, preprocessing baad me (no leakage).
2. Cleaning: 96/98 special codes, outlier capping, median imputation + missing flag.
3. Features: TotalPastDue, IncomePerPerson, HasSevereDelinq.
4. WoE binning + Information Value se feature selection (IV 0.02-0.5, correlation > 0.85 drop).
5. Models: Logistic Regression (WoE) = scorecard, Random Forest, XGBoost (imbalance handled via class weights).
6. Threshold validation set par F1 se tune (0.5 imbalanced data me galat hota hai).
7. Scorecard: Score = Offset + Factor x ln(odds_good), base 600 @ 20:1 odds, PDO = 20.
8. Metrics: ROC-AUC, Gini, KS, PR-AUC, precision/recall/F1, calibration, PSI.
9. Explainability: SHAP (XGBoost).

## Limitations
- Synthetic data par results real-world ke barabar nahi hote; real data par AUC ~0.85 expected hai.
- Accuracy misleading hai (94% bina model ke bhi mil jaati hai); recall/PR-AUC/KS dekho.
- Fairness (age jaisa feature) aur regulatory compliance production me alag se check karni hogi.
