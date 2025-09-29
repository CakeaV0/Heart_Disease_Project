# 📑 Heart Disease Project Report

## Dataset
- **Source**: UCI ML Repository
- **Instances**: 303 (Cleveland subset)
- **Features**: 13 predictors + 1 target
- **Target**: `num` → 0 (no disease) vs 1–4 (presence of disease)

## Preprocessing
- Filled missing values in `ca` and `thal`.
- Converted categorical attributes (`cp`, `restecg`, `slope`, `thal`) using encoding.
- Standardized numeric features (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`).

## Dimensionality Reduction
- PCA reduced dimensionality while keeping **95% variance**.
- ~8 components were enough.

## Feature Selection
- Top features: `cp`, `thalach`, `oldpeak`, `ca`, `thal`, `sex`.

## Models (before tuning)
| Model          | Accuracy | Precision | Recall | F1  | AUC |
|----------------|----------|-----------|--------|-----|-----|
| Logistic Reg   | ~0.82    | ~0.81     | ~0.84  | ~0.82 | ~0.88 |
| Decision Tree  | ~0.75    | ~0.74     | ~0.76  | ~0.75 | ~0.78 |
| Random Forest  | ~0.85    | ~0.83     | ~0.86  | ~0.84 | ~0.90 |
| SVM (RBF)      | ~0.86    | ~0.84     | ~0.87  | ~0.85 | ~0.91 |

## Tuned Models
- **Random Forest**: 400 trees, depth=10 → AUC ~0.91  
- **SVM**: C≈10, gamma≈0.01 → AUC ~0.92  

## Final Model
- ✅ **Chosen model**: Tuned SVM  
- Exported as: `models/final_model.pkl`

---

⚠️ **Disclaimer**: Research/educational use only. Not for clinical decision-making.
