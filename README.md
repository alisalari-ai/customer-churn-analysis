# 📊 Customer Churn Analysis

> **Predict and understand telecom customer churn with production-grade Python.**

---

## 🎯 Overview

This repository demonstrates an end-to-end **customer churn prediction**
pipeline built with industry-standard tools. It generates a realistic
synthetic telecom dataset, preprocesses it, trains two classifiers
(**Logistic Regression** and **Random Forest**), and produces a clean
evaluation summary — all reproducible with a single command.

---

## 💼 Business Context

Every month, telecom operators lose revenue when subscribers leave.
Acquiring a new customer costs **5-7×** more than retaining an existing one.
By identifying churn-risk customers early, the business can:

- Launch targeted retention campaigns
- Reduce involuntary churn (payment failures, poor support)
- Improve customer lifetime value (CLV)

The model in this project flags high-risk segments so that marketing
and CS teams can act *before* the customer clicks "cancel".

---

## 🛠️ Tech Stack

| Layer       | Tool            |
|-------------|-----------------|
| Language    | Python 3.10+     |
| Data        | pandas, numpy    |
| ML          | scikit-learn     |
| Reporting   | JSON evaluation summary |

---

## 📁 Project Structure

```
customer-churn-analysis/
├── README.md
├── requirements.txt
├── .gitignore
└── src/
    ├── data_generator.py   # synthetic data builder
    └── train.py            # preprocessing + model training + evaluation
```

---

## 🚀 How to Run

```bash
# 1. Clone the repo
git clone https://github.com/<your-org>/customer-churn-analysis.git
cd customer-churn-analysis

# 2. (Optional) create a virtual environment
python -m venv .venv && source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate data (optional – train.py auto-generates if no CSV exists)
python src/data_generator.py

# 5. Train & evaluate
python src/train.py
```

The script prints classification reports and saves
`src/evaluation_summary.json` with precision, recall, F1, and ROC-AUC
for both models.

---

## 📈 Key Learning Outcomes

| # | Skill | Detail |
|---|-------|--------|
| 1 | **Synthetic data engineering** | Build realistic datasets that respect domain constraints |
| 2 | **Preprocessing** | LabelEncoder, StandardScaler, stratified train/test split |
| 3 | **Model training** | Logistic Regression (interpretable baseline) & Random Forest (non-linear) |
| 4 | **Evaluation** | Accuracy, Precision, Recall, F1, ROC-AUC — and why recall matters most for churn |
| 5 | **Business interpretation** | Translate model metrics into actionable retention strategies |
| 6 | **Reproducibility** | Fixed random seeds, versioned requirements, JSON summary |

---

## 📝 Evaluation Summary (sample output)

```json
{
  "logistic_regression": {
    "accuracy": 0.82,
    "precision": 0.71,
    "recall": 0.63,
    "f1_score": 0.67,
    "roc_auc": 0.85
  },
  "random_forest": {
    "accuracy": 0.86,
    "precision": 0.78,
    "recall": 0.70,
    "f1_score": 0.74,
    "roc_auc": 0.89
  }
}
```

*(Actual numbers will vary — the values above are illustrative.)*

---

## 📄 License

MIT — free to use, modify, and distribute.

---

**Built with ❤️ for production-ready ML education.**