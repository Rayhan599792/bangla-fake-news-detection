# Reliable and Explainable Deep Learning for Bangla Fake News Detection

Final Year Design Project (FYDP), Department of CSE, Daffodil International University.

- **Student:** Rayhan Bhuyan
- **Supervisor:** Muhammed Masum Bakaul, Senior Lecturer
- **Co-supervisor:** Tapasy Rabeya, Lecturer

**Live demo:** https://bangla-fake-news-detection.streamlit.app/

The project detects whether a Bangla news article is **fake or real**, explains each decision at word level, and checks that the model is **reliable**: no data leakage, calibrated confidence and no shortcut cues.

## Phase-I results

All models were tested on 8,310 unseen articles from a cleaned, leakage-free split of BanFakeNews-2.0.

| Model | Accuracy | Precision (Fake) | Recall (Fake) | Macro-F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression (TF-IDF) | 94.7% | 83.7% | 82.3% | 0.899 | 0.962 |
| Linear SVM (TF-IDF) | 94.6% | 83.3% | 82.2% | 0.898 | 0.962 |
| Random Forest (TF-IDF) | 94.7% | 92.9% | 71.5% | 0.889 | 0.927 |
| Complement Naive Bayes (TF-IDF) | 92.3% | 73.2% | 80.4% | 0.860 | 0.920 |
| **BanglaBERT (fine-tuned)** | **97.5%** | **96.2%** | **87.8%** | **0.952** | **0.985** |

Key findings:

- **Data audit.** The provided dataset split had 660 identical articles in both train and test, plus contradictory labels. After cleaning there are 55,398 articles (15.7% fake) and a new 70/15/15 split with no shared articles.
- **Calibration.** BanglaBERT's confidence is well calibrated: its Expected Calibration Error (ECE) is 0.021, and 0.011 after temperature scaling.
- **Shortcut test.** When publisher names, bylines and dates are masked, BanglaBERT's macro-F1 drops from 0.952 to 0.805. Logistic Regression drops only from 0.899 to 0.882. BanglaBERT therefore partly relies on news-agency bylines, and fixing this is the first task of Phase II.

## Web application

**Live demo: https://bangla-fake-news-detection.streamlit.app/**

The Phase-I prototype runs the TF-IDF + Logistic Regression model. It shows the verdict, the model's confidence and the words that pushed the decision towards Fake (orange) or Real (blue).

```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Repository structure

| Path | Contents |
|---|---|
| `code/01_data_prep.py` | Data audit, cleaning and leakage-free split |
| `code/02_eda.py` | Exploratory analysis figures |
| `code/03_baselines.py` | TF-IDF baselines and shortcut tests |
| `code/05_banglabert_analysis.py` | BanglaBERT shortcut test and error analysis |
| `notebooks/BanglaFake_Full_Pipeline.ipynb` | All Phase-I results in one Google Colab notebook |
| `notebooks/04_banglabert_colab.ipynb` | BanglaBERT fine-tuning, calibration and shortcut test |
| `app/` | Streamlit web application |
| `models/tfidf_lr.joblib` | Trained model used by the app |
| `results/`, `banglabert_results/` | Metrics (CSV/JSON) and figures |
| `diagrams/` | Workflow, activity and use case diagrams |
| `report/` | Phase-I progress report |

## Data

The project uses the **BanFakeNews-2.0** dataset ([paper](https://aclanthology.org/2025.indonlp-1.12), [data](https://data.mendeley.com/datasets/kjh887ct4j)). The dataset is not included in this repository because of its size. To re-run the scripts, download it into `archive/`, then run `code/01_data_prep.py`.

## Phase II plan

- Retrain BanglaBERT with source names, bylines and dates masked, to remove the shortcut.
- Explain BanglaBERT's predictions with SHAP and LIME, and compare the two methods.
- Test the model on recent fact-checked Bangla news.
- Deploy the final web application with BanglaBERT and its explanations.
