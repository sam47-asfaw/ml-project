# Student score predictor

Predicts a student's reading score from their math and writing scores and five background details. It covers the whole path of a small machine learning project: exploring the data, comparing models, training the best one and serving it from a web form.

![The web form, with a predicted reading score circled in red](demo/screenshot.png)

**Try it:** download [`demo/index.html`](demo/index.html) and open it in a browser. It holds the trained model, so it needs no server and no Python.

## Run it

You need Python 3.12 or newer.

```bash
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m src.pipeline.train_pipeline  # compares nine models and saves the best, in seconds
python app.py                          # opens the form at http://127.0.0.1:5000
```

The form uses a small API that you can call yourself:

```bash
curl http://127.0.0.1:5000/api/predict -H "Content-Type: application/json" -d '{
  "gender": "female", "race_ethnicity": "group C",
  "parental_level_of_education": "some college", "lunch": "standard",
  "test_preparation_course": "completed", "math_score": 69, "writing_score": 88}'
```

## Results

The models are compared by 5-fold cross-validation on 800 students. Only the winner is then scored on the 200 students held back.

| Model | Cross-validated RMSE, in points |
| --- | --- |
| **Ridge** | **3.98** |
| Linear Regression | 3.98 |
| Lasso | 4.24 |
| CatBoost | 4.34 |
| AdaBoost | 4.38 |
| Random Forest | 4.41 |
| XGBoost | 4.84 |
| K-Neighbors | 5.89 |
| Decision Tree | 5.95 |

On the held-back students, Ridge has an R² of 0.918 and an RMSE of 4.30 points. 8 in 10 of its predictions are within 5.7 points.

## Limits

- The math and writing scores do nearly all the work. A Ridge model given only those two reaches an R² of 0.912.
- The background details move a prediction by a point or so, sometimes the opposite way to what you might expect, because the other scores already reflect them.
- The data is one public set of 1,000 students. This is a learning project, so don't use it to judge real students.

## What's where

| Path | What it does |
| --- | --- |
| `data/stud.csv` | The dataset, [Students Performance in Exams](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams) |
| `notebooks/` | Exploring the data (`eda.ipynb`) and the first model comparison (`model_training.ipynb`) |
| `src/components/` | Reading the data, transforming it and training |
| `src/pipeline/` | The training command and the predictor |
| `web/index.html`, `app.py` | The web form and the server behind it |
| `scripts/build_demo.py` | Rebuilds `demo/index.html` after you retrain |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```
