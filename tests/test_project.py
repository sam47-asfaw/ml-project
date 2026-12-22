import json

import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor

from app import create_app
from src.components.data_ingestion import load_data, split_data
from src.components.model_trainer import candidate_models
from src.exception import InvalidStudentError, ModelNotTrainedError, ScorePredictorError
from src.pipeline import train_pipeline
from src.pipeline.predict_pipeline import Predictor
from src.schema import FEATURES
from src.webpage import export_linear_model

STUDENT = {
    "gender": "female",
    "race_ethnicity": "group C",
    "parental_level_of_education": "some college",
    "lunch": "standard",
    "test_preparation_course": "completed",
    "math_score": 69,
    "writing_score": 88,
}


@pytest.fixture(scope="session")
def artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("artifacts")
    models = {"Tree": DecisionTreeRegressor(max_depth=1), "Ridge": Ridge()}
    train_pipeline.run(output=directory, models=models)
    return directory


@pytest.fixture(scope="session")
def predictor(artifacts):
    return Predictor(artifacts)


@pytest.fixture(scope="session")
def client(artifacts):
    return create_app(artifacts).test_client()


def test_split_keeps_80_percent_for_training():
    train, test = split_data(load_data())
    assert (len(train), len(test)) == (800, 200)
    assert not set(train.index) & set(test.index)


@pytest.mark.parametrize(
    "column, value", [("math_score", 101), ("lunch", "packed"), ("reading_score", None)]
)
def test_bad_data_is_refused(tmp_path, column, value):
    df = load_data()
    df[column] = df[column].astype(object)
    df.loc[0, column] = value
    path = tmp_path / "bad.csv"
    df.to_csv(path, index=False)
    with pytest.raises(ScorePredictorError):
        load_data(path)


def test_missing_column_is_refused(tmp_path):
    path = tmp_path / "bad.csv"
    load_data().drop(columns="lunch").to_csv(path, index=False)
    with pytest.raises(ScorePredictorError, match="lunch"):
        load_data(path)


def test_all_nine_models_are_candidates():
    assert len(candidate_models()) == 9


def test_training_picks_the_most_accurate_model(predictor):
    assert predictor.metrics["model"] == "Ridge"
    assert predictor.metrics["test"]["r2"] > 0.9


def test_prediction_is_close_to_a_real_student(predictor):
    # Row 2 of the dataset, whose reading score is 90.
    assert predictor.predict(STUDENT) == pytest.approx(90, abs=8)


def test_prediction_stays_between_0_and_100(predictor):
    assert predictor.predict({**STUDENT, "math_score": 0, "writing_score": 0}) >= 0
    assert predictor.predict({**STUDENT, "math_score": 100, "writing_score": 100}) <= 100


@pytest.mark.parametrize(
    "change",
    [
        {"math_score": 101},
        {"math_score": -1},
        {"math_score": "nan"},
        {"math_score": None},
        {"writing_score": "abc"},
        {"gender": ""},
        {"lunch": ["standard"]},
    ],
)
def test_invalid_students_are_refused(predictor, client, change):
    student = {**STUDENT, **change}
    with pytest.raises(InvalidStudentError):
        predictor.predict(student)
    response = client.post("/api/predict", json=student)
    assert response.status_code == 400
    assert next(iter(change)) in response.json["error"]


@pytest.mark.parametrize("body", ["not json", "[]", "null"])
def test_api_refuses_a_body_that_is_not_an_object(client, body):
    response = client.post("/api/predict", data=body, content_type="application/json")
    assert response.status_code == 400


def test_api_predicts(client, predictor):
    response = client.post("/api/predict", json=STUDENT)
    assert response.status_code == 200
    assert response.json == {"reading_score": predictor.predict(STUDENT)}


def test_page_is_filled_in(client):
    page = client.get("/").text
    assert "__PAGE_DATA__" not in page
    data = page.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(data)["metrics"]["model"] == "Ridge"


def test_exported_model_matches_the_real_one(predictor):
    exported = export_linear_model(predictor.model)
    students = load_data()[FEATURES]
    by_hand = pd.Series(exported["intercept"], index=students.index)
    for name, weights in exported["categories"].items():
        by_hand += students[name].map(weights).astype(float)
    for name, weight in exported["scores"].items():
        by_hand += students[name] * weight
    assert by_hand.to_numpy() == pytest.approx(predictor.model.predict(students))


def test_untrained_model_says_how_to_train(tmp_path):
    with pytest.raises(ModelNotTrainedError, match="train_pipeline"):
        Predictor(tmp_path)
