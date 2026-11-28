from src.data import CATEGORICAL, LEVELS, NUMERIC, TARGET, generate_synthetic
from src.model import random_forest


def test_synthetic_schema():
    df = generate_synthetic(2000)
    assert set(NUMERIC + CATEGORICAL + [TARGET]) <= set(df.columns)
    assert set(df[TARGET]) == set(LEVELS)


def test_model_beats_chance():
    df = generate_synthetic(4000)
    X, y = df[NUMERIC + CATEGORICAL], df[TARGET]
    model = random_forest().fit(X[:3000], y[:3000])
    assert (model.predict(X[3000:]) == y[3000:]).mean() > 0.6
