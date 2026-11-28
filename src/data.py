"""Player behaviour data.

The model is designed for the Kaggle "Predict Online Gaming Behavior" dataset
(40,034 players). Kaggle requires a login to download, so this repo also ships
`generate_synthetic()`, which produces data with the same schema and realistic
relationships so everything runs out of the box. To use the real data, save it
as data/online_gaming_behavior_dataset.csv and pass --data to train.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
REAL_PATH = DATA_DIR / "online_gaming_behavior_dataset.csv"
TARGET = "EngagementLevel"
LEVELS = ["Low", "Medium", "High"]

NUMERIC = [
    "Age", "PlayTimeHours", "InGamePurchases", "SessionsPerWeek",
    "AvgSessionDurationMinutes", "PlayerLevel", "AchievementsUnlocked",
]
CATEGORICAL = ["Gender", "Location", "GameGenre", "GameDifficulty"]


def generate_synthetic(n: int = 40_000, seed: int = 42) -> pd.DataFrame:
    """Synthetic players: engagement is driven mainly by session frequency and length."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "PlayerID": np.arange(9000, 9000 + n),
        "Age": rng.integers(15, 50, n),
        "Gender": rng.choice(["Male", "Female"], n, p=[0.6, 0.4]),
        "Location": rng.choice(["USA", "Europe", "Asia", "Other"], n, p=[0.4, 0.3, 0.2, 0.1]),
        "GameGenre": rng.choice(["Action", "RPG", "Simulation", "Sports", "Strategy"], n),
        "GameDifficulty": rng.choice(["Easy", "Medium", "Hard"], n, p=[0.5, 0.3, 0.2]),
        "SessionsPerWeek": rng.integers(0, 20, n),
        "AvgSessionDurationMinutes": rng.integers(10, 180, n),
        "InGamePurchases": rng.binomial(1, 0.2, n),
        "PlayTimeHours": rng.uniform(0, 24, n).round(2),
        "PlayerLevel": rng.integers(1, 100, n),
    })
    df["AchievementsUnlocked"] = (df.PlayerLevel * rng.uniform(0.2, 0.6, n)).astype(int)
    score = (
        0.18 * df.SessionsPerWeek
        + 0.015 * df.AvgSessionDurationMinutes
        + 0.4 * df.InGamePurchases
        + 0.004 * df.PlayerLevel
        - 0.25 * (df.GameDifficulty == "Hard")
        + rng.normal(0, 0.6, n)
    )
    df[TARGET] = pd.cut(score, bins=[-np.inf, *np.quantile(score, [0.26, 0.74]), np.inf], labels=LEVELS).astype(str)
    return df


def load_data(path: Path | None = None) -> tuple[pd.DataFrame, str]:
    if path is not None:
        return pd.read_csv(path), f"real data ({path.name})"
    if REAL_PATH.exists():
        return pd.read_csv(REAL_PATH), "real Kaggle data"
    return generate_synthetic(), "synthetic data (same schema as Kaggle)"
