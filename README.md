# Player Engagement Predictor

Classifies game players into **Low / Medium / High engagement** from their behaviour, so a studio can target retention offers before players churn. Comes with a Streamlit app for live predictions.

![Confusion matrix](reports/confusion_matrix.png)

## Data

Built for the Kaggle [Predict Online Gaming Behavior](https://www.kaggle.com/datasets/rabieelkharoua/predict-online-gaming-behavior-dataset) dataset (40,034 players, 13 columns). It covers age, gender, location, game genre and difficulty, play time, sessions per week, average session length, in-game purchases, player level, achievements, and the engagement label.

> **Note:** Kaggle requires a login to download, so the repo also includes `generate_synthetic()`. It creates 40,000 players with the same schema, and engagement in that data is driven mainly by session frequency, session length and purchases. The results below are on that synthetic data. To train on the real dataset, save it as `data/online_gaming_behavior_dataset.csv` (or pass `--data path.csv`) and rerun; no code changes needed.

## Approach

- One scikit-learn `Pipeline`: scaling and one-hot encoding, then the classifier.
- Baseline: multinomial logistic regression. Main model: random forest (300 trees).
- Stratified 80/20 train/test split; metrics are accuracy and macro F1, since the classes are imbalanced (Medium ≈ 48%).
- Permutation importance to see which behaviours actually drive the prediction.

## Results (synthetic data, 8,000 test players)

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic regression | 0.786 | 0.787 |
| Random forest | 0.779 | 0.777 |

The two are tied here because the synthetic engagement score is mostly linear, which is a useful reminder to always check a simple baseline. On the real Kaggle data, the non-linear random forest is expected to have the edge.

![Feature importance](reports/feature_importance.png)

**Sessions per week** and **average session length** dominate. On synthetic data this mostly reflects how the data was generated; the same plot on the real dataset shows which behaviours a retention team should target.

## Interactive app

```bash
streamlit run app.py
```

Set a player's profile with sliders to see predicted engagement, class probabilities and a suggested retention action.

## Run it yourself

```bash
pip install -r requirements.txt
python train.py     # or: python train.py --data data/online_gaming_behavior_dataset.csv
pytest -q
streamlit run app.py
```

## Project structure

```
├── src/
│   ├── data.py    # loader + synthetic data generator (Kaggle schema)
│   └── model.py   # preprocessing + model pipelines
├── train.py       # training, evaluation, plots
├── app.py         # Streamlit app
├── tests/
└── reports/       # metrics.json, confusion matrix, feature importance
```

## Tech stack

Python · pandas · scikit-learn · Matplotlib · Streamlit · pytest

---
Built by **Jignesh Vaghela** · [LinkedIn](https://www.linkedin.com/in/jigneshvaghela0205)
