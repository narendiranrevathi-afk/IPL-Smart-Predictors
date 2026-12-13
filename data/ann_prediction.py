import os
import joblib
import pandas as pd
import numpy as np

from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error


# =====================================
# FILE PATHS
# =====================================

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    DATA_DIR,
    "Ball_By_Ball_Match_Data.csv"
)

MODEL_PATH = os.path.join(
    DATA_DIR,
    "ann_score_model.pkl"
)


# =====================================
# FEATURES
# =====================================

FEATURES = [
    "current_runs",
    "overs_completed",
    "wickets_lost",
    "current_run_rate",
    "innings"
]


# =====================================
# PREPARE TRAINING DATA
# =====================================

def prepare_ann_data():

    df = pd.read_csv(
        DATASET_PATH,
        usecols=[
            "ID",
            "Innings",
            "Overs",
            "BallNumber",
            "TotalRun",
            "IsWicketDelivery"
        ]
    )

    df = df[
        df["Innings"].isin([1, 2])
        & df["Overs"].between(0, 19)
    ].copy()

    df = df.sort_values(
        ["ID", "Innings", "Overs", "BallNumber"]
    )

    # Total runs and wickets in each over
    over_data = df.groupby(
        ["ID", "Innings", "Overs"],
        as_index=False
    ).agg(
        over_runs=("TotalRun", "sum"),
        over_wickets=("IsWicketDelivery", "sum")
    )

    samples = []

    # Process each match innings
    for (match_id, innings), group in over_data.groupby(
        ["ID", "Innings"]
    ):

        group = group.sort_values("Overs").copy()

        group["current_runs"] = group[
            "over_runs"
        ].cumsum()

        group["wickets_lost"] = group[
            "over_wickets"
        ].cumsum()

        final_score = group["over_runs"].sum()

        for _, row in group.iterrows():

            overs_completed = int(row["Overs"]) + 1

            current_runs = int(row["current_runs"])

            wickets_lost = int(row["wickets_lost"])

            current_run_rate = (
                current_runs / overs_completed
            )

            samples.append({

                "match_id": match_id,

                "current_runs": current_runs,

                "overs_completed": overs_completed,

                "wickets_lost": wickets_lost,

                "current_run_rate": current_run_rate,

                "innings": int(innings),

                "final_score": int(final_score)

            })

    training_data = pd.DataFrame(samples)

    training_data = training_data.dropna()

    return training_data


# =====================================
# TRAIN ANN MODEL
# =====================================

def train_ann_model():

    print("\nPreparing IPL training data...")

    data = prepare_ann_data()

    X = data[FEATURES]

    y = data["final_score"]

    groups = data["match_id"]

    print("Training samples:", len(data))

    # Keep matches separate during testing
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    # ANN architecture
    model = make_pipeline(

        StandardScaler(),

        MLPRegressor(

            hidden_layer_sizes=(64, 32),

            activation="relu",

            solver="adam",

            max_iter=300,

            early_stopping=True,

            random_state=42

        )

    )

    print("\nTraining ANN...")

    model.fit(X_train, y_train)

    # Test model
    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    print("\nANN TRAINING COMPLETED")

    print("Mean Absolute Error:", round(mae, 2))

    # Save trained model
    joblib.dump(model, MODEL_PATH)

    print("\nModel saved successfully!")

    print("Model location:", MODEL_PATH)

    return model


# =====================================
# LOAD TRAINED MODEL
# =====================================

def load_ann_model():

    if os.path.exists(MODEL_PATH):

        return joblib.load(MODEL_PATH)

    return None


# =====================================
# PREDICT FINAL SCORE
# =====================================

def predict_ann_score(
    current_runs,
    overs_completed,
    wickets_lost,
    innings=1
):

    model = load_ann_model()

    if model is None:

        return None

    current_run_rate = (

        current_runs / overs_completed

        if overs_completed > 0 else 0

    )

    input_data = pd.DataFrame([{

        "current_runs": current_runs,

        "overs_completed": overs_completed,

        "wickets_lost": wickets_lost,

        "current_run_rate": current_run_rate,

        "innings": innings

    }])

    prediction = model.predict(input_data)[0]

    prediction = max(current_runs, prediction)

    return round(float(prediction))


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    train_ann_model()

    print("\nTESTING ANN PREDICTION")

    predicted_score = predict_ann_score(
        current_runs=120,
        overs_completed=15,
        wickets_lost=4,
        innings=1
    )

    print("Current Score: 120")
    print("Overs: 15")
    print("Wickets: 4")
    print("ANN Predicted Final Score:", predicted_score)