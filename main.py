import pandas as pd
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, early_stopping

# Load data
train_data = pd.read_csv("./datasets/train.csv")
test_data = pd.read_csv("./datasets/test.csv")

# Convert str to categorical type
train_data["Sex"] = train_data["Sex"].astype("category")
test_data["Sex"] = test_data["Sex"].astype("category")

# Choose target and features
y = train_data.Survived
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
X = train_data[features]
X_test = test_data[features]

X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Create model
model = LGBMClassifier(
    n_estimators=1000,
    max_depth=4,
    learning_rate=0.05,
    random_state=42,
)
model.fit(
    X_train,
    y_train,
    categorical_feature=["Sex"],
    eval_set=[(X_val, y_val)],
    callbacks=[early_stopping(stopping_rounds=50)],
)
y_pred = model.predict(X_test)

# # Save output
output = pd.DataFrame({"PassengerId": test_data.PassengerId, "Survived": y_pred})
output.to_csv("submission.csv", index=False)
print("Your submission was successfully saved!")
