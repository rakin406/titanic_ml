import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

# Load data
train_data = pd.read_csv("./datasets/train.csv")
test_data = pd.read_csv("./datasets/test.csv")

# Choose target and features
y = train_data.Survived
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare"]
X = pd.get_dummies(train_data[features], dtype="int")
X_test = pd.get_dummies(test_data[features], dtype="int")

# Impute missing values
imputer = SimpleImputer(missing_values=np.nan, strategy="median")
imputer.set_output(transform="pandas")
imputed_X = imputer.fit_transform(X)
imputed_X_test = imputer.transform(X_test)

# Create model
model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
model.fit(imputed_X, y)
predictions = model.predict(imputed_X_test)

# Save output
output = pd.DataFrame({"PassengerId": test_data.PassengerId, "Survived": predictions})
output.to_csv("submission.csv", index=False)
print("Your submission was successfully saved!")
