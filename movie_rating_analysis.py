import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("imdb_top_1000.csv")

# Convert columns to numeric
df["Released_Year"] = pd.to_numeric(df["Released_Year"], errors="coerce")
df["Meta_score"] = pd.to_numeric(df["Meta_score"], errors="coerce")
df["No_of_Votes"] = pd.to_numeric(df["No_of_Votes"], errors="coerce")

# Remove missing values
df = df.dropna(subset=["Released_Year", "Meta_score", "No_of_Votes", "IMDB_Rating"])

# Create target column
df["Rating_Class"] = (df["IMDB_Rating"] >= 8.0).astype(int)

# Features
X = df[["Released_Year", "Meta_score", "No_of_Votes"]]

# Target
y = df["Rating_Class"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Train model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", round(accuracy * 100, 2), "%")

# Predict a sample movie
sample_movie = [[2008, 84, 2300000]]

prediction = model.predict(sample_movie)

if prediction[0] == 1:
    print("Predicted Rating: High (8.0 or above)")
else:
    print("Predicted Rating: Low (Below 8.0)")