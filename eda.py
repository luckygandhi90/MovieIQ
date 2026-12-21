
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("movies.csv")

# Display first five records
print("\n--- FIRST FIVE RECORDS ---")
print(df.head())

# Dataset dimensions
print("\n--- DATASET SHAPE ---")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Column information
print("\n--- DATASET INFORMATION ---")
df.info()

# Statistical summary
print("\n--- NUMERICAL SUMMARY ---")
print(df.describe())

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Check zero budget and revenue
print("\n--- ZERO VALUES ---")
print("Zero budgets:", (df["budget"] == 0).sum())
print("Zero revenues:", (df["revenue"] == 0).sum())


# ==========================================
# STEP 2: CREATE SUCCESS TARGET
# ==========================================

# Create success column
df["success"] = np.where(df["revenue"] > df["budget"], 1, 0)

print("\n--- SUCCESS DISTRIBUTION ---")

success_counts = df["success"].value_counts().sort_index()

print("Unsuccessful movies (0):", success_counts.get(0, 0))
print("Successful movies (1):", success_counts.get(1, 0))

print("\nSuccess percentage:")
print((df["success"].value_counts(normalize=True) * 100).sort_index())

# Correctly filter the records
successful_movies = df[df["success"] == 1]
unsuccessful_movies = df[df["success"] == 0]

print("\n--- SUCCESSFUL MOVIES ---")
print(successful_movies[["title", "budget", "revenue", "success"]].head())

print("\n--- UNSUCCESSFUL MOVIES ---")
print(unsuccessful_movies[["title", "budget", "revenue", "success"]].head())


# ==========================================
# STEP 3: PROCESS GENRES
# ==========================================

import ast

def extract_genres(genre_string):
    try:
        genre_data = ast.literal_eval(genre_string)

        if isinstance(genre_data, list):
            return [
                genre["name"]
                for genre in genre_data
                if isinstance(genre, dict) and "name" in genre
            ]

        return []

    except (ValueError, SyntaxError, TypeError):
        return []

# Extract genre names
df["genre_list"] = df["genres"].apply(extract_genres)

# Assign a primary genre for simple filtering
df["primary_genre"] = df["genre_list"].apply(
    lambda genres: genres[0] if genres else "Unknown"
)

# Count movies without recorded genres
print("\n--- GENRE ANALYSIS ---")
print("Movies without genre:", (df["primary_genre"] == "Unknown").sum())

print("\nGenre distribution:")
print(df["primary_genre"].value_counts())

# Save cleaned dataset
df.to_csv("movies_cleaned.csv", index=False)

print("\nCleaned dataset saved successfully!")
# Expand all genres into individual rows
genre_analysis = df.explode("genre_list")

# Remove movies without recorded genres
genre_analysis = genre_analysis[
    genre_analysis["genre_list"].notna()
]

print("\n--- ALL GENRES ---")
print(genre_analysis["genre_list"].value_counts())


# ==========================================
# STAGE 2: EXPLORATORY DATA ANALYSIS
# ==========================================

import os

# Create folder for saving charts
os.makedirs("assets", exist_ok=True)

# 1. Budget vs Revenue Scatter Plot

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="budget",
    y="revenue",
    hue="success",
    palette={0: "red", 1: "green"},
    alpha=0.7
)

plt.title("Movie Budget vs Revenue", fontsize=16)
plt.xlabel("Production Budget")
plt.ylabel("Movie Revenue")
plt.legend(title="Movie Success", labels=[
    "Successful", "unsuccessful"
])

plt.grid(alpha=0.3)
plt.tight_layout()

# Save chart
plt.savefig("assets/budget_vs_revenue.png", dpi=300)

plt.show()

# Calculate correlation
correlation = df["budget"].corr(df["revenue"])

print("\n--- BUDGET VS REVENUE ANALYSIS ---")
print("Correlation:", round(correlation, 3))

# STAGE 2: GENRE ANALYSIS

# Count movies by genre
genre_counts = genre_analysis["genre_list"].value_counts()

print("\n--- TOP 10 MOST COMMON GENRES ---")
print(genre_counts.head(10))

# Calculate success rate for each genre
genre_success = genre_analysis.groupby("genre_list")["success"].mean() * 100

genre_success = genre_success.sort_values(ascending=False)

print("\n--- GENRE SUCCESS RATE ---")
print(genre_success.round(2))

# Chart 1: Most common genres
plt.figure(figsize=(10, 6))

sns.barplot(
    x=genre_counts.values,
    y=genre_counts.index,
    color="skyblue"
)

plt.title("Most Common Movie Genres")
plt.xlabel("Number of Movies")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig("assets/most_common_genres.png", dpi=300)
plt.show()


# Chart 2: Genre success rate
plt.figure(figsize=(10, 6))

sns.barplot(
    x=genre_success.values,
    y=genre_success.index,
    color="green"
)

plt.title("Movie Success Rate by Genre")
plt.xlabel("Success Rate (%)")
plt.ylabel("Genre")
plt.tight_layout()
plt.savefig("assets/genre_success_rate.png", dpi=300)
plt.show()


# ==========================================
# STAGE 2: MOVIE PERFORMANCE ANALYSIS
# ==========================================

performance_columns = [
    "popularity",
    "runtime",
    "vote_average"
]

performance_titles = [
    "Popularity vs Movie Success",
    "Runtime vs Movie Success",
    "Vote Average vs Movie Success"
]

for column, title in zip(performance_columns, performance_titles):

    plt.figure(figsize=(9, 6))

    sns.boxplot(
        data=df,
        x="success",
        y=column,
        hue="success",
        palette={0: "red", 1: "green"},
        legend=False
    )

    plt.title(title, fontsize=15)
    plt.xlabel("Movie Success (0 = No, 1 = Yes)")
    plt.ylabel(column.replace("_", " ").title())

    plt.tight_layout()

    plt.savefig(
        f"assets/{column}_vs_success.png",
        dpi=300
    )

    plt.show()

    print(f"\n--- {column.upper()} ANALYSIS ---")

    print(
        df.groupby("success")[column]
        .agg(["mean", "median", "std"])
        .round(2)
    )

# ==========================================
# STAGE 2: QUESTION 4 - CORRELATION HEATMAP
# ==========================================

# Select numerical columns
numeric_data = df[
    [
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "success"
    ]
]

# Calculate correlation matrix
correlation_matrix = numeric_data.corr()

print("\n--- CORRELATION MATRIX ---")
print(correlation_matrix.round(2))

# Create heatmap
plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5,
    vmin=-1,
    vmax=1
)

plt.title("Movie Dataset Correlation Heatmap", fontsize=16)

plt.tight_layout()

# Save chart
plt.savefig(
    "assets/correlation_heatmap.png",
    dpi=300
)

plt.show()

# ==========================================
# STAGE 3: QUESTION 1 - INDEPENDENT T-TEST
# ==========================================

from scipy.stats import ttest_ind

# Separate popularity values into two groups
unsuccessful_popularity = df[
    df["success"] == 0
]["popularity"]

successful_popularity = df[
    df["success"] == 1
]["popularity"]

# Perform Welch's Independent Samples T-Test
t_statistic, p_value = ttest_ind(
    unsuccessful_popularity,
    successful_popularity,
    equal_var=False
)

# Display results
print("\n--- INDEPENDENT SAMPLES T-TEST ---")

print(
    "Mean popularity (unsuccessful):",
    round(unsuccessful_popularity.mean(), 2)
)

print(
    "Mean popularity (successful):",
    round(successful_popularity.mean(), 2)
)

print("T-Statistic:", round(t_statistic, 4))
print("P-Value:", p_value)

# Significance level
alpha = 0.05

print("\n--- TEST CONCLUSION ---")

if p_value < alpha:
    print("Reject the Null Hypothesis (H0).")
    print("There is a statistically significant difference in popularity.")
else:
    print("Fail to Reject the Null Hypothesis (H0).")
    print("There is no statistically significant difference in popularity.")


# ==========================================
# STAGE 3: QUESTION 2 - CHI-SQUARE TEST
# ==========================================

from scipy.stats import chi2_contingency

# Keep movies with recorded primary genres
genre_test_data = df[
    df["primary_genre"] != "Unknown"
].copy()

# Create contingency table
contingency_table = pd.crosstab(
    genre_test_data["primary_genre"],
    genre_test_data["success"]
)

print("\n--- GENRE VS SUCCESS CONTINGENCY TABLE ---")
print(contingency_table)

# Perform Chi-Square test
chi2_stat, p_value, degrees_freedom, expected = (
    chi2_contingency(contingency_table)
)

# Display results
print("\n--- CHI-SQUARE TEST RESULTS ---")

print("Chi-Square Statistic:", round(chi2_stat, 4))
print("P-Value:", p_value)
print("Degrees of Freedom:", degrees_freedom)
print("Minimum Expected Frequency:", round(expected.min(), 2))

# Decision
alpha = 0.05

print("\n--- TEST CONCLUSION ---")

if p_value < alpha:
    print("Reject the Null Hypothesis (H0).")
    print("Movie genre and success are statistically associated.")
else:
    print("Fail to Reject the Null Hypothesis (H0).")
    print("Insufficient evidence of an association between genre and success.")

# Stage 4 - Question 1: Select features and target

features = ["budget", "popularity", "runtime", "vote_average"]

X = df[features]
y = df["success"]

print("Selected Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)
# Stage 4 - Question 2: Train-test split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)

print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
# Stage 4 - Question 3: Train Random Forest Classifier

from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

print("Random Forest Model trained successfully!")
# Stage 4 - Question 4: Model Evaluation

from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# Predict using test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("\nModel Evaluation Results")
print("------------------------")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
# Stage 4 - Question 5: Feature Importance

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

importance = model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(feature_importance)

# Plot feature importance
plt.figure(figsize=(8, 5))
sns.barplot(
    data=feature_importance,
    x="Importance",
    y="Feature"
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig("assets/feature_importance.png")
plt.show()