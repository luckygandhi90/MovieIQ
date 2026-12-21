import streamlit as st
import pandas as pd

# Page settings
st.set_page_config(
    page_title="MovieIQ Dashboard",
    page_icon="🎬",
    layout="wide"
)

# Dashboard title
st.title("🎬 MovieIQ - Movie Success Dashboard")
st.write("Explore movie data and analyse movie success.")

# Load dataset
df = pd.read_csv("movies.csv")

# Show dataset information
st.subheader("Movie Dataset")
st.write("Total Movies:", len(df))
st.dataframe(df.head())
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="MovieIQ Dashboard",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 MovieIQ - Movie Success Dashboard")
st.write("Explore movie data and analyse movie success.")

# Load dataset
df = pd.read_csv("movies.csv")

# Convert genre data into readable genre names
import ast

def get_primary_genre(value):
    try:
        genres = ast.literal_eval(value)
        if isinstance(genres, list) and len(genres) > 0:
            return genres[0].get("name", "Unknown")
    except:
        pass
    return "Unknown"

df["primary_genre"] = df["genres"].apply(get_primary_genre)

# Sidebar filters
st.sidebar.header("Filter Movies")

genres = ["All"] + sorted(
    df["primary_genre"].dropna().unique().tolist()
)

selected_genre = st.sidebar.selectbox(
    "Select Genre",
    genres
)

min_vote = st.sidebar.slider(
    "Minimum Vote Average",
    min_value=0.0,
    max_value=10.0,
    value=0.0,
    step=0.1
)

# Apply filters
filtered_df = df.copy()

if selected_genre != "All":
    filtered_df = filtered_df[
        filtered_df["primary_genre"] == selected_genre
    ]

filtered_df = filtered_df[
    filtered_df["vote_average"] >= min_vote
]

# Display results
st.subheader("Filtered Movie Dataset")

st.write("Movies found:", len(filtered_df))

st.dataframe(filtered_df.head(20))


# ==================================
# STAGE 5 - QUESTION 2: EDA RESULTS
# ==================================

st.header("📊 Exploratory Data Analysis")

st.subheader("1. Budget vs Revenue")
st.image("assets/budget_vs_revenue.png", use_container_width=True)

st.subheader("2. Most Common Genres")
st.image("assets/most_common_genres.png", use_container_width=True)

st.subheader("3. Genre Success Rate")
st.image("assets/genre_success_rate.png", use_container_width=True)

st.subheader("4. Popularity vs Success")
st.image("assets/popularity_vs_success.png", use_container_width=True)

st.subheader("5. Runtime vs Success")
st.image("assets/runtime_vs_success.png", use_container_width=True)

st.subheader("6. Vote Average vs Success")
st.image("assets/vote_average_vs_success.png", use_container_width=True)

st.subheader("7. Correlation Heatmap")
st.image("assets/correlation_heatmap.png", use_container_width=True)

st.subheader("8. Feature Importance")
st.image("assets/feature_importance.png", use_container_width=True)


# ==================================
# STATISTICAL TEST RESULTS
# ==================================

st.header("📈 Statistical Test Results")

st.subheader("1. T-Test: Popularity vs Movie Success")

st.write("T-Statistic: -2.0617")
st.write("P-Value: 0.03968")

if 0.03968 < 0.05:
    st.success("The result is statistically significant.")
else:
    st.info("The result is not statistically significant.")

st.write(
    "Successful movies had higher average popularity "
    "(50.73) than unsuccessful movies (47.40)."
)

st.subheader("2. Chi-Square Test: Genre vs Movie Success")

st.write("Chi-Square Statistic: 1.7356")
st.write("P-Value: 0.98807")
st.write("Degrees of Freedom: 8")

if 0.98807 < 0.05:
    st.success("There is a significant association between genre and success.")
else:
    st.info("No statistically significant association was found between genre and success.")

st.write(
    "The test did not find sufficient evidence that primary genre "
    "is associated with movie success."
)

# ==================================
# STAGE 5 - QUESTION 3
# MOVIE SUCCESS PREDICTION
# ==================================

from sklearn.ensemble import RandomForestClassifier

st.header("🎬 Predict Movie Success")

# Create success target
df["success"] = (df["revenue"] > df["budget"]).astype(int)

# Select model features
features = ["budget", "popularity", "runtime", "vote_average"]

X = df[features]
y = df["success"]

prediction_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)
prediction_model.fit(X, y)

st.write("Enter movie details below to predict its success.")

# User input form
with st.form("movie_prediction_form"):

    budget = st.number_input(
        "Movie Budget",
        min_value=0,
        value=50000000
    )

    popularity = st.number_input(
        "Movie Popularity",
        min_value=0.0,
        value=50.0
    )

    runtime = st.number_input(
        "Movie Runtime (minutes)",
        min_value=1,
        value=120
    )

    vote_average = st.number_input(
        "Vote Average",
        min_value=0.0,
        max_value=10.0,
        value=7.0
    )

    predict_button = st.form_submit_button("Predict Movie Success")

    
    if predict_button:

        movie_data = pd.DataFrame({
            "budget": [budget],
            "popularity": [popularity],
            "runtime": [runtime],
            "vote_average": [vote_average]
        })

        prediction = prediction_model.predict(movie_data)
        probabilities = prediction_model.predict_proba(movie_data)[0]

        success_probability = probabilities[1] * 100
        failure_probability = probabilities[0] * 100

        if prediction[0] == 1:
            st.success("🎉 Prediction: Movie is likely to be SUCCESSFUL!")
        else:
            st.error("Prediction: Movie is likely to be NOT SUCCESSFUL.")

        st.write(f"Success Probability: {success_probability:.2f}%")
        st.write(f"Not Successful Probability: {failure_probability:.2f}%")
