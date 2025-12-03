import pandas as pd
import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier


st.set_page_config(page_title="Iris Species Predictor", page_icon="🌸", layout="centered")
st.title("RandomForest Iris Species Predictor")
st.subheader("Adjust the sliders and click **Predict** to classify the flower species.")


@st.cache_data
def load_data():
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = iris.target
    return df, iris.target_names


@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df.iloc[:, :-1]
    y = df["species"]
    model = RandomForestClassifier()
    model.fit(X, y)
    return model


df, target_name = load_data()
model = train_model(df)

if "df" not in st.session_state:
    st.session_state.df = pd.DataFrame(
        {
            "sepal length (cm)": [],
            "sepal width (cm)": [],
            "petal length (cm)": [],
            "petal width (cm)": [],
            "predicted_species": [],
        }
    )

st.write("Enter values for input features:")

with st.form("add_row_form"):
    sepal_length = st.slider(
        "Sepal length",
        float(df["sepal length (cm)"].min()),
        float(df["sepal length (cm)"].max()),
        float(df["sepal length (cm)"].mean()),
    )
    sepal_width = st.slider(
        "Sepal width",
        float(df["sepal width (cm)"].min()),
        float(df["sepal width (cm)"].max()),
        float(df["sepal width (cm)"].mean()),
    )
    petal_length = st.slider(
        "Petal length",
        float(df["petal length (cm)"].min()),
        float(df["petal length (cm)"].max()),
        float(df["petal length (cm)"].mean()),
    )
    petal_width = st.slider(
        "Petal width",
        float(df["petal width (cm)"].min()),
        float(df["petal width (cm)"].max()),
        float(df["petal width (cm)"].mean()),
    )

    submitted = st.form_submit_button("Predict")

    if submitted:
        input_data = [[sepal_length, sepal_width, petal_length, petal_width]]
        prediction = model.predict(input_data)
        predicted_species = target_name[prediction[0]]

        new_row = pd.DataFrame(
            [
                {
                    "sepal length (cm)": sepal_length,
                    "sepal width (cm)": sepal_width,
                    "petal length (cm)": petal_length,
                    "petal width (cm)": petal_width,
                    "predicted_species": predicted_species,
                }
            ]
        )

        st.session_state.df = pd.concat([st.session_state.df, new_row], ignore_index=True)
        st.success(f"Row added!  Predicted species is {prediction} ({predicted_species})")

st.write("Predicted species for tested samples:")
st.dataframe(st.session_state.df, use_container_width=True)

with st.expander("Show the training dataset (first 10 rows)"):
    st.dataframe(df.head(10), use_container_width=True)
