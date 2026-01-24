import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
import pickle

# ---------------------------
# 🎯 Load and prepare dataset
# ---------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("C://Users//gorka//Downloads//Life_Expectancy_Dataset.csv")
    df = df.copy()

    # Drop irrelevant columns if present
    for col in ["Country", "Region"]:
        if col in df.columns:
            df.drop(col, axis=1, inplace=True)

    # Target
    y = df["LifeExp"]
    X = df.drop("LifeExp", axis=1)

    # Handle numeric coercion
    for col in X.columns:
        if X[col].dtype == "object":
            cleaned = X[col].astype(str).str.replace(",", "", regex=False).str.replace("—", "", regex=False)
            coerced = pd.to_numeric(cleaned, errors="coerce")
            if coerced.notnull().sum() >= (X[col].notnull().sum() * 0.5):
                X[col] = coerced

    # Handle missing values
    num_cols = X.select_dtypes(include=[np.number]).columns
    cat_cols = X.select_dtypes(include=["object"]).columns

    imp_num = SimpleImputer(strategy="mean")
    imp_cat = SimpleImputer(strategy="most_frequent")

    if len(num_cols) > 0:
        X[num_cols] = imp_num.fit_transform(X[num_cols])
    if len(cat_cols) > 0:
        X[cat_cols] = imp_cat.fit_transform(X[cat_cols])

    # Encode categorical
    le_dict = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        le_dict[col] = le

    return X, y, le_dict


# Load and split data
X, y, label_encoders = load_data()

# Only proceed if data loading was successful
if X is not None and y is not None:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --------------------------
    # 🧠 Train the ML model
    # --------------------------
    @st.cache_resource
    def train_model():
        try:
            model = RandomForestRegressor(n_estimators=150, random_state=42)
            model.fit(X_train, y_train)
            st.success("✅ Model trained successfully!")
            return model
        except Exception as e:
            st.error(f"❌ Error training model: {str(e)}")
            return None

    model = train_model()

    if model is not None:

        # --------------------------
        # 🌟 Streamlit UI
        # --------------------------
        st.title("🌍 Life Expectancy Prediction App")
        st.markdown("Predict **life expectancy** using key socio-economic and health indicators.")

        st.sidebar.header("Input Features")

        # Dynamically create inputs
        user_inputs = {}
        for col in X.columns:
            if col in label_encoders:  # categorical
                options = list(label_encoders[col].classes_)
                user_inputs[col] = st.sidebar.selectbox(f"{col}", options)
            else:
                user_inputs[col] = st.sidebar.number_input(f"{col}", value=float(X[col].mean()))

        # Convert inputs into DataFrame
        input_df = pd.DataFrame([user_inputs])

        # Encode categorical inputs same as training
        for col in label_encoders:
            le = label_encoders[col]
            input_df[col] = le.transform(input_df[col])

        # --------------------------
        # 🔮 Prediction
        # --------------------------
        if st.button("Predict Life Expectancy"):
            try:
                prediction = model.predict(input_df)[0]
                st.success(f"🧬 Predicted Life Expectancy: **{prediction:.2f} years**")

                # Optional insight
                if prediction < 60:
                    st.warning("⚠️ Low life expectancy — possible poor health or income factors.")
                elif prediction < 75:
                    st.info("📊 Average life expectancy — moderate socio-economic conditions.")
                else:
                    st.balloons()
                    st.success("🎉 Excellent life expectancy — strong overall development indicators!")
            except Exception as e:
                st.error(f"❌ Error making prediction: {str(e)}")

        # --------------------------
        # 💾 Save trained model (optional)
        # --------------------------
        if st.checkbox("Save trained model"):
            try:
                with open("life_expectancy_model.pkl", "wb") as f:
                    pickle.dump(model, f)
                st.write("✅ Model saved as `life_expectancy_model.pkl`")
            except Exception as e:
                st.error(f"❌ Error saving model: {str(e)}")
else:
    st.error("❌ Cannot proceed without data. Please fix the data loading issues above.")
