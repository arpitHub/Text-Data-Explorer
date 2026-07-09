import streamlit as st
from utils import load_dataset

st.set_page_config(page_title="Text Explorer App", layout="wide")

st.title("📚 Text Explorer App")
st.markdown("""
Welcome to the **Text Explorer App**!
This app is designed to help students understand how text data is handled in machine learning pipelines.
Navigate using the sidebar to explore datasets, preprocessing, models, and results.
""")

df = load_dataset()

if df is not None:
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    st.write("### Dataset Info")
    st.write(f"Shape: {df.shape}")
    st.write("Columns:", df.columns.tolist())
else:
    st.info("Please select or upload a dataset to continue.")
