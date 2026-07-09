import streamlit as st
from utils import load_dataset

st.title("📄 Dataset Explorer")

st.write("### How Dataset Exploration Works")
st.markdown("""
Before we can build models, we need to **understand the data**.  
Dataset exploration helps us answer questions like:
- What columns are available?
- How many rows do we have?
- What does a sample of the data look like?

For example, in the SMS Spam dataset:
- Each row is a text message.
- The `label` column tells us whether it's **spam** or **ham** (not spam).
- The `message` column contains the actual text.

Exploring the dataset ensures we know what we're working with before preprocessing.
""")

# --- Load dataset (shared with other pages, persists across navigation) ---
df = load_dataset()

# --- Show dataset preview ---
if df is not None:
    st.write("### Dataset Preview")
    st.dataframe(df.head())

    st.write("### Dataset Info")
    st.write(f"Shape: {df.shape}")
    st.write("Columns:", df.columns.tolist())
else:
    st.info("Please select or upload a dataset to continue.")
