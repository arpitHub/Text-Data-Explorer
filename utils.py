import pandas as pd
import streamlit as st

DEFAULT_DATASET_PATH = "data/sms_spam.csv"


def _load_default_dataset():
    """Load the bundled SMS Spam dataset with the encoding it actually needs."""
    df = pd.read_csv(DEFAULT_DATASET_PATH, encoding="latin-1")
    if "v1" in df.columns and "v2" in df.columns:
        df = df.rename(columns={"v1": "label", "v2": "message"})[["label", "message"]]
    return df


def load_dataset():
    """Render the dataset picker in the sidebar and return the selected dataframe.

    Uses stable widget keys so the choice (and any uploaded file) persists as the
    user navigates between pages instead of resetting back to the default dataset.
    """
    st.sidebar.header("Choose a dataset")
    options = ["SMS Spam (default)", "Upload your own"]
    default_index = options.index(st.session_state.get("dataset_choice", options[0]))
    dataset_choice = st.sidebar.selectbox(
        "Select a dataset",
        options,
        index=default_index,
        key="dataset_choice",
    )

    df = None
    if dataset_choice == "SMS Spam (default)":
        try:
            df = _load_default_dataset()
        except Exception as e:
            st.error(f"Error loading SMS Spam dataset: {e}")
    else:
        uploaded_file = st.sidebar.file_uploader(
            "Upload a CSV file", type=["csv"], key="uploaded_file"
        )
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding="latin-1")
            except Exception as e:
                st.error(f"Error reading uploaded file: {e}")
        else:
            st.info("No file uploaded yet — showing the default SMS Spam dataset for now.")
            try:
                df = _load_default_dataset()
            except Exception as e:
                st.error(f"Error loading SMS Spam dataset: {e}")

    if df is not None:
        st.session_state["df"] = df

    return df
