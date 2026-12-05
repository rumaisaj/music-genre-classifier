# src/performance_page.py
# The "Model Performance" page of the Streamlit app.
# It only reads results that were already saved during training.

import json
import streamlit as st

import config


def load_results(name):
    path = config.RESULTS_DIR / f"{name}_results.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def show_image(filename, caption):
    path = config.RESULTS_DIR / filename
    if path.exists():
        st.image(str(path), caption=caption)
    else:
        st.warning(f"{filename} was not found in the results folder.")


def show():
    st.title("📊 Model Performance")
    st.write("These numbers come from the **test set**: tracks that the models "
             "never saw during training.")

    mlp = load_results("mlp")
    cnn = load_results("cnn")
    if mlp is None or cnn is None:
        st.error("Results not found. Please train both models first "
                 "(train_mlp.py and train_cnn.py).")
        return

    # ---------- Accuracy numbers ----------
    st.subheader("Accuracy")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### MLP model")
        st.metric("Track-level accuracy", f"{mlp['track_accuracy'] * 100:.2f}%")
        st.metric("Segment-level accuracy", f"{mlp['segment_accuracy'] * 100:.2f}%")
    with col2:
        st.markdown("#### CNN model")
        st.metric("Track-level accuracy", f"{cnn['track_accuracy'] * 100:.2f}%")
        st.metric("Segment-level accuracy", f"{cnn['segment_accuracy'] * 100:.2f}%")

    st.caption("Segment-level = each 3-second piece is judged separately. "
               "Track-level = the predictions of all pieces of one song are "
               "averaged (this is the real score).")

    better = "CNN" if cnn["track_accuracy"] > mlp["track_accuracy"] else "MLP"
    difference = abs(cnn["track_accuracy"] - mlp["track_accuracy"]) * 100
    st.success(f"The {better} performs better, by {difference:.1f} percentage "
               f"points at track level.")

    # ---------- Comparison chart ----------
    st.subheader("Model Comparison")
    show_image("model_comparison.png", "MLP vs CNN accuracy")

    # ---------- Confusion matrices ----------
    st.subheader("Confusion Matrices")
    st.write("Each row is the real genre and each column is the predicted genre. "
             "Numbers on the diagonal are correct predictions.")
    col3, col4 = st.columns(2)
    with col3:
        show_image("mlp_confusion_matrix.png", "MLP confusion matrix")
    with col4:
        show_image("cnn_confusion_matrix.png", "CNN confusion matrix")

    # ---------- Training curves ----------
    with st.expander("See training curves"):
        col5, col6 = st.columns(2)
        with col5:
            show_image("mlp_training_curves.png", "MLP training")
        with col6:
            show_image("cnn_training_curves.png", "CNN training")