import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import cv2
from PIL import Image
import os
import shap


# page config
st.set_page_config(page_title="Oncology Risk Predictor", page_icon="🔬", layout="wide")

# loading model and caching so that it doesnt reload on every interaction

@st.cache_resource
def load_model():
    model = joblib.load("model/risk_model.pkl")
    features = joblib.load("model/feature_names.pkl")
    return model, features


model, feature_names = load_model()


# main title
st.title("🔬 Oncology Risk Predictor")
st.caption("An oncology portfolio project ∘ Sankalita Paul")


# defining the two tabs
tab1, tab2 = st.tabs(["🧬 Metastasis Risk Predictor" , "🔎 WSI Tissue Visualizer"])


# tab 1 -  clinical parameter
with tab1:
    st.header("Cancer Metastasis Risk Predictor")
    st.markdown("""
    Enter patient clinical features below to predict metastasis risk.
    The model is trained on synthetic oncology data for demonstration purposes only.
                """)
    
    st.info("""
            In the full production pipeline, these clinical features are fused with
            whole-slide image embeddings via a Multiple Instance Learning (MIL) framework.
            This tab demonstrates the clinical-feature baseline. 
            See Tab 2 for the imaging component. 
            """)
    

    # inputs
    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Patient age", 25, 85, 54)
        tumor_size = st.number_input(
            "Tumor size (mm)",
            min_value = 5.0,
            max_value=100.0,
            value=35.0,
            step=0.5
        )

    with col2:
        tumor_budding_label = st.selectbox(
            "Tumor Budding (ITBCC Grade)",
            ["Low (0-4 buds)", "Intermediate (5-9 buds)", "High (>=10 buds)"]
        )

        hist_grade_label = st.selectbox(
            "Histological Grade",
            ["Well differentiated", "Moderately differentiated", "Poorly differentiated"]
        )


# map back to encoded value for model
budding_input_map = {
    "Low (0-4 buds)": 0,
    "Intermediate (5-9 buds)": 1,
    "High (>=10 buds)": 2
}


grade_input_map = {
    "Well differentiated": 1,
    "Moderately differentiated": 2,
    "Poorly differentiated": 3
}


tumor_budding_input = budding_input_map[tumor_budding_label]
hist_grade_input = grade_input_map[hist_grade_label]



# predict button
if st.button("Predict Metastasis Risk", type="primary"):
    # input dataframe
    input_data = pd.DataFrame([[ 
        age, tumor_size, tumor_budding_input, hist_grade_input
    ]], columns=feature_names)


    # prediction
    prob = model.predict_proba(input_data)[0][1]
    prediction = "High risk" if prob >=0.5 else "Low risk"

    # displaying result
    st.divider()
    result_col, score_col = st.columns(2)

    with result_col:
        if prob >= 0.5:
            st.error(f"Prediction {prediction}")

        else:
            st.success(f"Prediction {prediction}")


    with score_col:
        st.metric(
            label="Metastasis probability",
            value=f"{prob:.1%}"
        )

    # SHAP
    st.subheader("Why this prediction?")
    st.caption("SHAP values show which features drove the prediction up or down")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_data)


    # handling different SHAP output formats across versions
    if isinstance(shap_values, list):
        sv = shap_values[1][0]   # [1] = met class, [0] = first(only) sample  - old shap format
    
    else:  # returns single array of shape (n_samples, n_features, n_classes) or (n_samples, n_fetaures)
        if shap_values.ndim == 3:
            sv = shap_values[0, :, 1]  #  3D array
        else:
            sv = shap_values[0]  # 2D array

    fig, ax = plt.subplots(figsize=(8, 3))
    # shap.bar_plot(
    #     shap_values[1][0],
    #     feature_names=feature_names,
    #     show=False
    # )

    colors = ['#E24B4A' if v > 0 else '#4ADE80' for v in sv]
    bars = ax.barh(feature_names, sv, color=colors)
    ax.axvline(x=0, color='gray', linewidth=0.8)
    ax.set_xlabel("SHAP value (impact on prediction)")
    ax.set_title("Feature Contributions to Metastasis Risk")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.caption(" ⚠ For demonstration only. Trained on synthetic data. Not for clinical use")


# tab 2 - WSI Visualizer
with tab2:
    st.header("WSI Tissue Mask Visualizer")
    st.markdown("""
            Demonstrates the tissue detection pipeline used in whole-slide image preprocessing - 
            adaptive thresholding on HSV and LAB color channels, followed by morphological
            operations to produce a clean tissue mask.  
            """)

    # image input
    use_sample = st.checkbox("Use sample H&E image", value=True)

    if use_sample:
        img_path = "sample_img/sample_he.jpeg"
        if not os.path.exists(img_path):
            st.error("Sample image not found. Please add sample_he.png to the sample image folder" )
            st.stop()
        image = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    else:
        uploaded = st.file_uploader(
            "Upload a pathology image",
            type=['png', 'jgp', 'jpeg']
        )

        if uploaded is None:
            st.info("Upload an image or check 'Use sample H&E image' above.")
            st.stop()
        
        file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    
    # running tissue detection pipeline
    with st.spinner("Running tissue detection pipeline..."):

        hsv = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)
        lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB)

        sat = hsv[:, :, 1].astype(np.uint8)
        a = lab[:, :, 1].astype(np.uint8)

        # adaptive thresholding on saturation to handle uneven lighting
        dark_mask = cv2.adaptiveThreshold(sat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY_INV, 51, 10)
        
        # dynamic saturation threshold on colored pixels only
        sat_nonzero = sat[sat>0]
        sat_thresh = np.percentile(sat_nonzero, 60) if len(sat_nonzero) > 0 else 10
        mask_sat = (sat > sat_thresh).astype(np.uint8) * 255

        # adaptive threshold on LAB a channel to capture reddish tissue
        mask_a = cv2.adaptiveThreshold(a, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                       cv2.THRESH_BINARY, 3, 8)
        

        # combining all 3 masks
        tissue_mask = cv2.bitwise_and(dark_mask, mask_sat)
        tissue_mask = cv2.bitwise_and(tissue_mask, mask_a)


        # morphological closing for filling holes
        kernel = np.ones((15, 15), np.uint8)
        tissue_mask = cv2.morphologyEx(tissue_mask, cv2.MORPH_CLOSE, kernel)


        # tissue coverage metric
        tissue_pct = (tissue_mask > 0).mean() * 100


    # displaying
    img_col, mask_col = st.columns(2)

    with img_col:
        st.image(img_rgb, caption="Original H&E Image", use_container_width=True)

    
    with mask_col:
        st.image(tissue_mask, caption="Tissue Mask - white regions = detected tissue", use_container_width=True)

    st.metric("Tissue Coverage", f"{tissue_pct:.1f}%")

    with st.expander("Pipeline details"):
        st.markdown("""
                    1. Color space convresion
                    Image converted to HSV and LAB color spaces to seprate tissue color informatoin from luminance.
                    
                    2. Adaptive thresolding
                    Three separate masks computed:
                    - HSV saturation channel - detects any colored region
                    - Dynamic percentile threshold - adapts to each slide's saturation distribution
                    - LAB a channel - specifically captures eosin-stained (pink/red) tissue

                    3. Mask combination
                    All three masks combined with bitwise AND - a pixel must satisfy all three conditions to be classified as tissue
                    
                    4. Morphological closing
                    15 x 15 kernel fills small holes within tissue regions and smooths the mask boundary.
                    
                    """)

    


    
