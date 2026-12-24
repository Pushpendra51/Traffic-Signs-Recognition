import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
from pathlib import Path

st.set_page_config(
    page_title="Traffic Sign Recognition",
    page_icon="🚦",
    layout="centered"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "src" / "my_model.h5"

CLASSES = {
    0: "Speed limit (20km/h)",
    1: "Speed limit (30km/h)",
    2: "Speed limit (50km/h)",
    3: "Speed limit (60km/h)",
    4: "Speed limit (70km/h)",
    5: "Speed limit (80km/h)",
    6: "End of speed limit (80km/h)",
    7: "Speed limit (100km/h)",
    8: "Speed limit (120km/h)",
    9: "No passing",
    10: "No passing vehicles over 3.5 tons",
    11: "Right-of-way at intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve left",
    20: "Dangerous curve right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice/snow",
    31: "Wild animals crossing",
    32: "End speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing vehicles over 3.5 tons"
}

@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)

st.title("🚦 Traffic Sign Recognition")
st.write(
    "Upload a traffic sign image and let our CNN deep learning "
    "model identify its category."
)

uploaded_file = st.file_uploader(
    "Upload a traffic sign image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Traffic Sign", width="stretch")

    if st.button("🔍 Predict Traffic Sign", type="primary"):
        try:
            with st.spinner("Analyzing traffic sign..."):
                model = get_model()

                processed_image = image.resize((30, 30))
                image_array = np.array(processed_image)
                image_array = np.expand_dims(image_array, axis=0)

                predictions = model.predict(image_array, verbose=0)[0]

                predicted_class = int(np.argmax(predictions))
                confidence = float(predictions[predicted_class]) * 100

            st.success("Prediction completed!")
            st.subheader(CLASSES[predicted_class])
            st.metric("Prediction Confidence", f"{confidence:.2f}%")

            st.write("Top 5 predictions")
            top_indices = np.argsort(predictions)[-5:][::-1]

            for index in top_indices:
                st.write(
                    f"{CLASSES[int(index)]}: "
                    f"{predictions[index] * 100:.2f}%"
                )

        except Exception as error:
            st.error(f"Prediction failed: {error}")

else:
    st.info("Please upload a traffic sign image to get started.")

st.divider()
st.caption("CNN-based Traffic Sign Classification | 43 Classes")
