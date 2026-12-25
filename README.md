# 🚦 Traffic Sign Recognition System

A deep learning-based Traffic Sign Recognition System that classifies road traffic signs into 43 different categories using a Convolutional Neural Network (CNN).

## 🌐 Live Demo

[Launch Traffic Sign Recognition App](https://traffic-signs-rec0gnition.streamlit.app/)

## 📌 Project Overview

This project uses computer vision and deep learning to recognize traffic signs from uploaded images. Users can select sample traffic signs or upload their own images to receive predictions with confidence scores.

## ✨ Features

- Recognition of 43 traffic sign classes.
- CNN-based image classification.
- Upload custom traffic sign images.
- Six sample traffic signs for quick testing.
- Prediction confidence score.
- Top 5 prediction results.
- Prediction history and analytics.
- Interactive Streamlit web interface.
- Dark UI with orange accents.

## 🧠 Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 94.35% |
| Precision | 94.46% |
| Recall | 94.35% |
| F1-Score | 94.22% |

## 🛠️ Tech Stack

- **Language:** Python
- **Deep Learning:** TensorFlow, Keras
- **Image Processing:** OpenCV, Pillow
- **Data Analysis:** NumPy, Pandas
- **Visualization:** Matplotlib
- **Web Framework:** Streamlit
- **Model:** Convolutional Neural Network (CNN)

## 📂 Project Structure

```text
Traffic-Signs-Recognition/
│
├── app.py
├── gui.py
├── evaluate.py
├── traffic_sign.py
├── requirements.txt
├── README.md
│
├── src/
│   └── my_model.h5
│
├── sample_images/
│   └── Six sample traffic sign images
│
├── Train/
├── Test/
├── Meta/
├── models/
└── results/
```

## ⚙️ Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Pushpendra51/Traffic-Signs-Recognition.git
cd Traffic-Signs-Recognition
```

**2. Create a virtual environment**

```bash
python -m venv venv
```

**3. Activate the environment**

Windows:

```bash
venv\Scripts\activate
```

**4. Install dependencies**

```bash
pip install -r requirements.txt
```

**5. Run the application**

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser.

## 🔍 How It Works

1. User selects a sample image or uploads a traffic sign image.
2. The image is converted to RGB and resized to 30 × 30 pixels.
3. The trained CNN model processes the image.
4. The system predicts the traffic sign category.
5. The predicted class and confidence score are displayed.

## 📊 Model Evaluation

The model was evaluated using accuracy, precision, recall, F1-score, and a confusion matrix.

Evaluation results and visualizations are available in the `results/` directory.

## 👨‍💻 Author

**Pushpendra**

- GitHub: [@Pushpendra51](https://github.com/Pushpendra51)
- Portfolio: [Pushpendra's Portfolio](https://pushpendraportfolio.vercel.app/)

---

⭐ If you find this project useful, consider giving it a star!