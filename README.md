# 🪷 MudraNet - AI-Based Bharatanatyam Mudra Recognition System

## 📌 Project Overview

MudraNet is an AI-based Bharatanatyam mudra recognition system that identifies hand gestures using a deep learning model. It combines hand image features and hand landmark information to classify gestures into 49 mudra classes.

The application is developed using Python and Streamlit. It provides a user interface for real-time webcam-based recognition and image-based mudra prediction.

## ✨ Key Features

- 📷 **Live Webcam Recognition:** Detects and recognizes hand gestures using a computer webcam.
- 🖼️ **Image Upload:** Allows users to upload JPG and PNG images for mudra recognition.
- 🪷 **49 Mudra Classes:** Classifies gestures into 49 trained categories.
- ✋ **Hand Landmark Detection:** Uses MediaPipe to extract hand landmark information.
- 🧠 **Deep Learning Prediction:** Combines image and landmark features for classification.
- 📊 **Confidence Score:** Displays the prediction confidence for the recognized mudra.
- 🏆 **Top Predictions:** Displays the highest-ranking predicted classes.

## 🛠️ Technologies Used

- Python
- TensorFlow / Keras
- MediaPipe
- OpenCV
- Streamlit
- NumPy

## 🧠 Model Architecture

MudraNet uses a dual-input deep learning architecture that combines:

1. **Image Input:** Processes hand gesture images resized to 224 x 224 pixels.
2. **Landmark Input:** Uses 126 hand landmark features extracted using MediaPipe.
3. **Feature Fusion:** Combines image and landmark features for classification.
4. **Classification Output:** Predicts one of 49 mudra classes.

### Model Details

- Image Processing: MobileNetV2
- Landmark Extraction: MediaPipe Hand Landmarker
- Framework: TensorFlow / Keras
- Input Image Size: 224 x 224 x 3
- Landmark Input Size: 126
- Output Classes: 49

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/parthhpbhandari/MudraNet-AI-Based-Bharatanatyam-Mudra-Recognition.git
cd MudraNet-AI-Based-Bharatanatyam-Mudra-Recognition
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
python -m streamlit run mudranet_app.py
```

The application will open in your web browser.

### 📂 Required Files

Make sure the following files are present in the project folder:

- `mudranet_app.py`
- `mudranet_final.keras`
- `class_names.json`
- `hand_landmarker.task`
- `requirements.txt`
- `assets/`

## 📁 Project Structure

```text
MudraNet/
|
|-- assets/
|   |-- hero.png
|   |-- hero_v2.png
|
|-- mudranet_app.py
|-- mudranet_final.keras
|-- class_names.json
|-- hand_landmarker.task
|-- requirements.txt
|-- README.md
|-- .gitignore
```

**Note:** The project uses a computer webcam and image upload for recognition.

## 🚀 How to Use

1. Install the required dependencies.
2. Start the application using Streamlit.
3. Open the application in your browser.
4. Select the **Live Webcam Recognition** option to recognize hand gestures using your computer webcam.
5. Allow webcam access when prompted.
6. Alternatively, select the **Image Upload** option.
7. Upload a JPG or PNG image containing a hand gesture.
8. View the predicted mudra name and confidence score.

## 🔮 Future Improvements

- Improve recognition across different lighting conditions and hand positions.
- Expand the dataset with more diverse hand gesture samples.
- Improve prediction reliability for gestures outside the trained classes.
- Enhance the user interface and recognition experience.
