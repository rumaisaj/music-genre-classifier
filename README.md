<div align="center">
  <h1>🎵 Genrefier</h1>
  <p><strong>AI-Powered Music Genre Classification & Voice Emotion Analysis System</strong></p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" />
    <img src="https://img.shields.io/badge/Framework-Streamlit-red?logo=streamlit" />
    <img src="https://img.shields.io/badge/AI-Machine%20Learning-green" />
    <img src="https://img.shields.io/badge/Deep%20Learning-CNN-orange" />
  </p>

  <a href="https://music-genre-detector.streamlit.app/">
    <img src="https://img.shields.io/badge/🚀_Live_Demo-Launch_Genrefier-purple?style=for-the-badge" />
  </a>
</div>

<br>

**Genrefier** is an AI-powered web application designed to classify music genres and analyze emotions from human voice using Machine Learning and Deep Learning techniques.

The system combines audio processing, feature extraction, trained AI models, and an interactive Streamlit interface to provide predictions and model performance comparisons.

---

## ✨ Features

- **🎵 Music Genre Classification:** Classifies audio tracks into 10 different music genres.
- **🎭 Voice Emotion Analysis:** Detects four emotions from voice recordings: Angry, Happy, Neutral, and Sad.
- **🧠 Multiple AI Models:** Uses MLP, CNN, and pretrained YAMNet models for genre classification.
- **🎙️ Audio Input:** Supports audio file uploads and microphone recordings.
- **📊 Model Comparison:** Compares model accuracy, performance metrics, and prediction results.
- **📈 Audio Visualization:** Displays audio waveforms and Mel Spectrograms.
- **🔊 Noise Robustness:** Includes noise-augmented models to evaluate performance under noisy conditions.
- **🖥️ Interactive Web Interface:** Provides a user-friendly Streamlit dashboard.
- **📉 Performance Evaluation:** Includes confusion matrices, accuracy scores, and F1-scores.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Web Framework | Streamlit |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Pretrained AI Model | YAMNet |
| Audio Processing | Librosa, NumPy |
| Data Processing | Pandas |
| Feature Extraction | MFCC, Mel Spectrogram |
| Visualization | Matplotlib |
| Deployment | Streamlit Cloud |
| Version Control | Git, GitHub |

---

## 🎵 1. Music Genre Classification

The genre classification system identifies the genre of an uploaded music track using three different AI models.

### 🎼 Supported Music Genres

Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock

### 🧠 Models Used

- **MLP (Multi-Layer Perceptron):** Uses MFCC features extracted from audio.
- **CNN (Convolutional Neural Network):** Uses Mel Spectrograms to learn patterns across frequency and time.
- **YAMNet (Transfer Learning):** Uses Google's pretrained audio model for feature extraction, followed by a small classifier.

### 📊 Model Performance

| Model | Segment Accuracy | Track Accuracy |
|---|---:|---:|
| MLP (MFCC) | 67.08% | 75.33% |
| CNN (Mel Spectrogram) | 79.54% | 86.00% |
| YAMNet + Classifier | 83.78% | **89.33%** |

🏆 **Best Performing Model: YAMNet (89.33% Track Accuracy)**

> YAMNet processes approximately 10-second audio portions, whereas MLP and CNN use 3-second segments. Therefore, segment accuracies are not directly comparable.

---

## 🎭 2. Voice Emotion Analysis

The system predicts emotional patterns from human speech.

### 😊 Supported Emotions

😠 Angry, 😊 Happy, 😐 Neutral, 😢 Sad

### 📊 Model Performance

| Model | Clip Accuracy | Macro F1 |
|---|---:|---:|
| MLP | 53.50% | 51.09% |
| MLP + Noise | 55.25% | 54.95% |
| CNN | **62.75%** | **63.08%** |
| CNN + Noise | 59.50% | 59.87% |

🏆 **Best Performing Model: CNN (62.75% Accuracy)**

- Random guessing accuracy: 25%.
- Testing performed on 400 clips from two unseen actors.
- Training and testing are separated by actor.
- An additional seven-emotion experiment achieved 38.86% accuracy using CNN.
- Four emotions were selected for the final application.

---

## ⚙️ Project Workflow

### 🎵 Music Genre Classification

1. User uploads an audio file or records audio.
2. Audio is loaded and preprocessed.
3. Audio is divided into segments.
4. Features are extracted.
5. Trained models analyze the features.
6. Segment predictions are combined.
7. The predicted genre and model results are displayed.

### 🎭 Voice Emotion Analysis

1. User uploads or records a voice sample.
2. Audio is converted into a suitable format.
3. Silence is removed.
4. Audio is divided into 3-second windows.
5. Features are extracted.
6. Trained emotion models analyze the audio.
7. The predicted emotion is displayed.

---

## 📂 Datasets Used

### 1. GTZAN Genre Collection

- Total tracks: 1,000 (999 usable; corrupted track `jazz.00054` was excluded)
- Total genres: 10
- Split: 70% training, 15% validation, 15% testing

The dataset is split by track, so segments from one track never appear in both training and testing sets.

### 2. UrduSER Dataset

- Acted Urdu speech from 10 actors
- Selected emotions: 4
- Testing: 400 clips from 2 unseen actors
- Preprocessing: 16 kHz, mono, silence removal, 3-second windows

**Dataset DOI:** [UrduSER Dataset](https://doi.org/10.17632/jcpfjnk5c2.4)

**License:** [Creative Commons Attribution 4.0](https://creativecommons.org/licenses/by/4.0/)

> The datasets are not included in this repository. The UrduSER dataset authors did not endorse or approve this project.

---

## 🚀 Getting Started

### 1. Get the Code

Clone or download this repository, then open a terminal in the project folder.

### 2. Set Up a Virtual Environment

Python 3.11 is recommended.

```bash
python -m venv venv
```

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application should open in your browser. If it does not, visit http://localhost:8501

### 🌐 Live Application

[Launch Genrefier](https://music-genre-detector.streamlit.app/)

---

## 📁 Project Structure

```text
Genrefier/
│
├── app.py                  # Main Streamlit application
├── requirements.txt        # Project dependencies
├── README.md               # Project documentation
│
├── src/                    # Genre code, shared app files, emotion pages
│   ├── config.py           # Configuration settings
│   ├── predict.py          # Genre prediction
│   ├── yamnet_model.py     # YAMNet features
│   ├── train_*.py          # Model training
│   │
│   └── emotion/            # Voice emotion code
│
├── models/
│   └── emotion/            # Trained emotion models
│
└── results/
    └── emotion/            # Emotion evaluation results
```

---

## ⚠️ Limitations

- Genre classification is limited to 10 genres.
- GTZAN is a relatively small dataset with known limitations.
- Emotion models are trained on acted Urdu speech from only 10 actors.
- Real-world voice recordings may produce lower accuracy.
- The system predicts emotional patterns in speech, not a person's actual feelings.
- Noise testing uses artificial hiss on 100 clips.

---

## 🔮 Future Improvements

- Support for more music genres and languages.
- Larger and more diverse speech emotion datasets.
- Improved accuracy in noisy environments.
- Real-time continuous emotion detection.

---

## 🎓 Academic Information

- **University:** Hamdard University
- **Department:** Computing
- **Program:** BS Artificial Intelligence
- **Semester:** V

---

## 👩‍💻 Project Team

- Rumaisa Jamil
- Hira Shahid
- Raweem Akhter

---

## 🙏 Credits and Acknowledgements

- **GTZAN Genre Collection:** Music genre dataset for research and education.
- **Google YAMNet:** Pretrained audio model loaded from TensorFlow Hub.
- **UrduSER:** Urdu Speech Emotion Recognition dataset, CC BY 4.0.
- **Streamlit, TensorFlow, Keras and Librosa:** Libraries used to build the project.

---

<div align="center">

  **🎵 Genrefier: Turning Audio into Predictions with AI**

  Made with ❤️ at Hamdard University

</div>
