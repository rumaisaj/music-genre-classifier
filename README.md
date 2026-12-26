# Genrefier: Music Genre Classification and Voice Emotion Analysis

Hamdard University, Department of Computing, BS-AI-V.
Group: Rumaisa Jamil, Hira Shahid, Raweem Akhter.
Live app: https://music-genre-detector.streamlit.app/

Genrefier has two independent features. Both have an MLP and a CNN, and genre classification also has a YAMNet-based model.

## 1. Music genre classification (GTZAN)

GTZAN has 1,000 tracks in 10 genres. One track (jazz.00054) is corrupted, so 999 are used. Split by track: 70% train, 15% validation, 15% test. For the MLP and CNN, each track is cut into 3-second segments, and the segment probabilities are averaged.

| Model | Segment accuracy | Track accuracy |
|-------|------------------|----------------|
| MLP (MFCC) | 67.08% | 75.33% |
| CNN (Mel Spectrogram) | 79.54% | 86.00% |
| YAMNet (pretrained) + small classifier | 83.78% | 89.33% |

YAMNet uses parts of about 10 seconds instead of 3-second segments, so its segment accuracy is not directly comparable with the other two.

## 2. Voice emotion analysis (4 emotions: angry, happy, neutral, sad)

Trained on UrduSER (acted Urdu drama speech, 10 actors). Split by actor. Tested on 2 actors that the models never saw (400 clips).

| Model | Clip accuracy | Macro F1 |
|-------|---------------|----------|
| MLP | 53.50% | 51.09% |
| MLP + noise training | 55.25% | 54.95% |
| CNN | 62.75% | 63.08% |
| CNN + noise training | 59.50% | 59.87% |

Random guessing gives 25%. We also tried 7 emotions: the CNN reached 38.86%, and fear and disgust were rarely found, so the app uses 4.

## Datasets and credits

- GTZAN Genre Collection (research and education use).
- YAMNet: pretrained audio model by Google, loaded from TensorFlow Hub.
- UrduSER: A Dataset for Urdu Speech Emotion Recognition, Mendeley Data, DOI 10.17632/jcpfjnk5c2.4, licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). We changed the audio: 16 kHz mono, silence trimmed, cut into 3-second windows. The dataset authors did not approve this project.
- The audio files are not stored in this repository.

## Limitations

- The emotion models predict the emotion in the sound of a voice. They do not know the real feeling of a person.
- The emotion data is acted Urdu speech from 10 actors, so results on real voice notes can be lower.
- Noise tests used artificial hiss only, on 100 clips.
- GTZAN is small and has known problems. The genre models know 10 genres.

## How to run

Create a Python 3.11 virtual environment, run `pip install -r requirements.txt`, then run `streamlit run app.py`.

## Project map

- app.py: the Streamlit app (genre and voice emotion pages)
- src/: music genre code, shared app files (styles, player, config) and the two emotion pages
  - Genre training and testing: data_prep, split_data, model_defs, train_mlp, train_cnn, train_yamnet, evaluate_yamnet, compare_models
- src/emotion/: voice emotion code
  - Used by the app: emotion_features, predict_emotion
  - Training and testing: prepare_*, split_urduser, extract_*, emotion_models, train_emotion, train_emotion_noise, compare_emotion, noise_table, check_pipeline
- models/ and results/: music genre models and results
- models/emotion/ and results/emotion/: voice emotion models and results (4 emotions are used by the app, 7 emotions are an extra experiment)
- The datasets are not stored here. See the credits above.