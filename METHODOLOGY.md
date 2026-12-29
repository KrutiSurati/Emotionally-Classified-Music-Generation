# Methodology

## 1. Preprocessing
- Audio sample rate: 22050 Hz
- Mel spectrogram features: 128 bands
- 1802 annotated songs processed
- 10065 audio clips extracted
- Valence and arousal annotations used as labels

## 2. Data splitting
Song-level split:
- Training: 1441 songs
- Validation: 180 songs
- Testing: 181 songs

## 3. Emotion prediction
A custom convolutional neural network predicts valence and arousal from Mel spectrograms.

Labels are normalized from the 1-9 scale to the 0-1 scale during training.

## 4. Music generation
Selected valence and arousal values are mapped to descriptive mood and energy prompts. These prompts are supplied to the pretrained facebook/musicgen-small model.

## 5. Interface
A Gradio interface allows users to select valence, arousal and music duration (5-15 seconds).
