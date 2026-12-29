# Emotionally Classified Music Generation

An AI-based music generation project that uses valence and arousal values to guide instrumental music generation.

## Features
- Audio preprocessing and Mel spectrogram extraction.
- Emotion prediction using a custom CNN.
- Emotion-guided music generation using pretrained MusicGen.
- Gradio interface with valence, arousal and duration sliders.

## Dataset
The project uses DEAM-style music annotations containing valence and arousal scores.

## Models
- Custom CNN for emotion prediction.
- Meta MusicGen Small (facebook/musicgen-small) for music generation.

MusicGen is pretrained and uses descriptive text prompts mapped from the selected emotion values. It is not trained from scratch on DEAM.

## Run
Install dependencies:
pip install -r requirements.txt

Launch:
python app/app.py

## License
The pretrained MusicGen Small model is licensed under CC-BY-NC 4.0. Review its terms before any commercial use.
