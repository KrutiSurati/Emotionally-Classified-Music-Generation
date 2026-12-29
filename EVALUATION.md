# Evaluation

## Emotion prediction
Test samples: 1067

- Valence MAE: 0.7525
- Arousal MAE: 0.7329

MAE is reported on the original 1-9 annotation scale.

## Example prediction
- Actual valence: 3.10
- Predicted valence: 4.52
- Actual arousal: 3.00
- Predicted arousal: 4.32

## Limitations
Generated music does not always perfectly match the requested emotion. MusicGen is pretrained and receives descriptive text prompts derived from numeric valence and arousal values. The emotion predictor and music generator are separate components.
