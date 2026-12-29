app_code = '''import os
import numpy as np
import torch
import scipy.io.wavfile as wavfile
import gradio as gr
from transformers import AutoProcessor, MusicgenForConditionalGeneration

MODEL_NAME = "facebook/musicgen-small"
OUTPUT_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs")
os.makedirs(OUTPUT_PATH, exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"

processor = AutoProcessor.from_pretrained(MODEL_NAME)

musicgen = MusicgenForConditionalGeneration.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

musicgen.eval()

def get_emotion_prompt(valence, arousal):
    if valence >= 6:
        mood = "happy, cheerful and uplifting"
    elif valence <= 4:
        mood = "sad, melancholic and emotional"
    else:
        mood = "neutral, balanced and expressive"

    if arousal >= 6:
        energy = "energetic, fast tempo and powerful rhythm"
    elif arousal <= 4:
        energy = "calm, slow tempo and gentle rhythm"
    else:
        energy = "moderate tempo and balanced rhythm"

    return (
        f"Instrumental music, {mood}, {energy}, "
        "beautiful melody, high quality musical composition"
    )

def generate_music(valence, arousal, duration):
    prompt = get_emotion_prompt(valence, arousal)

    inputs = processor(
        text=[prompt], padding=True, return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        audio_values = musicgen.generate(
            **inputs,
            max_new_tokens=int(duration * 50),
            do_sample=True,
            guidance_scale=3
        )

    audio = audio_values[0, 0].cpu().float().numpy()
    audio = np.clip(audio, -1.0, 1.0)

    output_file = os.path.join(OUTPUT_PATH, "app_generated_music.wav")
    wavfile.write(
        output_file, 32000,
        (audio * 32767).astype(np.int16)
    )

    return output_file

with gr.Blocks(title="Emotion-Based Music Generator") as demo:
    gr.Markdown("# Emotion-Based Music Generator")
    gr.Markdown("Generate instrumental music based on your emotions.")

    valence = gr.Slider(1, 9, value=8, step=1,
                        label="Valence (1 = Sad, 9 = Happy)")
    arousal = gr.Slider(1, 9, value=8, step=1,
                        label="Arousal (1 = Calm, 9 = Energetic)")
    duration = gr.Slider(5, 15, value=5, step=1,
                         label="Music Duration (seconds)")

    generate_button = gr.Button("Generate Music")
    output_audio = gr.Audio(label="Generated Music", type="filepath")

    generate_button.click(
        fn=generate_music,
        inputs=[valence, arousal, duration],
        outputs=output_audio
    )

if __name__ == "__main__":
    demo.launch()
'''

app_file = os.path.join(APP_PATH, "app.py")

with open(app_file, "w", encoding="utf-8") as f:
    f.write(app_code)

print("App file created:", app_file)
print("File size:", os.path.getsize(app_file), "bytes")