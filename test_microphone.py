import os
import torch
import numpy as np
import sounddevice as sd
from transformers import WhisperProcessor, WhisperForConditionalGeneration, logging
import warnings
warnings.filterwarnings("ignore")
logging.set_verbosity_error() # Suppress those annoying HuggingFace warnings!

# Define model paths
MODEL_PATH = "./whisper-tiny-indian-accent/checkpoint-93" # Your new Indian Accent Model!
BASE_MODEL = "openai/whisper-tiny.en"

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device.upper()}")

print("Loading Whisper Processor...")
processor = WhisperProcessor.from_pretrained(BASE_MODEL)

print("Loading Base Model...")
base_model = WhisperForConditionalGeneration.from_pretrained(BASE_MODEL).to(device)
base_model.eval()

print(f"Loading Fine-Tuned Model from {MODEL_PATH}...")
finetuned_model = WhisperForConditionalGeneration.from_pretrained(MODEL_PATH).to(device)
finetuned_model.eval()

def transcribe_audio(audio_array, model):
    # Convert numpy array to PyTorch tensor and match Whisper's expected format
    input_features = processor(audio_array, sampling_rate=16000, return_tensors="pt").input_features.to(device)
    
    with torch.no_grad():
        predicted_ids = model.generate(input_features, max_length=225)
        
    transcription = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
    return transcription.strip()

def main():
    duration = 5  # seconds for recording
    fs = 16000    # Whisper expects 16kHz audio
    
    print("\n" + "="*50)
    print("🎤 LIVE MICROPHONE TEST READY 🎤")
    print("="*50)
    
    print("\n--- Available Audio Input Devices ---")
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            print(f"[{i}] {dev['name']}")
    print("-------------------------------------")
    
    dev_choice = input("\nEnter the device ID for 'Microphone Array' from the list above (or press Enter for default): ")
    if dev_choice.strip().isdigit():
        sd.default.device[0] = int(dev_choice.strip())
        print(f"🎙️ Switched to device: {devices[int(dev_choice.strip())]['name']}")
    else:
        try:
            default_mic = sd.query_devices(kind='input')
            print(f"🎙️ Listening on default device: {default_mic['name']}")
        except Exception as e:
            print(f"⚠️ Could not detect default microphone: {e}")
        
    while True:
        input("\nPress Enter to start recording (or Ctrl+C to exit)...")
        print(f"🔴 Recording for {duration} seconds. Speak now!")
        
        try:
            # We record at the microphone's native rate to avoid errors
            dev_info = sd.query_devices(sd.default.device[0], 'input')
            native_rate = int(dev_info['default_samplerate'])
            
            recording = sd.rec(int(duration * native_rate), samplerate=native_rate, channels=1, dtype='float32')
            sd.wait()  # Wait until the recording is finished
            print("🟢 Recording finished. Transcribing... ⏳")
            
            # sounddevice returns a 2D array (samples, channels), we need a 1D array
            audio_array = np.squeeze(recording)
            
            # If the microphone's native rate isn't 16,000Hz, we resample it for Whisper
            if native_rate != 16000:
                import librosa
                audio_array = librosa.resample(audio_array, orig_sr=native_rate, target_sr=16000)
                
        except Exception as e:
            print(f"❌ Audio Recording Error: {e}")
            continue
        
        # Check volume level to see if microphone is actually picking up sound
        volume_norm = np.linalg.norm(audio_array)
        print(f"🔈 Detected audio volume level: {volume_norm:.2f}")
        if volume_norm < 1.0:
            print("⚠️ WARNING: Audio level is extremely low. Your microphone might be muted or it's listening to the wrong default device!")
        
        # Run inference side by side
        base_text = transcribe_audio(audio_array, base_model)
        tuned_text = transcribe_audio(audio_array, finetuned_model)
        
        print("\n--- Results ---")
        print(f"Base Whisper :  {base_text}")
        print(f"Tuned Whisper:  {tuned_text}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExiting microphone test. Great job!")
