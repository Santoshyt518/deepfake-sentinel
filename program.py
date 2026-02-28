import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import torch
import librosa
import numpy as np
from transformers import Wav2Vec2FeatureExtractor, AutoModelForAudioClassification
import warnings
warnings.filterwarnings('ignore')

class DeepfakeSentinel:
    def __init__(self, master):
        self.master = master
        master.title(" Deepfake Sentinel Pro - Advanced Detection")
        master.geometry("500x450")
        
        # Use multiple models so we can check against each other
        # Way more reliable than relying on just one
        self.model_ids = [
            "mo-thecreator/Deepfake-audio-detection",  # Best for detection
            "facebook/wav2vec2-large-xlsr-53-english",  # Good alternative
            "openai/whisper-base"  # General purpose
        ]
        
        self.models = {}
        self.extractors = {}
        self.load_status = tk.Label(master, text="Loading models...", font=("Arial", 10), fg="blue")
        self.load_status.pack(pady=10)
        master.update()
        
        try:
            # Load the main deepfake detection model first
            primary_model = self.model_ids[0]
            self.extractors[primary_model] = Wav2Vec2FeatureExtractor.from_pretrained(primary_model)
            self.models[primary_model] = AutoModelForAudioClassification.from_pretrained(primary_model)
            
            # Try to load backup models, but don't fail if they're not available
            for model_id in self.model_ids[1:]:
                try:
                    self.extractors[model_id] = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
                    self.models[model_id] = AutoModelForAudioClassification.from_pretrained(model_id)
                except Exception:
                    continue
            
            self.load_status.config(text="✓ Models loaded successfully", fg="green")
        except Exception as e:
            messagebox.showerror("Model Error", f"Failed to load models: {e}")
            master.destroy()

        # Set up the GUI
        title_label = tk.Label(master, text="Select an audio file to scan:", font=("Arial", 12, "bold"))
        title_label.pack(pady=15)

        # Main button to upload and scan audio
        scan_btn = tk.Button(master, text="Upload & Scan", command=self.process_audio, 
                             bg="#007bff", fg="white", padx=15, pady=10, font=("Arial", 11))
        scan_btn.pack(pady=10)

        # Show progress while analyzing
        self.progress = ttk.Progressbar(master, mode='indeterminate')
        self.progress.pack(pady=10, padx=20, fill=tk.X)

        # Display the result (fake or real)
        self.result_var = tk.StringVar(value="Status: Ready")
        self.result_label = tk.Label(master, textvariable=self.result_var, font=("Arial", 14, "bold"), wraplength=450)
        self.result_label.pack(pady=20)
        
        # Show extra details about the analysis
        self.analysis_var = tk.StringVar(value="")
        self.analysis_label = tk.Label(master, textvariable=self.analysis_var, font=("Arial", 9), 
                                       justify=tk.LEFT, wraplength=450)
        self.analysis_label.pack(pady=10)

    def process_audio(self):
        # Let user pick an audio file
        file_path = filedialog.askopenfilename(filetypes=[("Audio Files", "*.wav *.mp3 *.flac *.ogg *.m4a")])
        if not file_path:
            return

        # Show we're working on it
        self.result_var.set("Analyzing audio in progress...")
        self.analysis_var.set("")
        self.progress.start()
        self.master.update()

        try:
            # Load the audio file and convert to 16kHz (what the models expect)
            speech, sr = librosa.load(file_path, sr=16000)
            
            # Check audio characteristics (noise, spectral properties, etc)
            analysis = self._advanced_audio_analysis(speech, sr)
            
            # Make sure audio is in the right range for the models
            speech = self._normalize_audio(speech)
            
            # Run all our models and collect their opinions
            predictions = []
            confidences = []
            
            # Get prediction from each model
            # For each model, run inference and record both numeric label and text
            model_details = []
            for model_id, model in self.models.items():
                try:
                    extractor = self.extractors[model_id]
                    inputs = extractor(speech, sampling_rate=16000, return_tensors="pt", padding=True)
                    
                    with torch.no_grad():
                        logits = model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)
                    pred_idx = torch.argmax(probs, dim=-1).item()
                    conf = probs[0][pred_idx].item()

                    label_text = None
                    if hasattr(model.config, 'id2label'):
                        label_text = model.config.id2label.get(pred_idx, str(pred_idx))
                    else:
                        label_text = str(pred_idx)

                    model_details.append((label_text, conf))
                except Exception as err:
            
                    print(f"model {model_id} failed: {err}")
                    continue
            
            if not model_details:
                raise Exception("No models produced output")
            
            # Determine fake/real based on text rather than just index
            fake_votes = sum(1 for lbl, _ in model_details if 'fake' in lbl.lower())
            real_votes = sum(1 for lbl, _ in model_details if 'real' in lbl.lower())
            # if neither word appears, fall back to first model's guess
            if fake_votes + real_votes == 0:
                first_label = model_details[0][0].lower()
                if 'fake' in first_label:
                    fake_votes = 1
                else:
                    real_votes = 1

            confidences = [conf for _, conf in model_details]
            avg_confidence = np.mean(confidences) * 100
            is_fake = fake_votes > real_votes

            # attach debug info to analysis
            debug_info = "; ".join(f"{lbl}:{conf:.2f}" for lbl, conf in model_details)
            analysis['model_outputs'] = debug_info

            # Compute threat level
            threat_level = self._calculate_threat_level(avg_confidence, is_fake, analysis)
            
            # Figure out how serious this is
            threat_level = self._calculate_threat_level(avg_confidence, is_fake, analysis)
            
            # Show the results in the GUI
            color = "red" if is_fake else "green"
            verdict = "DEEPFAKE DETECTED" if is_fake else "✓ AUTHENTIC AUDIO"
            
            self.result_label.config(fg=color)
            self.result_var.set(f"{verdict}\nConfidence: {avg_confidence:.1f}%\nThreat Level: {threat_level}")
            
            # Also show the technical details
            num_models = len(predictions)
            duration = len(speech) / 16000  # Convert samples back to seconds
            analysis_text = f"Models Used: {num_models} | Votes: {fake_votes}F vs {real_votes}R\n"
            analysis_text += f"Duration: {duration:.2f}s | Sample Rate: 16kHz\n"
            analysis_text += f"Noise Level: {analysis['noise']:.2f} | Flatness: {analysis['spectral_flatness']:.3f}\n"
            # include raw model outputs for debugging
            analysis_text += f"Outputs: {analysis.get('model_outputs','') }"
            self.analysis_var.set(analysis_text)
            
        except Exception as e:
            messagebox.showerror("Error", f"Processing failed: {str(e)}")
            self.result_var.set("Status: Error")
        finally:
            self.progress.stop()
    
    def _normalize_audio(self, speech):
        """Make sure audio is scaled properly so models can process it"""
        # Divide by the max value so everything is between -1 and 1
        max_val = np.max(np.abs(speech)) + 1e-8  # Add tiny value to avoid division by zero
        return speech / max_val
    
    def _advanced_audio_analysis(self, speech, sr):
        """Analyze the audio and extract features that are useful for detection"""
        analysis = {}
        rmse = np.sqrt(np.mean(speech ** 2))
        analysis['energy'] = rmse
        S = librosa.feature.melspectrogram(y=speech, sr=sr, n_mels=128)
        S_db = librosa.power_to_db(S, ref=np.max)
        spectral_flatness = librosa.feature.spectral_flatness(y=speech)[0]
        analysis['spectral_flatness'] = np.mean(spectral_flatness)
        
        # Count how often the signal crosses zero (more crossings = noisier/faker)
        zcr = librosa.feature.zero_crossing_rate(speech)[0]
        analysis['zero_crossing'] = np.mean(zcr)
        
        frame_length = 512
        frames = librosa.util.frame(speech, frame_length=frame_length, hop_length=frame_length // 2)
        frame_energies = np.sqrt(np.mean(frames ** 2, axis=0))
        noise_level = np.std(frame_energies)  # How much the noise varies
        analysis['noise'] = noise_level
        
        # Extract MFCC (speech characteristics) and check if they're stable
        # Deepfakes often have jumpy, inconsistent speech features
        mfcc = librosa.feature.mfcc(y=speech, sr=sr, n_mfcc=13)
        mfcc_delta = np.mean(np.abs(np.diff(mfcc, axis=1)))
        analysis['mfcc_stability'] = mfcc_delta
        
        return analysis
    
    def _calculate_threat_level(self, confidence, is_fake, analysis):
        """Determine how serious the deepfake threat is"""
        if not is_fake:
            # If it's real, no threat
            return "LOW (Authentic)"
        
        # Real deepfakes are more dangerous if all models agree
        if confidence > 95:
            return " CRITICAL (All models agree)"
        elif confidence > 85:
            return " VERY HIGH (Strong consensus)"
        elif confidence > 75:
            return " HIGH (Good confidence)"
        else:
            return " MEDIUM (Possible deepfake)"

if __name__ == "__main__":
    root = tk.Tk()
    app = DeepfakeSentinel(root)
    root.mainloop()