# Conversational AI Assistant Chatbox

A fully functional, modular AI Assistant Chatbox application written in Python. It features multi-turn conversation memory, scikit-learn based intent detection, and advanced audio capabilities (Text-to-Speech and Speech-to-Text).

The interface is built on Gradio with a custom dark glassmorphism stylesheet.

---

## 🚀 Quick Start

### 1. Prerequisites
Ensure you have Python 3.8+ installed. You can verify this in your terminal:
```bash
py --version
```

### 2. Install Dependencies
Install all required libraries using pip:
```bash
py -m pip install -r requirements.txt
```

> **Note on Audio:** The application uses `gTTS` for Text-to-Speech (online, natural-sounding voice synthesis) and `SpeechRecognition` for transcribing microphone recordings. No external binaries or PyAudio setup are required for basic Gradio browser microphone recording and playback, as files are transmitted in standard WAV/audio formats directly from the browser.

### 3. Launch the Application
Run the main app entrypoint:
```bash
py app.py
```
After initialization (which will download `microsoft/DialoGPT-small` on the first run, ~350MB), you will see:
```text
Running on local URL:  http://127.0.0.1:7860
```
Open `http://127.0.0.1:7860` in your web browser to start chatting!

---

## 🛠️ Project Structure

The project has a modular, scalable architecture:

- **`app.py`**: The main application runner. Sets up CLI arguments, cleans up temporary audio directories, instantiates the ML/NLP components, and starts the Gradio web server.
- **`model.py`**: Handles conversational and classification logic.
  - `IntentClassifier`: A scikit-learn pipeline (TF-IDF Vectorizer + Naive Bayes Classifier) trained on pre-defined greetings, farewells, help requests, and small talk. It intercepts inputs first. If confidence is low, it falls back to DialoGPT.
  - `ChatbotModel`: Manages the HuggingFace `AutoModelForCausalLM` and tokenized conversation history. It prunes old conversational context to prevent token limit overflows.
- **`ui.py`**: Configures the Gradio Blocks UI layout, binds interactive event handlers (such as automatic speech transcription), and injects a custom glassmorphism stylesheet.
- **`utils.py`**: Side-channel utilities:
  - `text_to_speech`: Synthesizes MP3 replies using `gTTS` to a local `temp_audio` folder.
  - `speech_to_text`: Transcribes voice recordings using `SpeechRecognition` via the Google Web Speech API.
  - `save_chat_log`: Automatically and manually saves dialogue transcripts to `chat_logs.json`.
- **`train.py`**: Fine-tunes the conversational model.
- **`dataset.json`**: The dataset containing sample prompts and responses for custom fine-tuning.
- **`test_app.py`**: Standard unit test suite verifying syntax checks, intent predictions, and logs writing.

---

## 🎯 Intent Classification vs. DialoGPT

```
                          [User Input]
                                │
                      ┌────────┴────────┐
                      ▼                 ▼
             [Intent Classifier]  [Confidence < 55%]
                      │                 │
             (Greetings, Help, etc.)    ▼
                      │           [DialoGPT-small]
                      ▼                 │
              [Preset Response]         ▼
                      │         [Neural Generation]
                      └────────┬────────┘
                               ▼
                        [Bot Response]
```

To optimize responses, simple commands are handled instantaneously via classification:
- **Greetings**: `"Hi there"`, `"Yo"`, `"Good morning"` $\rightarrow$ greets the user.
- **Farewells**: `"Bye"`, `"Goodbye"`, `"Talk to you later"` $\rightarrow$ bids farewell.
- **Help**: `"Help"`, `"What can you do"` $\rightarrow$ lists application features.
- **Conversational Fallback**: If none of these match, the request passes directly to DialoGPT to generate a contextual, multi-turn response.

---

## 🏋️ Fine-Tuning DialoGPT

To train the chatbot on your own custom dataset:

1. Update `dataset.json` with prompt-response pairs:
   ```json
   [
     {
       "prompt": "Who is your favorite developer?",
       "response": "My favorite developer is Samitha!"
     }
   ]
   ```
2. Execute the training script:
   ```bash
   py train.py
   ```
   *This trains DialoGPT for 5 epochs on your dataset and saves the outputs to `./fine_tuned_model`.*
3. Restart the chatbox or run:
   ```bash
   py app.py --model ./fine_tuned_model
   ```
4. Alternatively, use the **Active AI Model** dropdown inside the running UI to swap between the base model and your fine-tuned model dynamically.

---

## 🔊 Audio Features
- **Speech-to-Text**: Click the recording widget inside the "Voice Input" box, speak, and click stop. The transcribed text will automatically populate the message bar.
- **Text-to-Speech**: Check **Enable Voice Output (TTS)** in the sidebar. The bot will automatically speak its response aloud using natural speech, and the audio player will display in the sidebar.

---

## 📝 Logging & Diagnostics
- Conversation transcripts are appended to `chat_logs.json` automatically in the background.
- You can manually export logs at any time during a session by clicking **Save Conversation Logs** in the sidebar.
- Click **Clear History & Audio** to wipe current chats and clean up temporary audio files to conserve disk space.
