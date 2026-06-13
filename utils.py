import os
import json
import datetime
from gtts import gTTS
import speech_recognition as sr

# Create a directory for temporary audio files inside the workspace
TEMP_AUDIO_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_audio")
os.makedirs(TEMP_AUDIO_DIR, exist_ok=True)

def text_to_speech(text: str) -> str:
    """
    Converts text to speech using Google Text-to-Speech (gTTS).
    Saves the output as an MP3 file and returns the file path.
    
    Args:
        text (str): The text to be spoken.
        
    Returns:
        str: The path to the saved MP3 file, or None if failed.
    """
    if not text or text.strip() == "":
        return None
        
    try:
        # Generate a unique filename based on timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        filename = f"reply_{timestamp}.mp3"
        filepath = os.path.join(TEMP_AUDIO_DIR, filename)
        
        # Synthesize text to speech
        tts = gTTS(text=text, lang='en', slow=False)
        tts.save(filepath)
        return filepath
    except Exception as e:
        print(f"Error in Text-to-Speech synthesis: {e}")
        return None

def speech_to_text(audio_path: str) -> str:
    """
    Transcribes an audio file to text using the SpeechRecognition library.
    
    Args:
        audio_path (str): The path to the recorded audio file.
        
    Returns:
        str: The transcribed text, or an error message.
    """
    if not audio_path or not os.path.exists(audio_path):
        return "[Error: Audio file not found]"
        
    recognizer = sr.Recognizer()
    
    try:
        # Gradio inputs can be in formats other than WAV. We attempt to read it.
        # If SpeechRecognition fails due to format, we report it clearly.
        with sr.AudioFile(audio_path) as source:
            # Adjust for ambient noise (optional, but good for files)
            recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio_data = recognizer.record(source)
            
        # Use Google Speech Recognition API (requires internet)
        text = recognizer.recognize_google(audio_data)
        return text
    except sr.UnknownValueError:
        return "[Speech not understood. Please speak clearly.]"
    except sr.RequestError as e:
        return f"[Speech Recognition Service Error: Could not request results; {e}]"
    except ValueError as e:
        # Usually happens if format is not supported natively by wave/aifc/flac
        return f"[Audio format error: Ensure audio is WAV/FLAC. Details: {e}]"
    except Exception as e:
        return f"[Speech Recognition Error: {e}]"

def save_chat_log(history: list, log_file: str = "chat_logs.json") -> str:
    """
    Saves the chat history to a JSON file. Appends new logs to any existing file.
    
    Args:
        history (list): A list of dicts containing message role and content.
        log_file (str): Filename for the logs.
        
    Returns:
        str: Absolute path of the saved log file, or None if failed.
    """
    if not history:
        return None
        
    log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), log_file)
    
    # Process dict-based messages list into user/bot response pairs for logs
    conversation = []
    user_msg = None
    for msg in history:
        if isinstance(msg, dict):
            role = msg.get("role")
            content = msg.get("content", "")
        elif hasattr(msg, "role") and hasattr(msg, "content"):
            role = getattr(msg, "role")
            content = getattr(msg, "content")
        elif isinstance(msg, (list, tuple)) and len(msg) >= 2:
            # Fallback for old tuple style in case it is passed
            conversation.append({"user": msg[0], "bot": msg[1]})
            continue
        else:
            continue
            
        if role == "user":
            user_msg = content
        elif role == "assistant" and user_msg is not None:
            conversation.append({"user": user_msg, "bot": content})
            user_msg = None
            
    session_data = {
        "timestamp": datetime.datetime.now().isoformat(),
        "conversation": conversation
    }
    
    try:
        existing_logs = []
        if os.path.exists(log_path):
            with open(log_path, 'r', encoding='utf-8') as f:
                try:
                    existing_logs = json.load(f)
                    if not isinstance(existing_logs, list):
                        existing_logs = []
                except json.JSONDecodeError:
                    existing_logs = []
                    
        existing_logs.append(session_data)
        
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(existing_logs, f, indent=2, ensure_ascii=False)
            
        return log_path
    except Exception as e:
        print(f"Error saving chat log: {e}")
        return None

def clean_temp_audio():
    """
    Cleans up the temporary audio directory to free space.
    """
    if os.path.exists(TEMP_AUDIO_DIR):
        for file in os.listdir(TEMP_AUDIO_DIR):
            file_path = os.path.join(TEMP_AUDIO_DIR, file)
            try:
                if os.path.isfile(file_path):
                    os.unlink(file_path)
            except Exception as e:
                print(f"Error deleting temp audio file {file_path}: {e}")
