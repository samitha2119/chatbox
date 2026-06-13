import os
import argparse
from model import ChatbotModel, IntentClassifier
from ui import create_ui
from utils import clean_temp_audio

def main():
    """
    Main execution entry point. Parses command line arguments, 
    initializes the backend ML components, and runs the Gradio interface.
    """
    parser = argparse.ArgumentParser(description="AI Assistant Chatbox Launcher")
    parser.add_argument(
        "--model", 
        type=str, 
        default="microsoft/DialoGPT-small", 
        help="Path or HuggingFace ID of the conversational model to load (default: microsoft/DialoGPT-small)"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=7860, 
        help="Network port to bind the web server (default: 7860)"
    )
    parser.add_argument(
        "--share", 
        action="store_true", 
        help="Generate a shareable public URL (gradio.live link)"
    )
    
    args = parser.parse_args()
    
    print("=" * 60)
    print(" STARTING CHATBOX APPLICATION BACKEND ")
    print("=" * 60)
    
    # 1. Housekeeping: clean up old temporary audio files
    print("Performing initial storage cleanup...")
    clean_temp_audio()
    
    # 2. Instantiate and train NLP components
    print("Initializing Intent Classifier (scikit-learn)...")
    intent_classifier = IntentClassifier()
    
    print(f"Loading Causal LM model: {args.model}...")
    chatbot_model = ChatbotModel(model_name_or_path=args.model)
    
    # 3. Create Frontend UI using Dependency Injection
    print("Building frontend layout (Gradio)...")
    demo = create_ui(chatbot_model, intent_classifier)
    
    # 4. Launch the web server
    print(f"Launching Gradio app on port {args.port}...")
    # Using 127.0.0.1 for local hosting. Setting share=True generates a temporary public link.
    demo.launch(
        server_name="127.0.0.1",
        server_port=args.port,
        share=args.share
    )

if __name__ == "__main__":
    main()
