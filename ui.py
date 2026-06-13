import os
import gradio as gr
from model import ChatbotModel, IntentClassifier
from utils import text_to_speech, speech_to_text, save_chat_log, clean_temp_audio

# Custom CSS for Premium Glassmorphic Theme
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;600;700&display=swap');

/* Main container styling */
.gradio-container {
    background: linear-gradient(135deg, #090b11 0%, #111422 100%) !important;
    font-family: 'Outfit', sans-serif !important;
    color: #e2e8f0 !important;
}

/* Headers and text styling */
.header-container {
    text-align: center;
    margin-bottom: 20px;
}

.header-title h1 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-weight: 800 !important;
    background: linear-gradient(90deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.8rem !important;
    letter-spacing: -0.05em;
    margin: 10px 0 !important;
}

.header-subtitle p {
    color: #94a3b8 !important;
    font-size: 1.1rem !important;
    margin-top: -5px;
}

/* Glassmorphism containers */
.glass-panel {
    background: rgba(17, 24, 39, 0.65) !important;
    backdrop-filter: blur(14px) !important;
    -webkit-backdrop-filter: blur(14px) !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 18px !important;
    box-shadow: 0 10px 30px 0 rgba(0, 0, 0, 0.5) !important;
    padding: 15px !important;
}

/* Custom Chatbot styling */
.custom-chatbot {
    background: rgba(15, 23, 42, 0.45) !important;
    backdrop-filter: blur(10px) !important;
    -webkit-backdrop-filter: blur(10px) !important;
    border: 1px solid rgba(255, 255, 255, 0.06) !important;
    border-radius: 16px !important;
    min-height: 450px !important;
}

/* Textboxes and sliders */
.custom-input textarea {
    background: rgba(15, 23, 42, 0.6) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #f8fafc !important;
    border-radius: 12px !important;
    font-size: 1rem !important;
}

.custom-input textarea:focus {
    border-color: #a855f7 !important;
    box-shadow: 0 0 0 3px rgba(168, 85, 247, 0.25) !important;
}

/* Gradient glowing button */
.glow-btn {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1) !important;
    box-shadow: 0 4px 15px 0 rgba(99, 102, 241, 0.3) !important;
}

.glow-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px 0 rgba(168, 85, 247, 0.55) !important;
}

.glow-btn:active {
    transform: translateY(1px) !important;
}

/* Secondary dark button */
.secondary-btn {
    background: rgba(31, 41, 55, 0.75) !important;
    color: #e2e8f0 !important;
    border: 1px solid rgba(255, 255, 255, 0.08) !important;
    border-radius: 12px !important;
    font-weight: 500 !important;
    transition: all 0.2s ease !important;
}

.secondary-btn:hover {
    background: rgba(55, 65, 81, 0.9) !important;
    border-color: rgba(255, 255, 255, 0.18) !important;
}

/* Red alert button */
.danger-btn {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 12px !important;
    transition: all 0.2s ease !important;
}

.danger-btn:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 15px 0 rgba(239, 68, 68, 0.4) !important;
}
"""

def create_ui(chatbot_model: ChatbotModel, intent_classifier: IntentClassifier):
    """
    Builds and configures the Gradio Blocks UI layout.
    
    Args:
        chatbot_model (ChatbotModel): Loaded DialoGPT model object.
        intent_classifier (IntentClassifier): Scikit-learn intent classifier.
        
    Returns:
        gr.Blocks: The main Gradio application interface.
    """
    
    # Check if fine-tuned model path exists
    fine_tuned_path = "./fine_tuned_model"
    model_choices = ["microsoft/DialoGPT-small"]
    if os.path.exists(fine_tuned_path):
        model_choices.append(fine_tuned_path)
        
    def process_chat(user_msg, chat_history, use_voice, selected_model):
        """Processes a new chat message, triggers intent classification or DialoGPT, and runs optional TTS."""
        if not user_msg or user_msg.strip() == "":
            return "", chat_history, None, ""
            
        # Dynamically reload model if the selection changed in UI
        if chatbot_model.model_name_or_path != selected_model:
            success = chatbot_model.load_model(selected_model)
            if not success:
                # Show an warning popup in Gradio if it fails
                gr.Warning(f"Failed to load model: {selected_model}. Staying on current model.")
                
        # 1. Intent Detection
        intent, response_text = intent_classifier.predict_intent(user_msg)
        
        if intent:
            print(f"[INTENT DETECTION] Intent matched: '{intent}'")
            bot_reply = response_text
        else:
            # 2. Fallback to conversational DialoGPT
            print(f"[CONVERSATIONAL AI] Generating from model: {chatbot_model.model_name_or_path}")
            bot_reply = chatbot_model.generate_response(user_msg, chat_history)
            
        # Add to chat history
        chat_history.append({"role": "user", "content": user_msg})
        chat_history.append({"role": "assistant", "content": bot_reply})
        
        # 3. Speech synthesis (TTS) if enabled
        audio_reply = None
        if use_voice:
            audio_reply = text_to_speech(bot_reply)
            
        # Log conversation turns automatically in background
        save_chat_log(chat_history)
        
        return "", chat_history, audio_reply, ""
        
    def transcribe_voice(voice_file):
        """Transcribes incoming audio file from Gradio mic widget and outputs text to prompt box."""
        if not voice_file:
            return ""
        transcription = speech_to_text(voice_file)
        return transcription
        
    def clear_chat_history():
        """Clears GUI state and calls temporary file cleaning."""
        clean_temp_audio()
        return [], "", None, "Conversation history cleared."
        
    def save_logs_manually(chat_history):
        """Manually triggers JSON logs save and outputs a file status message."""
        if not chat_history:
            return "No conversation history to save."
        filepath = save_chat_log(chat_history)
        if filepath:
            return f"Logs successfully saved to: {os.path.basename(filepath)}"
        return "Failed to save logs."

    # Build layout
    with gr.Blocks(css=CUSTOM_CSS, title="AI Assistant Chatbox") as demo:
        
        # Header Section
        gr.HTML(
            f"""
            <div class="header-container">
                <div class="header-title"><h1>Conversational AI Assistant</h1></div>
                <div class="header-subtitle"><p>Modular Multi-turn Chatbox with Intent Detection, Text-to-Speech & Speech Recognition</p></div>
            </div>
            """
        )
        
        with gr.Row():
            # Left Column - Sidebar controls (1/3 width)
            with gr.Column(scale=3, elem_classes=["glass-panel"]):
                gr.Markdown("### ⚙️ System Controls")
                
                # Model selection
                model_dd = gr.Dropdown(
                    label="Active AI Model", 
                    choices=model_choices, 
                    value=chatbot_model.model_name_or_path,
                    interactive=True
                )
                
                # TTS switch
                voice_cb = gr.Checkbox(
                    label="Enable Voice Output (TTS)", 
                    value=False,
                    interactive=True
                )
                
                # Audio player for TTS output
                audio_out = gr.Audio(
                    label="Voice Assistant Audio", 
                    type="filepath", 
                    autoplay=True,
                    interactive=False
                )
                
                gr.Markdown("---")
                gr.Markdown("### 📂 Conversation Utilities")
                
                # Export status
                status_txt = gr.Textbox(
                    label="System Log Output", 
                    placeholder="Standby...", 
                    interactive=False
                )
                
                # Utility buttons
                save_btn = gr.Button("💾 Save Conversation Logs", elem_classes=["secondary-btn"])
                clear_btn = gr.Button("🗑️ Clear History & Audio", elem_classes=["danger-btn"])
                
            # Right Column - Main Chat Area (2/3 width)
            with gr.Column(scale=7, elem_classes=["glass-panel"]):
                # Chatbot display
                chat_display = gr.Chatbot(
                    label="AI Dialogue Feed", 
                    elem_classes=["custom-chatbot"]
                )
                
                # Input area
                with gr.Row():
                    input_txt = gr.Textbox(
                        label="Your Message", 
                        placeholder="Type something here or record a voice input below...", 
                        lines=2,
                        max_lines=4,
                        scale=8,
                        elem_classes=["custom-input"]
                    )
                    send_btn = gr.Button("🚀 Send", elem_classes=["glow-btn"], scale=2)
                
                # Audio recording input for Speech-to-Text
                with gr.Row():
                    voice_in = gr.Audio(
                        label="🎙️ Voice Input (Microphone)", 
                        type="filepath",
                        sources=["microphone"]
                    )
                    
        # Define Event Listeners
        
        # 1. Transcribe voice inputs directly to the textbox when recording finishes
        voice_in.change(
            fn=transcribe_voice,
            inputs=[voice_in],
            outputs=[input_txt]
        )
        
        # 2. Clicking Send or pressing enter in text field submits message
        send_btn.click(
            fn=process_chat,
            inputs=[input_txt, chat_display, voice_cb, model_dd],
            outputs=[input_txt, chat_display, audio_out, status_txt]
        )
        
        input_txt.submit(
            fn=process_chat,
            inputs=[input_txt, chat_display, voice_cb, model_dd],
            outputs=[input_txt, chat_display, audio_out, status_txt]
        )
        
        # 3. Clear Chat and Audio
        clear_btn.click(
            fn=clear_chat_history,
            inputs=[],
            outputs=[chat_display, input_txt, audio_out, status_txt]
        )
        
        # 4. Save chat logs manually
        save_btn.click(
            fn=save_logs_manually,
            inputs=[chat_display],
            outputs=[status_txt]
        )
        
    return demo
