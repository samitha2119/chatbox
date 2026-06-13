import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
import numpy as np

class IntentClassifier:
    """
    A simple TF-IDF and Naive Bayes text classifier to detect common user intents.
    Helps filter simple greetings, farewells, and help queries before sending to DialoGPT.
    """
    def __init__(self):
        # Sample training data for common intents
        self.training_data = {
            "greetings": [
                "hello", "hi", "hey", "good morning", "good evening", "howdy", 
                "sup", "yo", "greetings", "hello assistant", "hi there", "hey there"
            ],
            "farewells": [
                "bye", "goodbye", "see you later", "exit", "quit", "talk to you later", 
                "farewell", "have a good day", "bye bye", "catch you later"
            ],
            "small_talk": [
                "how are you", "how are you doing", "are you a human", "are you a robot", 
                "what is your name", "who are you", "tell me about yourself", "what do you do",
                "are you real", "how's it going", "what's up"
            ],
            "help": [
                "help", "what can you do", "features", "how to use this", "options", 
                "commands", "menu", "help me", "can you help"
            ]
        }
        
        # Responses for specific intents
        self.responses = {
            "greetings": "Hello! I am your AI assistant. How can I help you today?",
            "farewells": "Goodbye! It was nice chatting with you. Have a wonderful day!",
            "small_talk": "I am a conversational AI assistant powered by DialoGPT and scikit-learn! I run locally on Python.",
            "help": (
                "Here is what I can do:\n"
                "1. **Conversational AI**: Chat about anything you'd like.\n"
                "2. **Intent Detection**: I recognize greetings, farewells, and help commands.\n"
                "3. **Voice Mode**: Speak using the microphone or listen to my replies.\n"
                "4. **Fine-tuning**: You can run train.py to train me on custom topics."
            )
        }
        
        self.model = None
        self._train_classifier()
        
    def _train_classifier(self):
        """Trains the TF-IDF vectorizer + Naive Bayes pipeline."""
        X = []
        y = []
        for intent, phrases in self.training_data.items():
            for phrase in phrases:
                X.append(phrase.lower())
                y.append(intent)
                
        # Build training pipeline
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer()),
            ('clf', MultinomialNB())
        ])
        self.model.fit(X, y)
        
    def predict_intent(self, text: str, threshold: float = 0.55):
        """
        Predicts the intent of a given text.
        If confidence is below threshold, returns None (will fallback to DialoGPT).
        
        Args:
            text (str): User input.
            threshold (float): Confidence threshold to trigger a pre-defined intent.
            
        Returns:
            tuple: (intent_name, response_text) or (None, None)
        """
        if not text or text.strip() == "":
            return None, None
            
        cleaned_text = text.strip().lower()
        
        # Simple exact matches first
        if cleaned_text in ["hi", "hello", "hey"]:
            return "greetings", self.responses["greetings"]
        if cleaned_text in ["bye", "goodbye"]:
            return "farewells", self.responses["farewells"]
        if cleaned_text in ["help"]:
            return "help", self.responses["help"]
            
        # Classify probability
        probs = self.model.predict_proba([cleaned_text])[0]
        max_idx = np.argmax(probs)
        max_prob = probs[max_idx]
        predicted_class = self.model.classes_[max_idx]
        
        if max_prob >= threshold:
            return predicted_class, self.responses[predicted_class]
            
        # Keyword-based fallbacks (hybrid classification approach)
        if "help" in cleaned_text or "features" in cleaned_text or "commands" in cleaned_text:
            return "help", self.responses["help"]
        if "bye" in cleaned_text or "goodbye" in cleaned_text:
            return "farewells", self.responses["farewells"]
        if cleaned_text.startswith("hi ") or cleaned_text.startswith("hello ") or cleaned_text.startswith("hey "):
            return "greetings", self.responses["greetings"]
        
        return None, None


class ChatbotModel:
    """
    Wraps DialoGPT model loading, history accumulation, and inference generation.
    Supports dynamic swapping of base and fine-tuned checkpoints.
    """
    def __init__(self, model_name_or_path: str = "microsoft/DialoGPT-small"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name_or_path = model_name_or_path
        self.tokenizer = None
        self.model = None
        self.load_model(model_name_or_path)
        
    def load_model(self, model_name_or_path: str):
        """Loads or reloads the HuggingFace model and tokenizer."""
        print(f"Loading conversational model from: {model_name_or_path} on {self.device}...")
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            # DialoGPT does not have a pad token by default, use eos token
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
            self.model.to(self.device)
            self.model_name_or_path = model_name_or_path
            print("Model loaded successfully.")
            return True
        except Exception as e:
            print(f"Error loading model from '{model_name_or_path}': {e}")
            if model_name_or_path != "microsoft/DialoGPT-small":
                print("Falling back to default 'microsoft/DialoGPT-small'...")
                return self.load_model("microsoft/DialoGPT-small")
            else:
                raise RuntimeError("Failed to load even the base DialoGPT model. Please check network/dependencies.")

    def generate_response(self, user_message: str, chat_history: list) -> str:
        """
        Generates a bot response using the loaded DialoGPT model.
        Maintains multi-turn context by building tokenized conversation history.
        
        Args:
            user_message (str): Current message from the user.
            chat_history (list): List of tuples [(user_msg, bot_msg), ...] representing history.
            
        Returns:
            str: Generated bot reply.
        """
        if not self.model or not self.tokenizer:
            return "Error: Chatbot model is not loaded."
            
        try:
            # Format conversational history for DialoGPT:
            # User1 <EOS> Bot1 <EOS> User2 <EOS> Bot2 <EOS> ... UserCurrent <EOS>
            history_text = ""
            # Limit to the last 10 messages (5 turns) of conversation to fit within max token limits
            for msg in chat_history[-10:]:
                if isinstance(msg, dict):
                    role = msg.get("role")
                    content = msg.get("content", "")
                else:
                    role = getattr(msg, "role", None)
                    content = getattr(msg, "content", "")
                    
                if role in ["user", "assistant"] and isinstance(content, str):
                    history_text += content + self.tokenizer.eos_token
                
            # Append current user message
            history_text += user_message + self.tokenizer.eos_token
            
            # Tokenize conversation history
            input_ids = self.tokenizer.encode(history_text, return_tensors='pt').to(self.device)
            
            # Ensure sequence length does not overflow maximum positions (typically 1024)
            if input_ids.shape[-1] > 900:
                # Prune history further if too long
                # Re-tokenize only the current turn
                history_text = user_message + self.tokenizer.eos_token
                input_ids = self.tokenizer.encode(history_text, return_tensors='pt').to(self.device)
                
            # Create attention mask
            attention_mask = torch.ones(input_ids.shape, dtype=torch.long, device=self.device)
            
            # Generate response tokens
            with torch.no_grad():
                output_ids = self.model.generate(
                    input_ids,
                    attention_mask=attention_mask,
                    max_length=input_ids.shape[-1] + 128,  # Allow generating up to 128 new tokens
                    pad_token_id=self.tokenizer.eos_token_id,
                    no_repeat_ngram_size=3,
                    do_sample=True,
                    top_k=50,
                    top_p=0.9,
                    temperature=0.75,
                    repetition_penalty=1.2
                )
                
            # Extract only the generated response tokens (past the input sequence)
            generated_tokens = output_ids[0][input_ids.shape[-1]:]
            
            # Decode to text
            bot_response = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            bot_response = bot_response.strip()
            
            # Fallback for empty replies
            if not bot_response:
                bot_response = "I see. Tell me more about that."
                
            return bot_response
            
        except Exception as e:
            print(f"Error during model generation: {e}")
            return "I apologize, but I encountered an error while processing your request. Could you try saying that again?"
