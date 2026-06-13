import os
import unittest
import py_compile
import json
from model import IntentClassifier
from utils import save_chat_log

class TestChatboxApplication(unittest.TestCase):
    """
    Unit testing suite to verify syntax, intent classification correctness,
    and utility configurations.
    """
    
    def test_file_syntax(self):
        """Verify that all project source files are syntactically valid Python code."""
        source_files = ["model.py", "ui.py", "utils.py", "train.py", "app.py"]
        for file in source_files:
            self.assertTrue(os.path.exists(file), f"File {file} does not exist!")
            try:
                py_compile.compile(file, doraise=True)
                print(f"[TEST] Syntax check passed for: {file}")
            except py_compile.PyCompileError as e:
                self.fail(f"Syntax error found in {file}: {e}")

    def test_intent_classification(self):
        """Verify the IntentClassifier accurately detects pre-defined intents."""
        classifier = IntentClassifier()
        
        # Test exact match greetings
        intent, _ = classifier.predict_intent("Hi")
        self.assertEqual(intent, "greetings")
        
        intent, _ = classifier.predict_intent("hello there")
        self.assertEqual(intent, "greetings")
        
        # Test help intent
        intent, _ = classifier.predict_intent("can you help me?")
        self.assertEqual(intent, "help")
        
        # Test farewell intent
        intent, _ = classifier.predict_intent("goodbye")
        self.assertEqual(intent, "farewells")
        
        # Test out-of-scope query (should fallback to DialoGPT, returning None)
        intent, response = classifier.predict_intent("what is the chemical formula of glucose?")
        self.assertIsNone(intent)
        self.assertIsNone(response)
        
        print("[TEST] Intent classification testing passed successfully.")

    def test_save_chat_logs(self):
        """Verify that conversation logs are correctly stored in JSON format."""
        test_history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hello! I am your AI assistant. How can I help you today?"},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "I believe that is 4."}
        ]
        
        log_file = "test_chat_logs.json"
        
        # Remove any existing test file
        if os.path.exists(log_file):
            os.remove(log_file)
            
        # Save logs
        filepath = save_chat_log(test_history, log_file=log_file)
        
        self.assertIsNotNone(filepath)
        self.assertTrue(os.path.exists(filepath))
        
        # Read file contents and verify format
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        self.assertIsInstance(data, list)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["conversation"][0]["user"], "Hello")
        self.assertEqual(data[0]["conversation"][1]["bot"], "I believe that is 4.")
        
        # Clean up
        os.remove(filepath)
        print("[TEST] Log saving utility testing passed successfully.")

if __name__ == "__main__":
    unittest.main()
