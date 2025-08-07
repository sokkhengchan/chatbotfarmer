#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FarmerChat AI - Agricultural Chatbot Application
Development Team: លិត ដាវីត, ចាន់ សុខខេង, ហ៊ គីមហេង, ហ៊ុន ម៉េងហៃ
Supervisor: សាស្រ្តាចារ្យ សេក​ សុជាតិ
"""

import sys
import os
import json
import sqlite3
import datetime
from typing import Dict, List, Optional
import threading
import traceback

# PyQt6 imports
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QStackedWidget, QPushButton, QLabel, QTextEdit, QLineEdit,
    QScrollArea, QFrame, QMessageBox, QComboBox, QProgressBar,
    QTabWidget, QTableWidget, QTableWidgetItem, QHeaderView,
    QSplitter, QGroupBox, QCheckBox, QSpinBox, QFileDialog, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QSize
from PyQt6.QtGui import QFont, QPalette, QColor, QPixmap, QIcon

# AI and ML imports
try:
    import openai
    from openai import OpenAI
    # Add Google Gemini import
    import google.generativeai as genai
    from transformers import pipeline, AutoTokenizer, AutoModel
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
except ImportError as e:
    print(f"Warning: Some AI libraries not installed: {e}")
    openai = None
    genai = None

# TTS and OCR imports
try:
    import pyttsx3
    from gtts import gTTS
    import io
    import pygame
    import pytesseract
    from PIL import Image
except ImportError as e:
    print(f"Warning: TTS/OCR libraries not installed: {e}")

class DatabaseManager:
    """Database manager for SQLite and JSON operations"""
    
    def __init__(self, db_path="farmer_chatbot.db"):
        self.db_path = db_path
        self.json_backup = "chat_history.json"
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database with required tables"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create users table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                phone TEXT,
                location TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        # Create chat_history table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS chat_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                disease_type TEXT,
                confidence REAL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id)
            )
        ''')
        
        # Create diseases table
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS diseases (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name_khmer TEXT NOT NULL,
                name_english TEXT NOT NULL,
                symptoms TEXT,
                treatment TEXT,
                prevention TEXT,
                severity INTEGER DEFAULT 1
            )
        ''')
        
        # Insert sample disease data
        sample_diseases = [
            ("ជំងឺស្លឹកស្វាយ", "Rice Blast", "ស្លឹកមានពណ៌លឿង ឬត្នោត", "ប្រើថ្នាំសំលាប់ផ្សិត", "រក្សាចម្ងាយរវាងដំណាំ", 3),
            ("ជំងឺឫសពុក", "Root Rot", "ឫសពុក និងស្លឹកស្លា", "ចូលទឹកតិច និងប្រើថ្នាំព្យាបាល", "ការពារទឹកជន់", 4),
            ("សត្វល្អិតស្លឹក", "Leaf Insect", "ស្លឹកដំណាំត្រូវស្លាប់", "ប្រើថ្នាំសំលាប់សត្វល្អិត", "បាញ់ថ្នាំការពារ", 2)
        ]
        
        for disease in sample_diseases:
            cursor.execute('''
                INSERT OR IGNORE INTO diseases 
                (name_khmer, name_english, symptoms, treatment, prevention, severity)
                VALUES (?, ?, ?, ?, ?, ?)
            ''', disease)
        
        conn.commit()
        conn.close()
    
    def add_user(self, name: str, phone: str = "", location: str = "") -> int:
        """Add new user to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO users (name, phone, location) VALUES (?, ?, ?)",
            (name, phone, location)
        )
        user_id = cursor.lastrowid
        conn.commit()
        conn.close()
        return user_id
    
    def save_chat(self, user_id: int, question: str, answer: str, 
                     disease_type: str = "", confidence: float = 0.0):
        """Save chat history to database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO chat_history 
            (user_id, question, answer, disease_type, confidence)
            VALUES (?, ?, ?, ?, ?)
        ''', (user_id, question, answer, disease_type, confidence))
        conn.commit()
        conn.close()
        
        # Also backup to JSON
        self.backup_to_json()
    
    def get_chat_history(self, user_id: int = None) -> List[Dict]:
        """Get chat history from database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        if user_id:
            cursor.execute(
                "SELECT * FROM chat_history WHERE user_id = ? ORDER BY timestamp DESC",
                (user_id,)
            )
        else:
            cursor.execute("SELECT * FROM chat_history ORDER BY timestamp DESC")
        
        columns = [desc[0] for desc in cursor.description]
        history = [dict(zip(columns, row)) for row in cursor.fetchall()]
        conn.close()
        return history
    
    def backup_to_json(self):
        """Backup chat history to JSON file"""
        history = self.get_chat_history()
        with open(self.json_backup, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2, default=str)

class AIEngine:
    """AI engine for disease detection and chatbot responses"""
    
    def __init__(self):
        self.openai_client = None
        self.gemini_client = None
        self.tfidf_vectorizer = TfidfVectorizer()
        self.disease_knowledge = self._load_disease_knowledge()
        self.api_key = None
        self.ai_service = "openai"
        self.init_ai_models()
    
    def init_ai_models(self):
        """Initialize AI models"""
        if openai:
            print("OpenAI client initialized, waiting for API key.")
        if genai:
            print("Gemini client initialized, waiting for API key.")
        print("AI models initialized successfully")
    
    def set_api_key(self, api_key: str, service: str):
        """Set the API key and AI service dynamically"""
        self.api_key = api_key
        self.ai_service = service
        
        if self.ai_service == "OpenAI" and openai:
            try:
                self.openai_client = OpenAI(api_key=api_key)
                self.openai_client.models.list()
                print("OpenAI API key is valid.")
            except openai.AuthenticationError:
                print("Error: Invalid OpenAI API key provided.")
                self.openai_client = None
            except Exception as e:
                print(f"An error occurred while verifying the OpenAI API key: {e}")
                self.openai_client = None
        
        elif self.ai_service == "Google Gemini" and genai:
            try:
                genai.configure(api_key=api_key)
                self.gemini_client = genai.GenerativeModel('gemini-pro')
                self.gemini_client.generate_content("test")
                print("Gemini API key is valid.")
            except Exception as e:
                print(f"An error occurred while verifying the Gemini API key: {e}")
                self.gemini_client = None
        
        else:
            print(f"Warning: No API client configured for service '{service}'.")

    def _load_disease_knowledge(self) -> Dict:
        """Load disease knowledge base"""
        return {
            "rice_blast": {
                "symptoms": ["yellow leaves", "brown spots", "wilting"],
                "treatment": "Apply fungicide, improve drainage",
                "severity": "high"
            },
            "root_rot": {
                "symptoms": ["root decay", "stunted growth", "yellowing"],
                "treatment": "Reduce watering, apply root treatment",
                "severity": "very high"
            },
            "leaf_insects": {
                "symptoms": ["holes in leaves", "visible insects", "leaf damage"],
                "treatment": "Apply insecticide, manual removal",
                "severity": "medium"
            }
        }
    
    def analyze_disease(self, symptoms: str, language: str = "en") -> Dict:
        """Analyze disease based on symptoms"""
        try:
            if self.ai_service == "OpenAI" and self.openai_client:
                prompt = f"As an agricultural expert, analyze the following symptoms in a single paragraph and suggest a possible disease, its severity, and a treatment plan. Respond in {language}. Symptoms: {symptoms}"
                response = self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}]
                )
                content = response.choices[0].message.content
                return {
                    "disease": "Analyzed by OpenAI",
                    "confidence": 1.0,
                    "treatment": content,
                    "severity": "Unknown (AI needs more context)"
                }
            elif self.ai_service == "Google Gemini" and self.gemini_client:
                prompt = f"As an agricultural expert, analyze the following symptoms in a single paragraph and suggest a possible disease, its severity, and a treatment plan. Respond in {language}. Symptoms: {symptoms}"
                response = self.gemini_client.generate_content(prompt)
                content = response.text
                return {
                    "disease": "Analyzed by Gemini",
                    "confidence": 1.0,
                    "treatment": content,
                    "severity": "Unknown (AI needs more context)"
                }
            else:
                symptoms_lower = symptoms.lower()
                best_match = None
                max_score = 0
                
                for disease, info in self.disease_knowledge.items():
                    score = sum(1 for symptom in info["symptoms"] if symptom.lower() in symptoms_lower)
                    
                    if score > max_score:
                        max_score = score
                        best_match = disease
                
                if best_match and max_score > 0:
                    confidence = min(max_score / len(self.disease_knowledge[best_match]["symptoms"]), 1.0)
                    return {
                        "disease": best_match,
                        "confidence": confidence,
                        "treatment": self.disease_knowledge[best_match]["treatment"],
                        "severity": self.disease_knowledge[best_match]["severity"]
                    }
                else:
                    return {
                        "disease": "unknown",
                        "confidence": 0.0,
                        "treatment": "Please provide more specific symptoms or consult an expert",
                        "severity": "unknown"
                    }
        
        except openai.AuthenticationError as e:
            print(f"Authentication Error: Your OpenAI API key is invalid. {e}")
            return {
                "disease": "Authentication Error",
                "confidence": 0.0,
                "treatment": "Please check your OpenAI API key in the settings.",
                "severity": "critical"
            }
        except openai.OpenAIError as e:
            print(f"OpenAI API Error: {e}")
            return {
                "disease": "API Error",
                "confidence": 0.0,
                "treatment": f"An error occurred with the OpenAI API. Details: {e}",
                "severity": "unknown"
            }
        except Exception as e:
            print(f"Error in disease analysis: {e}")
            traceback.print_exc()
            return {
                "disease": "error",
                "confidence": 0.0,
                "treatment": "Analysis failed. A network or program error occurred. Please check your API key and internet connection.",
                "severity": "unknown"
            }
    
    def generate_response(self, question: str, language: str = "en") -> str:
        """Generate chatbot response using the selected AI service"""
        try:
            if self.ai_service == "OpenAI" and self.openai_client:
                prompt = f"You are a helpful agricultural assistant. Answer the user's question about farming or crops. Respond in {language}. Question: {question}"
                response = self.openai_client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[{"role": "user", "content": prompt}]
                )
                return response.choices[0].message.content
            elif self.ai_service == "Google Gemini" and self.gemini_client:
                prompt = f"You are a helpful agricultural assistant. Answer the user's question about farming or crops. Respond in {language}. Question: {question}"
                response = self.gemini_client.generate_content(prompt)
                return response.text
            else:
                question_lower = question.lower()
                if language == "km":
                    if any(word in question_lower for word in ["ជំងឺ", "ដំណាំ", "ស្លឹក"]):
                        return "អ្នកអាចពិពណ៌នាអំពីរោគសញ្ញាដែលអ្នកកំពុងឃើញនៅលើដំណាំរបស់អ្នក។ ខ្ញុំនឹងជួយវិភាគ និងផ្តល់ដំណោះស្រាយ។"
                    else:
                        return "សួស្តី! ខ្ញុំជាអ្នកជួយការកសិកម្ម។ តើអ្នកមានសំណួរអ្វីអំពីដំណាំរបស់អ្នក?"
                
                if any(word in question_lower for word in ["disease", "sick", "problem", "help"]):
                    return "I can help you identify plant diseases. Please describe the symptoms you're seeing on your crops."
                elif any(word in question_lower for word in ["treatment", "cure", "medicine"]):
                    return "For proper treatment recommendations, please first describe the symptoms or disease affecting your plants."
                else:
                    return "Hello! I'm your agricultural assistant. How can I help you with your crops today?"
        
        except openai.AuthenticationError as e:
            print(f"Authentication Error: Your OpenAI API key is invalid. {e}")
            return "I'm sorry, I encountered an authentication error. Please check your API key in the settings."
        except openai.OpenAIError as e:
            print(f"OpenAI API Error: {e}")
            return "I'm sorry, an API error occurred. Please try again later."
        except Exception as e:
            print(f"Error generating response with AI: {e}")
            traceback.print_exc()
            return "I'm sorry, I encountered an error while trying to connect to the AI. Please check your internet connection or try again later."

class HomeWidget(QWidget):
    def __init__(self, language_manager):
        super().__init__()
        self.language_manager = language_manager
        layout = QVBoxLayout(self)
        self.setFont(QFont('Khmer OS Content', 14))

        # Header
        header_layout = QHBoxLayout()
        self.home_label = QLabel("🏠 ផ្ទះធំដំបូង")
        header_layout.addWidget(self.home_label)
        layout.addLayout(header_layout)

        # Content
        content_layout = QVBoxLayout()
        self.menu_items = {
            "en": ["• Planting methods", "• AI Models", "• Agricultural Knowledge", "• Agricultural News"],
            "km": ["• វិធីដាំដំណាំ", "• គំរូ AI", "• ចំណេះដឹងកសិកម្ម", "• ព័ត៌មានកសិកម្ម"]
        }
        self.labels = []
        for item in self.menu_items["km"]:
            label = QLabel(item)
            content_layout.addWidget(label)
            self.labels.append(label)

        layout.addLayout(content_layout)
        layout.addStretch()
        
        self.language_manager.language_changed.connect(self.update_ui_text)
    
    def update_ui_text(self, lang_code):
        if lang_code == "en":
            self.home_label.setText("🏠 Home")
            for i, label in enumerate(self.labels):
                label.setText(self.menu_items["en"][i])
        elif lang_code == "km":
            self.home_label.setText("🏠 ផ្ទះធំដំបូង")
            for i, label in enumerate(self.labels):
                label.setText(self.menu_items["km"][i])

class ChatAIWidget(QWidget):
    message_sent = pyqtSignal(str)
    language_changed = pyqtSignal(str)

    def __init__(self, ai_engine: AIEngine, db_manager: DatabaseManager, language_manager):
        super().__init__()
        self.ai_engine = ai_engine
        self.db_manager = db_manager
        self.language_manager = language_manager
        self.current_language_code = "km"
        self.init_ui()

    def init_ui(self):
        layout = QVBoxLayout(self)
        self.setFont(QFont('Khmer OS Content', 14))

        # Header
        header_layout = QHBoxLayout()
        self.header_label = QLabel("💬 ជជែកជាមួយ AI")
        self.lang_combo = QComboBox()
        self.lang_combo.addItems(["ភាសាខ្មែរ (Khmer)", "English"])
        self.lang_combo.setCurrentIndex(0)
        self.lang_combo.currentTextChanged.connect(self.change_language)
        
        header_layout.addWidget(self.header_label)
        header_layout.addWidget(self.lang_combo)
        layout.addLayout(header_layout)

        # Chat display
        self.chat_display = QTextEdit()
        self.chat_display.setReadOnly(True)
        self.chat_display.setFont(QFont('Khmer OS Content', 12))
        layout.addWidget(self.chat_display)
        
        # Symptoms analysis section
        self.symptoms_input = QTextEdit()
        self.symptoms_input.setPlaceholderText("ពិពណ៌នាអំពីរោគសញ្ញា...")
        self.symptoms_input.setMaximumHeight(60)
        self.symptoms_input.setFont(QFont('Khmer OS Content', 12))
        
        self.analyze_button = QPushButton("វិភាគជំងឺ")
        self.analyze_button.clicked.connect(self.analyze_disease)
        
        layout.addWidget(self.symptoms_input)
        layout.addWidget(self.analyze_button)
        
        # Input Area
        input_layout = QHBoxLayout()
        self.message_input = QLineEdit()
        self.message_input.setPlaceholderText("វាយសំណួររបស់អ្នក...")
        self.message_input.setFont(QFont('Khmer OS Content', 12))
        self.message_input.returnPressed.connect(self.send_message)

        self.send_button = QPushButton("ផ្ញើ")
        self.send_button.clicked.connect(self.send_message)
        self.send_button.setMinimumSize(QSize(60, 30))

        input_layout.addWidget(self.message_input)
        input_layout.addWidget(self.send_button)

        layout.addLayout(input_layout)
        
        self.add_message("AI", "សួស្តី! ខ្ញុំជាអ្នកជួយការកសិកម្ម។ តើខ្ញុំអាចជួយអ្នកដោយរបៀបណា?", "bot")
    
    def change_language(self, language: str):
        if "English" in language:
            self.current_language_code = "en"
            self.header_label.setText("💬 Chat with AI")
            self.symptoms_input.setPlaceholderText("Describe symptoms...")
            self.analyze_button.setText("Analyze Disease")
            self.message_input.setPlaceholderText("Type your question...")
            self.send_button.setText("Send")
            self.language_manager.set_language("en")
        else:
            self.current_language_code = "km"
            self.header_label.setText("💬 ជជែកជាមួយ AI")
            self.symptoms_input.setPlaceholderText("ពិពណ៌នាអំពីរោគសញ្ញា...")
            self.analyze_button.setText("វិភាគជំងឺ")
            self.message_input.setPlaceholderText("វាយសំណួររបស់អ្នក...")
            self.send_button.setText("ផ្ញើ")
            self.language_manager.set_language("km")

    def add_message(self, sender: str, message: str, msg_type: str = "user"):
        color = "#2196F3" if msg_type == "bot" else "#4CAF50"
        
        html_message = f"""
        <div style="margin-bottom: 10px;">
            <span style="color: {color}; font-weight: bold;">{sender}</span>
            <br>
            <div style="background-color: #f5f5f5; padding: 8px; border-radius: 5px; margin-top: 5px;">
                {message}
            </div>
        </div>
        """
        self.chat_display.append(html_message)
        scrollbar = self.chat_display.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def send_message(self):
        message = self.message_input.text().strip()
        if not message:
            return

        user_label = "អ្នក" if self.current_language_code == "km" else "You"
        bot_label = "AI"
        
        self.add_message(user_label, message, "user")
        self.message_input.clear()
        
        response = self.ai_engine.generate_response(message, self.current_language_code)
        self.add_message(bot_label, response, "bot")
        
        self.db_manager.save_chat(1, message, response)

    def analyze_disease(self):
        symptoms = self.symptoms_input.toPlainText().strip()
        if not symptoms:
            QMessageBox.warning(self, "Warning", "Please describe the symptoms first.")
            return

        result = self.ai_engine.analyze_disease(symptoms, self.current_language_code)
        
        # Emit the signal to the main window to update the result widget
        self.message_sent.emit(json.dumps(result))


class ResultWidget(QWidget):
    def __init__(self, language_manager):
        super().__init__()
        self.language_manager = language_manager
        layout = QVBoxLayout(self)
        self.setFont(QFont('Khmer OS Content', 14))
        
        self.labels_text = {
            "en": {
                "header": "📊 Results",
                "disease": "Disease: ",
                "confidence": "Confidence: ",
                "treatment": "Treatment: ",
                "severity": "Severity: "
            },
            "km": {
                "header": "📊 លទ្ធផល",
                "disease": "ជំងឺ: ",
                "confidence": "ភាពជឿជាក់: ",
                "treatment": "ការព្យាបាល: ",
                "severity": "កម្រិតធ្ងន់ធ្ងរ: "
            }
        }

        # Header
        header_layout = QHBoxLayout()
        self.header_label = QLabel(self.labels_text["km"]["header"])
        header_layout.addWidget(self.header_label)
        layout.addLayout(header_layout)

        # Content
        self.disease_label = QLabel(self.labels_text["km"]["disease"])
        self.confidence_label = QLabel(self.labels_text["km"]["confidence"])
        self.treatment_label = QLabel(self.labels_text["km"]["treatment"])
        self.severity_label = QLabel(self.labels_text["km"]["severity"])

        layout.addWidget(self.disease_label)
        layout.addWidget(self.confidence_label)
        layout.addWidget(self.treatment_label)
        layout.addWidget(self.severity_label)
        
        layout.addStretch()
        
        self.language_manager.language_changed.connect(self.update_ui_text)

    def update_ui_text(self, lang_code):
        labels = self.labels_text[lang_code]
        self.header_label.setText(labels["header"])
        self.disease_label.setText(labels["disease"])
        self.confidence_label.setText(labels["confidence"])
        self.treatment_label.setText(labels["treatment"])
        self.severity_label.setText(labels["severity"])

    def update_result(self, result: Dict, lang_code):
        labels = self.labels_text[lang_code]
        
        disease_name = result.get('disease', 'Not found')
        confidence = result.get('confidence', 0)
        treatment = result.get('treatment', 'Not found')
        severity = result.get('severity', 'Not found')
        
        self.disease_label.setText(f"{labels['disease']} {disease_name}")
        self.confidence_label.setText(f"{labels['confidence']} {confidence:.2%}")
        self.treatment_label.setText(f"{labels['treatment']} {treatment}")
        self.severity_label.setText(f"{labels['severity']} {severity}")


class SettingsWidget(QWidget):
    def __init__(self, ai_engine, language_manager):
        super().__init__()
        self.ai_engine = ai_engine
        self.language_manager = language_manager
        layout = QVBoxLayout(self)
        self.setFont(QFont('Khmer OS Content', 14))

        self.labels_text = {
            "en": {
                "header": "⚙️ Settings",
                "ai_settings": "AI Settings",
                "service": "AI Service:",
                "openai_key": "OpenAI API Key:",
                "gemini_key": "Gemini API Key:",
                "contact_info": "Contact Information:",
                "contact_text": "Email: support@farmerchatbot.com\nPhone: 012 345 678\nVersion: 1.0.0",
                "backup_button": "Backup History",
                "clear_button": "Clear History",
                "logout_button": "Log out"
            },
            "km": {
                "header": "⚙️ ការកំណត់",
                "ai_settings": "ការកំណត់ AI",
                "service": "សេវា AI:",
                "openai_key": "OpenAI API Key:",
                "gemini_key": "Gemini API Key:",
                "contact_info": "ព័ត៌មានទំនាក់ទំនង:",
                "contact_text": "Email: support@farmerchatbot.com\nPhone: 012 345 678\nVersion: 1.0.0",
                "backup_button": "បម្រុងទុក",
                "clear_button": "សម្អាតប្រវត្តិ",
                "logout_button": "ចាកចេញ"
            }
        }
        
        # Header
        header_layout = QHBoxLayout()
        self.header_label = QLabel(self.labels_text["km"]["header"])
        header_layout.addWidget(self.header_label)
        layout.addLayout(header_layout)

        # AI Settings
        ai_group = QGroupBox(self.labels_text["km"]["ai_settings"])
        ai_layout = QVBoxLayout()
        
        self.ai_service_label = QLabel(self.labels_text["km"]["service"])
        self.ai_service_combo = QComboBox()
        self.ai_service_combo.addItems(["OpenAI", "Google Gemini"])
        
        self.openai_key_label = QLabel(self.labels_text["km"]["openai_key"])
        self.openai_key_input = QLineEdit()
        self.openai_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        
        self.gemini_key_label = QLabel(self.labels_text["km"]["gemini_key"])
        self.gemini_key_input = QLineEdit()
        self.gemini_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        
        ai_layout.addWidget(self.ai_service_label)
        ai_layout.addWidget(self.ai_service_combo)
        ai_layout.addWidget(self.openai_key_label)
        ai_layout.addWidget(self.openai_key_input)
        ai_layout.addWidget(self.gemini_key_label)
        ai_layout.addWidget(self.gemini_key_input)
        
        ai_group.setLayout(ai_layout)
        layout.addWidget(ai_group)

        # Contact Info
        self.contact_label = QLabel(self.labels_text["km"]["contact_info"])
        self.contact_text = QTextEdit(self.labels_text["km"]["contact_text"])
        self.contact_text.setReadOnly(True)
        self.contact_text.setFont(QFont('Khmer OS Content', 12))
        self.contact_text.setMaximumHeight(80)
        layout.addWidget(self.contact_label)
        layout.addWidget(self.contact_text)
        
        # Action buttons
        button_layout = QVBoxLayout()
        self.save_button = QPushButton("Save Settings")
        self.save_button.clicked.connect(self.save_settings)
        self.backup_button = QPushButton(self.labels_text["km"]["backup_button"])
        self.clear_button = QPushButton(self.labels_text["km"]["clear_button"])
        self.logout_button = QPushButton(self.labels_text["km"]["logout_button"])
        
        button_layout.addWidget(self.save_button)
        button_layout.addWidget(self.backup_button)
        button_layout.addWidget(self.clear_button)
        button_layout.addWidget(self.logout_button)
        
        layout.addLayout(button_layout)
        layout.addStretch()
        
        self.language_manager.language_changed.connect(self.update_ui_text)

    def update_ui_text(self, lang_code):
        labels = self.labels_text[lang_code]
        self.header_label.setText(labels["header"])
        self.ai_service_label.setText(labels["service"])
        self.openai_key_label.setText(labels["openai_key"])
        self.gemini_key_label.setText(labels["gemini_key"])
        self.contact_label.setText(labels["contact_info"])
        self.contact_text.setText(labels["contact_text"])
        self.backup_button.setText(labels["backup_button"])
        self.clear_button.setText(labels["clear_button"])
        self.logout_button.setText(labels["logout_button"])

    def save_settings(self):
        try:
            settings = {
                'ai': {
                    'ai_service': self.ai_service_combo.currentText(),
                    'openai_api_key': self.openai_key_input.text(),
                    'gemini_api_key': self.gemini_key_input.text()
                }
            }
            
            with open('settings.json', 'w', encoding='utf-8') as f:
                json.dump(settings, f, ensure_ascii=False, indent=2)
            
            QMessageBox.information(self, "Success", "Settings saved successfully!")
            
            self.ai_engine.set_api_key(settings['ai']['openai_api_key'], settings['ai']['ai_service'])
        
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Failed to save settings: {str(e)}")

class LanguageManager(QWidget):
    language_changed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._current_language = "km"
    
    def set_language(self, lang_code):
        if self._current_language != lang_code:
            self._current_language = lang_code
            self.language_changed.emit(lang_code)


class MainWindow(QMainWindow):
    """Main application window with the new 4-column layout"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FarmerChat AI - កម្មវិធីជំនួយការកសិកម្ម")
        self.setGeometry(100, 100, 1200, 800)

        self.db_manager = DatabaseManager()
        self.ai_engine = AIEngine()
        self.language_manager = LanguageManager()
        
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)

        self.home_widget = HomeWidget(self.language_manager)
        self.chat_widget = ChatAIWidget(self.ai_engine, self.db_manager, self.language_manager)
        self.result_widget = ResultWidget(self.language_manager)
        self.settings_widget = SettingsWidget(self.ai_engine, self.language_manager)

        main_layout.addWidget(self.home_widget)
        main_layout.addWidget(self.chat_widget)
        main_layout.addWidget(self.result_widget)
        main_layout.addWidget(self.settings_widget)
        
        self.chat_widget.message_sent.connect(self.handle_disease_analysis)
        
        self.load_settings()

    def handle_disease_analysis(self, result_json: str):
        result = json.loads(result_json)
        self.result_widget.update_result(result, self.language_manager._current_language)

    def load_settings(self):
        try:
            with open('settings.json', 'r', encoding='utf-8') as f:
                settings = json.load(f)
            self.apply_settings(settings)
            print("Settings loaded successfully.")
        except FileNotFoundError:
            print("settings.json not found. Using default settings.")
        except Exception as e:
            print(f"Error loading settings: {e}")
            
    def apply_settings(self, settings: Dict):
        try:
            ai_settings = settings.get('ai', {})
            service = ai_settings.get('ai_service', 'OpenAI')
            openai_key = ai_settings.get('openai_api_key', '')
            gemini_key = ai_settings.get('gemini_api_key', '')

            self.ai_engine.set_api_key(openai_key or gemini_key, service)
            
            self.settings_widget.openai_key_input.setText(openai_key)
            self.settings_widget.gemini_key_input.setText(gemini_key)
            self.settings_widget.ai_service_combo.setCurrentText(service)
        except Exception as e:
            print(f"Error applying settings: {e}")

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())