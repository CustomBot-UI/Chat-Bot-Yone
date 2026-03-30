# 🤖 Yone - Emotional Intelligence Chatbot System

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-2.3+-green.svg)](https://flask.palletsprojects.com/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.14+-red.svg)](https://neo4j.com/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Yone is an advanced AI chatbot that combines **AIML** (Artificial Intelligence Markup Language) with real-time emotional intelligence, sentiment analysis, face recognition, and ESP32 hardware integration. The system understands user emotions, remembers conversation context, defines words using WordNet, and can even play YouTube music on command!

## ✨ Key Features

### 🧠 Core Intelligence
- **AIML-Based Conversations**: Primary responder with emotion-specific patterns
- **Emotional Context Tracking**: Maintains conversation history and user mood trends
- **Sentiment Analysis**: Real-time emotion detection (happy/sad/neutral) with intensity levels
- **Crisis Detection**: Identifies and responds to crisis indicators with appropriate support

### 🔐 User System
- **Secure Registration/Login**: Password hashing with Werkzeug security
- **Face Recognition Login**: Biometric authentication using OpenCV and face_recognition
- **User Profiles**: Stores name, email, gender, date of birth in Neo4j graph database
- **Session Management**: Tracks conversation history per user session

### 🗣️ Multimodal Interaction
- **Text Chat**: Web-based chat interface with real-time responses
- **Speech-to-Text**: Voice input via browser microphone (Google Speech Recognition)
- **Text-to-Speech**: Audio responses saved as WAV files for hardware playback
- **YouTube Integration**: Search and play songs using yt-dlp + VLC media player

### 📚 Knowledge Features
- **WordNet Definitions**: Look up word definitions with examples
- **Multi-definition Support**: "More" command to cycle through multiple meanings
- **Topic Tracking**: Remembers conversation topics (work, family, health, etc.)

### 🔌 Hardware Integration (ESP32)
- **Audio Streaming Endpoints**: `/check_audio`, `/esp32_audio`, `/clear_audio`
- **WAV Format**: 16kHz, mono, 16-bit PCM for ESP32 compatibility
- **Polling Mechanism**: ESP32 checks for new audio responses

### 💾 Database (Neo4j)
- **Graph Structure**: Person → Session → Message relationships
- **Chat History**: Stores all user-bot interactions with sentiment data
- **Agent Tracking**: 'Yone' agent node with CREATED relationship

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| **Backend Framework** | Flask (Python) |
| **Chat Engine** | PyAIML (AIML Kernel) |
| **Database** | Neo4j Graph Database |
| **NLP/Sentiment** | NLTK (VADER, WordNet, Punkt) |
| **Face Recognition** | OpenCV, face_recognition |
| **Speech-to-Text** | Google Speech Recognition |
| **Text-to-Speech** | gTTS (Google Text-to-Speech) |
| **Audio Processing** | FFmpeg |
| **YouTube Streaming** | yt-dlp |
| **Media Player** | VLC/mpv |
| **Hardware** | ESP32 with I2S Amplifier |

## 📁 Project Structure
