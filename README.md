# IntrudeX - AI Intrusion Detection & Adversarial Attack Simulator

## Overview
IntrudeX is an AI-based intrusion detection system that demonstrates how machine learning models can be attacked using adversarial techniques.

This project includes:
- A trained IDS model using real network traffic data
- Simulation of multiple adversarial attacks
- A Flask-based web interface for real-time visualization

## Components

### 1. Model Training (capstone.py)
- Trained on CICIDS / DDoS dataset
- Includes:
  - Data preprocessing
  - Neural network model (PyTorch)
  - Evaluation metrics
  - Attack simulations (FGSM, PGD, RL-based)

### 2. Web App (Flask)
- Real-time attack simulation
- Streaming results using SSE
- Visual interface

## Attacks Implemented
- FGSM
- PGD
- Black-box DQN attack
- Phishing-based RL attack
- Hybrid attack

## Tech Stack
- Python
- Flask
- PyTorch
- NumPy, Pandas
- Scikit-learn

## How to Run

### Install dependencies
pip install -r requirements.txt

### Run Flask app
cd app
python app.py

Open in browser:
http://127.0.0.1:5000/

## Future Improvements
- Real-time network traffic integration
- Dashboard visualization
- Cloud deployment

## Author
Aryan More