"""
Setup script for installing required dependencies and downloading models.
"""

import subprocess
import sys
import os

def install_requirements():
    """Install required packages."""
    print("Installing required packages...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("✓ Packages installed successfully!")

def download_spacy_model():
    """Download spaCy English model."""
    print("Downloading spaCy English model...")
    try:
        subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
        print("✓ spaCy model downloaded successfully!")
    except subprocess.CalledProcessError as e:
        print(f"⚠ Warning: Could not download spaCy model automatically.")
        print("  Please run manually: python -m spacy download en_core_web_sm")
        print("  The application will work without it, but with limited features.")
        return False
    return True

def download_nltk_data():
    """Download required NLTK data."""
    print("Downloading NLTK data...")
    import nltk
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    print("✓ NLTK data downloaded successfully!")

if __name__ == "__main__":
    print("🚀 Setting up Conversational Power Dynamics Analyzer...\n")
    
    try:
        install_requirements()
        download_spacy_model()
        download_nltk_data()
        
        print("\n✅ Setup complete! You can now run the dashboard with:")
        print("   streamlit run dashboard.py")
        
    except Exception as e:
        print(f"\n❌ Setup failed: {e}")
        sys.exit(1)

