"""
Test script to verify installation and model loading.
"""

import sys
import os

def test_installation():
    """Test if all dependencies are installed correctly."""
    print("Testing installation...")
    
    try:
        # Test basic imports
        print("1. Testing basic imports...")
        import streamlit
        print("   [OK] streamlit")
        import pandas as pd
        print("   [OK] pandas")
        import numpy as np
        print("   [OK] numpy")
        import plotly
        print("   [OK] plotly")
        import transformers
        print("   [OK] transformers")
        import networkx
        print("   [OK] networkx")
        
        # Test spaCy model
        print("\n2. Testing spaCy model...")
        import spacy
        nlp = spacy.load("en_core_web_sm")
        print("   [OK] spaCy model 'en_core_web_sm' loaded successfully")
        
        # Test custom modules
        print("\n3. Testing custom modules...")
        sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
        from preprocessing import ConversationPreprocessor
        preprocessor = ConversationPreprocessor()
        print("   [OK] ConversationPreprocessor")
        
        from power_dynamics import PowerDynamicsAnalyzer
        power_analyzer = PowerDynamicsAnalyzer()
        print("   [OK] PowerDynamicsAnalyzer")
        
        from emotion_contagion import EmotionContagionAnalyzer
        emotion_analyzer = EmotionContagionAnalyzer()
        print("   [OK] EmotionContagionAnalyzer")
        
        from cognitive_load import CognitiveLoadAnalyzer
        cognitive_analyzer = CognitiveLoadAnalyzer()
        print("   [OK] CognitiveLoadAnalyzer")
        
        from influence_network import InfluenceNetworkAnalyzer
        influence_analyzer = InfluenceNetworkAnalyzer()
        print("   [OK] InfluenceNetworkAnalyzer")
        
        print("\n[SUCCESS] All tests passed! Installation is complete.")
        print("\nYou can now run the dashboard with:")
        print("   streamlit run dashboard.py")
        
    except ImportError as e:
        print(f"\n[ERROR] Import error: {e}")
        print("Please run: pip install -r requirements.txt")
        sys.exit(1)
    except OSError as e:
        print(f"\n[ERROR] Model loading error: {e}")
        print("Please run: python -m spacy download en_core_web_sm")
        sys.exit(1)
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    test_installation()

