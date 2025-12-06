"""
Topic Classification Module using BERT/RoBERTa models.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

class TopicClassifier:
    """Classify conversation turns by topic using transformer models."""
    
    def __init__(self, model_name: str = "roberta-base", use_device: Optional[str] = None):
        """
        Initialize topic classifier.
        
        Args:
            model_name: Hugging Face model name (default: roberta-base)
            use_device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.has_model = False
        self.classifier = None
        self.tokenizer = None
        self.model = None
        self.device = use_device
        
        # Default topics if no fine-tuned model
        self.default_topics = [
            "business", "technology", "health", "education", "entertainment",
            "sports", "politics", "science", "travel", "food", "general"
        ]
        
        if HAS_TRANSFORMERS:
            self._load_model()
        else:
            print("⚠️ Warning: transformers library not found. Install with: pip install transformers torch")
    
    def _load_model(self):
        """Load the transformer model."""
        try:
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            # Try to load as text classification pipeline
            try:
                self.classifier = pipeline(
                    "text-classification",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1
                )
                self.has_model = True
                print(f"✅ Loaded topic classifier: {self.model_name}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {self.model_name} as text-classification pipeline: {e}")
                print("   Falling back to keyword-based topic detection.")
                self.has_model = False
                
        except Exception as e:
            print(f"⚠️ Warning: Error loading topic classifier: {e}")
            self.has_model = False
    
    def classify_topic(self, text: str) -> Tuple[str, float]:
        """
        Classify a single text into a topic.
        
        Args:
            text: Input text to classify
            
        Returns:
            Tuple of (topic_label, confidence_score)
        """
        if not text or len(text.strip()) < 5:
            return ("general", 0.5)
        
        if self.has_model and self.classifier:
            try:
                result = self.classifier(text[:512])  # Limit to model's max length
                
                if isinstance(result, list) and len(result) > 0:
                    if isinstance(result[0], dict):
                        label = result[0].get('label', 'general')
                        score = result[0].get('score', 0.5)
                        # Normalize label (remove LABEL_ prefix if present)
                        if label.startswith('LABEL_'):
                            label = label.replace('LABEL_', '')
                        return (label.lower(), float(score))
                    else:
                        return (result[0], 0.8)  # Fallback
                else:
                    return self._keyword_based_topic(text)
            except Exception as e:
                print(f"⚠️ Warning: Error in topic classification: {e}")
                return self._keyword_based_topic(text)
        else:
            return self._keyword_based_topic(text)
    
    def _keyword_based_topic(self, text: str) -> Tuple[str, float]:
        """Fallback keyword-based topic detection."""
        text_lower = text.lower()
        
        topic_keywords = {
            "business": ["business", "company", "profit", "revenue", "sales", "market", "investment", "finance"],
            "technology": ["technology", "software", "computer", "code", "app", "digital", "internet", "ai", "tech"],
            "health": ["health", "medical", "doctor", "hospital", "medicine", "treatment", "disease", "patient"],
            "education": ["education", "school", "student", "teacher", "learn", "study", "course", "university"],
            "entertainment": ["movie", "film", "music", "entertainment", "fun", "game", "play", "show"],
            "sports": ["sport", "game", "player", "team", "match", "win", "championship", "athlete"],
            "politics": ["politics", "government", "policy", "election", "vote", "president", "political"],
            "science": ["science", "research", "study", "experiment", "scientist", "discovery", "theory"],
            "travel": ["travel", "trip", "vacation", "hotel", "flight", "destination", "visit"],
            "food": ["food", "restaurant", "cooking", "recipe", "meal", "dinner", "lunch", "eat"]
        }
        
        scores = {}
        words = text_lower.split()
        
        for topic, keywords in topic_keywords.items():
            matches = sum(1 for keyword in keywords if keyword in text_lower)
            scores[topic] = matches / max(len(keywords), 1)
        
        if scores and max(scores.values()) > 0:
            best_topic = max(scores, key=scores.get)
            confidence = min(scores[best_topic], 1.0)
            return (best_topic, confidence)
        else:
            return ("general", 0.5)
    
    def classify_conversation(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Classify topics for all turns in a conversation.
        
        Args:
            conversation_df: DataFrame with 'text' column
            
        Returns:
            DataFrame with added 'topic' and 'topic_confidence' columns
        """
        result_df = conversation_df.copy()
        
        topics = []
        confidences = []
        
        for _, row in conversation_df.iterrows():
            text = str(row.get('text', ''))
            topic, confidence = self.classify_topic(text)
            topics.append(topic)
            confidences.append(confidence)
        
        result_df['topic'] = topics
        result_df['topic_confidence'] = confidences
        
        return result_df
    
    def get_topic_distribution(self, conversation_df: pd.DataFrame) -> Dict[str, int]:
        """Get distribution of topics across conversation."""
        if 'topic' not in conversation_df.columns:
            conversation_df = self.classify_conversation(conversation_df)
        
        return conversation_df['topic'].value_counts().to_dict()
    
    def detect_topic_shifts(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect topic shifts between consecutive turns.
        
        Args:
            conversation_df: DataFrame with 'topic' column
            
        Returns:
            DataFrame with 'topic_shift' column indicating shifts
        """
        if 'topic' not in conversation_df.columns:
            conversation_df = self.classify_conversation(conversation_df)
        
        result_df = conversation_df.copy()
        topic_shifts = [False]  # First turn has no shift
        
        for i in range(1, len(conversation_df)):
            prev_topic = conversation_df.iloc[i-1]['topic']
            curr_topic = conversation_df.iloc[i]['topic']
            topic_shifts.append(prev_topic != curr_topic)
        
        result_df['topic_shift'] = topic_shifts
        
        return result_df
    
    def get_topic_introduction_power(self, conversation_df: pd.DataFrame) -> Dict[str, int]:
        """
        Calculate how many topics each speaker introduced.
        
        Args:
            conversation_df: DataFrame with 'topic' and 'speaker' columns
            
        Returns:
            Dict mapping speaker to number of topics introduced
        """
        if 'topic' not in conversation_df.columns:
            conversation_df = self.classify_conversation(conversation_df)
        
        if 'topic_shift' not in conversation_df.columns:
            conversation_df = self.detect_topic_shifts(conversation_df)
        
        topic_introductions = {}
        seen_topics = set()
        
        for _, row in conversation_df.iterrows():
            speaker = row.get('speaker', 'Unknown')
            topic = row.get('topic', 'general')
            is_shift = row.get('topic_shift', False)
            
            if is_shift and topic not in seen_topics:
                topic_introductions[speaker] = topic_introductions.get(speaker, 0) + 1
                seen_topics.add(topic)
        
        return topic_introductions

