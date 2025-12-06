"""
Emotional Contagion Analysis Module.
Tracks how emotions spread between speakers in conversations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from transformers import pipeline
import torch

class EmotionContagionAnalyzer:
    """Analyzes emotional contagion in conversations."""
    
    def __init__(self, model_name: str = "j-hartmann/emotion-english-distilroberta-base"):
        """Initialize emotion detection model."""
        try:
            self.device = 0 if torch.cuda.is_available() else -1
            self.emotion_classifier = pipeline(
                "text-classification",
                model=model_name,
                device=self.device
            )
            self.has_model = True
        except Exception as e:
            print(f"Warning: Could not load emotion detection model: {e}")
            print("Running with fallback emotion detection.")
            print("To fix: pip install tf-keras")
            self.emotion_classifier = None
            self.has_model = False
        self.emotion_labels = ['joy', 'sadness', 'anger', 'fear', 'surprise', 'disgust', 'neutral']
    
    def detect_emotions(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """Detect emotions for each turn in conversation."""
        emotions = []
        
        if not self.has_model:
            # Fallback: simple emotion detection based on keywords
            positive_words = ['great', 'good', 'excellent', 'happy', 'wonderful', 'thanks', 'thank']
            negative_words = ['bad', 'terrible', 'worried', 'concern', 'problem', 'issue', 'sorry']
            anger_words = ['angry', 'frustrated', 'annoyed', 'mad']
            fear_words = ['worried', 'concerned', 'afraid', 'scared']
            
            for _, row in conversation_df.iterrows():
                text = row['text'].lower()
                
                # Simple emotion detection
                emotion_scores = {
                    'joy': sum(1 for word in positive_words if word in text) / max(len(text.split()), 1),
                    'sadness': sum(1 for word in negative_words if word in text) / max(len(text.split()), 1),
                    'anger': sum(1 for word in anger_words if word in text) / max(len(text.split()), 1),
                    'fear': sum(1 for word in fear_words if word in text) / max(len(text.split()), 1),
                    'neutral': 0.5
                }
                
                # Normalize scores
                total = sum(emotion_scores.values())
                if total > 0:
                    emotion_scores = {k: v/total for k, v in emotion_scores.items()}
                else:
                    emotion_scores['neutral'] = 1.0
                
                dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
                
                emotions.append({
                    'turn_id': row['turn_id'],
                    'speaker': row['speaker'],
                    'dominant_emotion': dominant_emotion,
                    'emotion_scores': emotion_scores,
                    'emotion_intensity': emotion_scores[dominant_emotion]
                })
        else:
            for _, row in conversation_df.iterrows():
                text = row['text']
                
                # Get emotion prediction
                result = self.emotion_classifier(text, return_all_scores=True)[0]
                
                # Extract emotion scores
                emotion_scores = {item['label'].lower(): item['score'] 
                                for item in result}
                
                # Get dominant emotion
                dominant_emotion = max(emotion_scores.items(), key=lambda x: x[1])[0]
                
                emotions.append({
                    'turn_id': row['turn_id'],
                    'speaker': row['speaker'],
                    'dominant_emotion': dominant_emotion,
                    'emotion_scores': emotion_scores,
                    'emotion_intensity': emotion_scores[dominant_emotion]
                })
        
        emotion_df = pd.DataFrame(emotions)
        return emotion_df
    
    def calculate_contagion_matrix(self, conversation_df: pd.DataFrame, 
                                   emotion_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate emotional contagion matrix.
        Shows how emotions flow from one speaker to another.
        """
        speakers = conversation_df['speaker'].unique()
        contagion_matrix = pd.DataFrame(
            0, index=speakers, columns=speakers
        )
        
        for i in range(1, len(conversation_df)):
            prev_turn = conversation_df.iloc[i-1]
            curr_turn = conversation_df.iloc[i]
            
            prev_speaker = prev_turn['speaker']
            curr_speaker = curr_turn['speaker']
            
            if prev_speaker != curr_speaker:
                prev_emotion = emotion_df.iloc[i-1]['dominant_emotion']
                curr_emotion = emotion_df.iloc[i]['dominant_emotion']
                
                # If emotions match or are similar, count as contagion
                if prev_emotion == curr_emotion:
                    contagion_matrix.loc[prev_speaker, curr_speaker] += 1
                elif self._are_emotions_similar(prev_emotion, curr_emotion):
                    contagion_matrix.loc[prev_speaker, curr_speaker] += 0.5
        
        return contagion_matrix
    
    def _are_emotions_similar(self, emotion1: str, emotion2: str) -> bool:
        """Check if two emotions are similar."""
        positive_emotions = ['joy', 'surprise']
        negative_emotions = ['sadness', 'anger', 'fear', 'disgust']
        
        if emotion1 in positive_emotions and emotion2 in positive_emotions:
            return True
        if emotion1 in negative_emotions and emotion2 in negative_emotions:
            return True
        return False
    
    def calculate_contagion_scores(self, contagion_matrix: pd.DataFrame) -> Dict[str, float]:
        """Calculate emotional influence scores for each speaker."""
        scores = {}
        
        for speaker in contagion_matrix.index:
            # Outgoing influence (how much this speaker influences others)
            outgoing = contagion_matrix.loc[speaker].sum()
            
            # Incoming influence (how much others influence this speaker)
            incoming = contagion_matrix[speaker].sum()
            
            # Net influence (outgoing - incoming)
            net_influence = outgoing - incoming
            
            scores[speaker] = {
                'outgoing_influence': outgoing,
                'incoming_influence': incoming,
                'net_influence': net_influence,
                'total_influence': outgoing + incoming
            }
        
        return scores
    
    def track_emotion_trajectory(self, emotion_df: pd.DataFrame) -> pd.DataFrame:
        """Track how emotions evolve over time."""
        trajectory = []
        
        for i in range(len(emotion_df)):
            row = emotion_df.iloc[i]
            
            # Calculate emotion shift from previous turn
            if i > 0:
                prev_emotion = emotion_df.iloc[i-1]['dominant_emotion']
                emotion_shift = 1 if row['dominant_emotion'] != prev_emotion else 0
            else:
                emotion_shift = 0
            
            trajectory.append({
                'turn_id': row['turn_id'],
                'speaker': row['speaker'],
                'emotion': row['dominant_emotion'],
                'intensity': row['emotion_intensity'],
                'emotion_shift': emotion_shift,
                'cumulative_shifts': emotion_shift
            })
        
        trajectory_df = pd.DataFrame(trajectory)
        trajectory_df['cumulative_shifts'] = trajectory_df['emotion_shift'].cumsum()
        
        return trajectory_df
    
    def detect_emotional_cascades(self, emotion_df: pd.DataFrame, 
                                  threshold: float = 0.7) -> List[Dict]:
        """
        Detect emotional cascades - moments when emotions spread rapidly.
        """
        cascades = []
        current_cascade = None
        
        for i in range(1, len(emotion_df)):
            prev_emotion = emotion_df.iloc[i-1]['dominant_emotion']
            curr_emotion = emotion_df.iloc[i]['dominant_emotion']
            prev_intensity = emotion_df.iloc[i-1]['emotion_intensity']
            curr_intensity = emotion_df.iloc[i]['emotion_intensity']
            
            # Detect cascade: same emotion, high intensity, spreading
            if (prev_emotion == curr_emotion and 
                prev_intensity >= threshold and 
                curr_intensity >= threshold):
                
                if current_cascade is None:
                    current_cascade = {
                        'start_turn': i-1,
                        'emotion': curr_emotion,
                        'participants': [emotion_df.iloc[i-1]['speaker']],
                        'intensity': [prev_intensity]
                    }
                
                current_cascade['participants'].append(emotion_df.iloc[i]['speaker'])
                current_cascade['intensity'].append(curr_intensity)
            else:
                if current_cascade and len(current_cascade['participants']) >= 2:
                    current_cascade['end_turn'] = i-1
                    current_cascade['duration'] = len(current_cascade['participants'])
                    current_cascade['avg_intensity'] = np.mean(current_cascade['intensity'])
                    cascades.append(current_cascade)
                current_cascade = None
        
        return cascades

