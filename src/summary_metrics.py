"""
Summary metrics calculation module.
Calculates high-level conversation statistics and health scores.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple
from collections import Counter, defaultdict

class SummaryMetricsCalculator:
    """Calculate summary metrics for conversations."""
    
    def __init__(self):
        self.metrics = {}
    
    def calculate_all_metrics(self, 
                              conversation_df: pd.DataFrame,
                              power_scores: Dict,
                              emotion_df: pd.DataFrame,
                              complexity_df: pd.DataFrame) -> Dict:
        """Calculate all summary metrics."""
        metrics = {}
        
        # Basic statistics
        metrics['total_turns'] = len(conversation_df)
        metrics['total_speakers'] = len(conversation_df['speaker'].unique())
        metrics['total_words'] = conversation_df['word_count'].sum()
        metrics['avg_words_per_turn'] = conversation_df['word_count'].mean()
        
        # Speaking time per speaker
        metrics['speaking_time'] = self._calculate_speaking_time(conversation_df)
        
        # Participation balance
        metrics['participation_balance'] = self._calculate_participation_balance(conversation_df)
        
        # Conversation health score
        metrics['health_score'] = self._calculate_health_score(
            conversation_df, power_scores, emotion_df, complexity_df
        )
        
        # Average emotion per speaker
        metrics['avg_emotion_per_speaker'] = self._calculate_avg_emotion_per_speaker(
            conversation_df, emotion_df
        )
        
        # Important words
        metrics['important_words'] = self._extract_important_words(conversation_df)
        
        # Average metrics
        metrics['avg_power'] = np.mean([s['overall_power'] for s in power_scores.values()])
        metrics['avg_emotion_intensity'] = emotion_df['emotion_intensity'].mean()
        metrics['avg_cognitive_load'] = complexity_df['cognitive_load'].mean()
        
        self.metrics = metrics
        return metrics
    
    def _calculate_speaking_time(self, conversation_df: pd.DataFrame) -> Dict[str, float]:
        """Calculate total speaking time per speaker (in seconds)."""
        speaking_time = {}
        
        for speaker in conversation_df['speaker'].unique():
            speaker_turns = conversation_df[conversation_df['speaker'] == speaker]
            # Estimate speaking time: ~150 words per minute = 2.5 words per second
            total_words = speaker_turns['word_count'].sum()
            estimated_seconds = total_words / 2.5
            speaking_time[speaker] = {
                'seconds': estimated_seconds,
                'minutes': estimated_seconds / 60,
                'percentage': (estimated_seconds / (conversation_df['word_count'].sum() / 2.5)) * 100
            }
        
        return speaking_time
    
    def _calculate_participation_balance(self, conversation_df: pd.DataFrame) -> float:
        """
        Calculate participation balance score (0-1).
        Higher score = more balanced participation.
        """
        speaker_counts = conversation_df['speaker'].value_counts()
        if len(speaker_counts) < 2:
            return 1.0
        
        # Calculate coefficient of variation (lower = more balanced)
        mean_count = speaker_counts.mean()
        std_count = speaker_counts.std()
        
        if mean_count == 0:
            return 0.0
        
        cv = std_count / mean_count
        
        # Convert to balance score (0-1, where 1 = perfectly balanced)
        balance_score = 1 / (1 + cv)
        
        return balance_score
    
    def _calculate_health_score(self,
                                conversation_df: pd.DataFrame,
                                power_scores: Dict,
                                emotion_df: pd.DataFrame,
                                complexity_df: pd.DataFrame) -> float:
        """
        Calculate overall conversation health score (0-1).
        Combines multiple factors:
        - Participation balance
        - Positive emotions
        - Low cognitive load
        - Power distribution
        """
        factors = []
        
        # 1. Participation balance (weight: 0.25)
        participation_balance = self._calculate_participation_balance(conversation_df)
        factors.append(('participation', participation_balance, 0.25))
        
        # 2. Positive emotion ratio (weight: 0.30)
        positive_emotions = ['joy', 'surprise']
        emotion_counts = emotion_df['dominant_emotion'].value_counts()
        total_emotions = len(emotion_df)
        positive_count = sum(emotion_counts.get(emotion, 0) for emotion in positive_emotions)
        positive_ratio = positive_count / max(total_emotions, 1)
        factors.append(('positive_emotions', positive_ratio, 0.30))
        
        # 3. Cognitive load (weight: 0.20, inverse - lower is better)
        avg_cognitive_load = complexity_df['cognitive_load'].mean()
        cognitive_score = 1 - min(avg_cognitive_load, 1)  # Normalize to 0-1
        factors.append(('cognitive_load', cognitive_score, 0.20))
        
        # 4. Power distribution balance (weight: 0.25)
        if power_scores:
            power_values = [s['overall_power'] for s in power_scores.values()]
            power_std = np.std(power_values)
            power_mean = np.mean(power_values)
            if power_mean > 0:
                power_cv = power_std / power_mean
                power_balance = 1 / (1 + power_cv)
            else:
                power_balance = 0.5
            factors.append(('power_balance', power_balance, 0.25))
        else:
            factors.append(('power_balance', 0.5, 0.25))
        
        # Calculate weighted average
        health_score = sum(weight * score for _, score, weight in factors)
        
        return health_score
    
    def _calculate_avg_emotion_per_speaker(self,
                                          conversation_df: pd.DataFrame,
                                          emotion_df: pd.DataFrame) -> Dict[str, Dict]:
        """Calculate average emotion statistics per speaker."""
        speaker_emotions = {}
        
        # Merge conversation and emotion data
        merged_df = conversation_df.merge(emotion_df, on='turn_id', how='left')
        
        for speaker in conversation_df['speaker'].unique():
            speaker_data = merged_df[merged_df['speaker'] == speaker]
            
            # Dominant emotion distribution
            emotion_counts = speaker_data['dominant_emotion'].value_counts()
            
            # Average emotion intensity
            avg_intensity = speaker_data['emotion_intensity'].mean()
            
            speaker_emotions[speaker] = {
                'dominant_emotion': emotion_counts.index[0] if len(emotion_counts) > 0 else 'neutral',
                'emotion_distribution': emotion_counts.to_dict(),
                'avg_intensity': avg_intensity,
                'positive_ratio': sum(emotion_counts.get(e, 0) for e in ['joy', 'surprise']) / max(len(speaker_data), 1),
                'negative_ratio': sum(emotion_counts.get(e, 0) for e in ['sadness', 'anger', 'fear']) / max(len(speaker_data), 1)
            }
        
        return speaker_emotions
    
    def _extract_important_words(self, conversation_df: pd.DataFrame, top_n: int = 20) -> Dict[str, List[Tuple[str, int]]]:
        """
        Extract important words per speaker.
        Returns: Dictionary with speaker -> list of (word, count) tuples
        """
        important_words = {}
        
        # Simple stop words list (can be enhanced with NLTK)
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
            'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
            'should', 'could', 'may', 'might', 'must', 'can', 'this', 'that',
            'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they',
            'me', 'him', 'her', 'us', 'them', 'my', 'your', 'his', 'her', 'its',
            'our', 'their', 'what', 'which', 'who', 'whom', 'whose', 'where',
            'when', 'why', 'how', 'all', 'each', 'every', 'both', 'few', 'more',
            'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own',
            'same', 'so', 'than', 'too', 'very', 'just', 'now'
        }
        
        for speaker in conversation_df['speaker'].unique():
            speaker_turns = conversation_df[conversation_df['speaker'] == speaker]
            all_text = ' '.join(speaker_turns['text'].tolist()).lower()
            
            # Extract words (simple tokenization)
            words = [w.strip('.,!?;:()[]{}"\'-') for w in all_text.split()]
            
            # Filter out stop words and short words
            important = [w for w in words if len(w) > 3 and w not in stop_words]
            
            # Count word frequency
            word_counts = Counter(important)
            
            # Get top N words
            top_words = word_counts.most_common(top_n)
            
            important_words[speaker] = top_words
        
        # Overall important words
        all_text = ' '.join(conversation_df['text'].tolist()).lower()
        all_words = [w.strip('.,!?;:()[]{}"\'-') for w in all_text.split()]
        all_important = [w for w in all_words if len(w) > 3 and w not in stop_words]
        all_word_counts = Counter(all_important)
        important_words['Overall'] = all_word_counts.most_common(top_n)
        
        return important_words

