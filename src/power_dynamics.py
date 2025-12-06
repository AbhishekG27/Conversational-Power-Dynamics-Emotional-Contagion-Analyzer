"""
Power Dynamics Analysis Module.
Calculates power scores based on interruptions, topic control, and response patterns.
"""

import pandas as pd
import numpy as np
from typing import Dict, List
from collections import defaultdict

class PowerDynamicsAnalyzer:
    """Analyzes power dynamics in conversations."""
    
    def __init__(self):
        self.power_metrics = {}
    
    def calculate_power_scores(self, conversation_df: pd.DataFrame, 
                              interruption_df: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate comprehensive power scores for each speaker.
        
        Metrics:
        - Interruption frequency (who interrupts most)
        - Topic introduction (who starts new topics)
        - Response dominance (who gets responded to most)
        - Turn length (who speaks longest)
        - Response time (who responds fastest)
        """
        speakers = conversation_df['speaker'].unique()
        power_scores = {}
        
        for speaker in speakers:
            speaker_data = conversation_df[conversation_df['speaker'] == speaker]
            
            # 1. Interruption Power (who interrupts others)
            # Check if interruption_df is empty or missing columns
            if not interruption_df.empty and 'interrupting_speaker' in interruption_df.columns:
                interruptions_by = interruption_df[
                    interruption_df['interrupting_speaker'] == speaker
                ]
                interruption_power = len(interruptions_by) / max(len(interruption_df), 1)
            else:
                interruption_power = 0.0
            
            # 2. Topic Introduction Power
            # First turn of each speaker is topic introduction
            first_turns = conversation_df.groupby('speaker').first()
            topic_intro_power = 1.0 if speaker in first_turns.index else 0.0
            
            # Count unique topics introduced
            topic_shifts = self._detect_topic_shifts(conversation_df)
            topic_intro_count = sum(1 for shift in topic_shifts 
                                   if shift['new_speaker'] == speaker)
            topic_intro_power = topic_intro_count / max(len(topic_shifts), 1)
            
            # 3. Response Dominance (how many times others respond to this speaker)
            response_dominance = self._calculate_response_dominance(
                conversation_df, speaker
            )
            
            # 4. Turn Length Power (average speaking length)
            avg_turn_length = speaker_data['word_count'].mean()
            max_avg_length = conversation_df.groupby('speaker')['word_count'].mean().max()
            turn_length_power = avg_turn_length / max(max_avg_length, 1)
            
            # 5. Response Speed (faster responses = more engaged/dominant)
            response_times = speaker_data['response_time'].dropna()
            if len(response_times) > 0:
                avg_response_time = response_times.mean()
                # Lower response time = higher power (inverse relationship)
                min_response_time = conversation_df['response_time'].dropna().min()
                max_response_time = conversation_df['response_time'].dropna().max()
                if max_response_time > min_response_time:
                    response_speed_power = 1 - ((avg_response_time - min_response_time) / 
                                              (max_response_time - min_response_time))
                else:
                    response_speed_power = 0.5
            else:
                response_speed_power = 0.5
            
            # Weighted combination of all metrics
            power_score = (
                0.30 * interruption_power +
                0.25 * topic_intro_power +
                0.20 * response_dominance +
                0.15 * turn_length_power +
                0.10 * response_speed_power
            )
            
            power_scores[speaker] = {
                'overall_power': power_score,
                'interruption_power': interruption_power,
                'topic_intro_power': topic_intro_power,
                'response_dominance': response_dominance,
                'turn_length_power': turn_length_power,
                'response_speed_power': response_speed_power
            }
        
        # Normalize scores to 0-1 range
        max_power = max([s['overall_power'] for s in power_scores.values()], default=1)
        if max_power > 0:
            for speaker in power_scores:
                power_scores[speaker]['overall_power'] /= max_power
        
        return power_scores
    
    def _detect_topic_shifts(self, df: pd.DataFrame) -> List[Dict]:
        """Detect when topics shift in conversation."""
        topic_shifts = []
        
        for i in range(1, len(df)):
            prev_speaker = df.iloc[i-1]['speaker']
            curr_speaker = df.iloc[i]['speaker']
            
            # Topic shift indicators
            if prev_speaker != curr_speaker:
                # Check for topic shift keywords
                shift_keywords = ['anyway', 'moving on', 'let\'s talk', 
                                 'another thing', 'by the way', 'speaking of']
                curr_text = df.iloc[i]['text'].lower()
                
                if any(keyword in curr_text for keyword in shift_keywords):
                    topic_shifts.append({
                        'turn_id': i,
                        'prev_speaker': prev_speaker,
                        'new_speaker': curr_speaker,
                        'shift_type': 'explicit'
                    })
        
        return topic_shifts
    
    def _calculate_response_dominance(self, df: pd.DataFrame, speaker: str) -> float:
        """Calculate how often others respond to this speaker."""
        responses_to_speaker = 0
        total_responses = 0
        
        for i in range(1, len(df)):
            prev_speaker = df.iloc[i-1]['speaker']
            curr_speaker = df.iloc[i]['speaker']
            
            if prev_speaker != curr_speaker:  # Different speaker = response
                total_responses += 1
                if prev_speaker == speaker:
                    responses_to_speaker += 1
        
        return responses_to_speaker / max(total_responses, 1)
    
    def calculate_power_over_time(self, conversation_df: pd.DataFrame, 
                                  window_size: int = 5) -> pd.DataFrame:
        """Calculate power dynamics over time using sliding window."""
        power_over_time = []
        
        for i in range(0, len(conversation_df), window_size):
            window_df = conversation_df.iloc[i:i+window_size]
            if len(window_df) == 0:
                continue
            
            # Simple power metric: word count per speaker in window
            speaker_counts = window_df.groupby('speaker')['word_count'].sum()
            total_words = speaker_counts.sum()
            
            for speaker, word_count in speaker_counts.items():
                power_over_time.append({
                    'window_start': i,
                    'speaker': speaker,
                    'power': word_count / max(total_words, 1),
                    'timestamp': window_df.iloc[0]['timestamp']
                })
        
        return pd.DataFrame(power_over_time)

