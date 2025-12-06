"""
Preprocessing module for conversation analysis.
Handles speaker identification, turn-taking, and conversation structuring.
"""

import re
import pandas as pd
from typing import List, Dict, Tuple
from datetime import datetime, timedelta
import spacy

class ConversationPreprocessor:
    """Preprocesses raw conversation data into structured format."""
    
    def __init__(self):
        try:
            self.nlp = spacy.load("en_core_web_sm")
            self.has_nlp = True
        except OSError:
            print("Warning: spaCy model 'en_core_web_sm' not found.")
            print("Running without advanced NLP features. To install:")
            print("  python -m spacy download en_core_web_sm")
            self.nlp = None
            self.has_nlp = False
        
    def parse_conversation(self, text: str) -> pd.DataFrame:
        """
        Parse conversation text into structured format.
        
        Expected format:
        Speaker1: Hello, how are you?
        Speaker2: I'm good, thanks!
        ...
        """
        lines = text.strip().split('\n')
        conversation_data = []
        
        current_time = datetime.now()
        speaker_pattern = re.compile(r'^(\w+):\s*(.+)$')
        
        for i, line in enumerate(lines):
            match = speaker_pattern.match(line.strip())
            if match:
                speaker, utterance = match.groups()
                
                # Calculate approximate timestamp
                timestamp = current_time + timedelta(seconds=i * 2)  # Assume 2 sec per turn
                
                conversation_data.append({
                    'turn_id': i,
                    'speaker': speaker,
                    'text': utterance,
                    'timestamp': timestamp,
                    'word_count': len(utterance.split()),
                    'char_count': len(utterance)
                })
        
        df = pd.DataFrame(conversation_data)
        
        if not df.empty:
            # Calculate response times
            df['response_time'] = df.groupby('speaker')['timestamp'].diff().dt.total_seconds()
            df['response_time'] = df['response_time'].fillna(0)
            
            # Detect potential interruptions (very short response times)
            df['is_interruption'] = (df['response_time'] < 0.5) & (df['response_time'] > 0)
            
        return df
    
    def detect_interruptions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enhanced interruption detection using linguistic cues."""
        interruptions = []
        
        for i in range(1, len(df)):
            prev_speaker = df.iloc[i-1]['speaker']
            curr_speaker = df.iloc[i]['speaker']
            prev_text = df.iloc[i-1]['text']
            curr_text = df.iloc[i]['text']
            
            # Check if different speaker
            if prev_speaker != curr_speaker:
                # Linguistic interruption cues
                interruption_cues = [
                    'but', 'wait', 'actually', 'no', 'yes but',
                    'however', 'let me', 'hold on'
                ]
                
                # Check if current utterance starts with interruption cue
                starts_with_cue = any(curr_text.lower().startswith(cue) 
                                    for cue in interruption_cues)
                
                # Check if previous utterance seems incomplete
                prev_incomplete = not prev_text.strip().endswith(('.', '!', '?'))
                
                is_interruption = starts_with_cue or prev_incomplete
                
                interruptions.append({
                    'turn_id': i,
                    'interrupted_speaker': prev_speaker,
                    'interrupting_speaker': curr_speaker,
                    'is_interruption': is_interruption,
                    'interruption_type': 'linguistic' if starts_with_cue else 'temporal'
                })
        
        # Create DataFrame with proper columns even if empty
        if interruptions:
            interruption_df = pd.DataFrame(interruptions)
        else:
            # Create empty DataFrame with expected columns
            interruption_df = pd.DataFrame(columns=[
                'turn_id', 'interrupted_speaker', 'interrupting_speaker', 
                'is_interruption', 'interruption_type'
            ])
        
        return interruption_df
    
    def extract_topics(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract topic keywords for each turn."""
        if not self.has_nlp:
            # Fallback: simple keyword extraction without spaCy
            topics = []
            for _, row in df.iterrows():
                words = row['text'].lower().split()
                # Simple keyword extraction (words longer than 3 chars)
                keywords = [w for w in words if len(w) > 3][:5]
                topics.append({
                    'turn_id': row['turn_id'],
                    'keywords': keywords,
                    'entities': [],
                    'topic_diversity': len(set(keywords))
                })
            return pd.DataFrame(topics)
        
        topics = []
        
        for _, row in df.iterrows():
            doc = self.nlp(row['text'])
            
            # Extract nouns and key phrases
            keywords = [token.lemma_.lower() for token in doc 
                       if token.pos_ in ['NOUN', 'PROPN'] and not token.is_stop]
            
            # Extract named entities
            entities = [ent.text for ent in doc.ents]
            
            topics.append({
                'turn_id': row['turn_id'],
                'keywords': keywords[:5],  # Top 5 keywords
                'entities': entities,
                'topic_diversity': len(set(keywords))
            })
        
        return pd.DataFrame(topics)

