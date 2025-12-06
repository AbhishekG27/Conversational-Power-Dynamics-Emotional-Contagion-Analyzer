"""
Text Summarization Module using BART/T5 models.
"""

import pandas as pd
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

class ConversationSummarizer:
    """Summarize conversations using transformer models."""
    
    def __init__(self, model_name: str = "facebook/bart-large-cnn", use_device: Optional[str] = None):
        """
        Initialize summarizer.
        
        Args:
            model_name: Hugging Face model name (default: facebook/bart-large-cnn)
            use_device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.has_model = False
        self.summarizer = None
        self.device = use_device
        self.max_input_length = 1024  # Typical max for BART/T5
        
        if HAS_TRANSFORMERS:
            self._load_model()
        else:
            print("⚠️ Warning: transformers library not found. Install with: pip install transformers torch")
    
    def _load_model(self):
        """Load the summarization model."""
        try:
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            try:
                self.summarizer = pipeline(
                    "summarization",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1
                )
                self.has_model = True
                print(f"✅ Loaded summarizer: {self.model_name}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {self.model_name} as summarization pipeline: {e}")
                print("   Falling back to extractive summarization.")
                self.has_model = False
                
        except Exception as e:
            print(f"⚠️ Warning: Error loading summarizer: {e}")
            self.has_model = False
    
    def summarize(self, text: str, max_length: int = 130, min_length: int = 30) -> str:
        """
        Summarize a single text.
        
        Args:
            text: Input text to summarize
            max_length: Maximum length of summary
            min_length: Minimum length of summary
            
        Returns:
            Summarized text
        """
        if not text or len(text.strip()) < 50:
            return text  # Too short to summarize
        
        # Truncate if too long
        if len(text) > self.max_input_length:
            text = text[:self.max_input_length]
        
        if self.has_model and self.summarizer:
            try:
                result = self.summarizer(
                    text,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False
                )
                
                if isinstance(result, list) and len(result) > 0:
                    summary = result[0].get('summary_text', text)
                    return summary
                elif isinstance(result, str):
                    return result
                else:
                    return self._extractive_summary(text, max_sentences=3)
            except Exception as e:
                print(f"⚠️ Warning: Error in summarization: {e}")
                return self._extractive_summary(text, max_sentences=3)
        else:
            return self._extractive_summary(text, max_sentences=3)
    
    def _extractive_summary(self, text: str, max_sentences: int = 3) -> str:
        """Fallback extractive summarization (takes first few sentences)."""
        import re
        
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        # Take first few sentences
        summary_sentences = sentences[:max_sentences]
        summary = '. '.join(summary_sentences)
        
        if summary and not summary.endswith(('.', '!', '?')):
            summary += '.'
        
        return summary
    
    def summarize_conversation(self, conversation_df: pd.DataFrame, max_length: int = 200) -> str:
        """
        Summarize entire conversation.
        
        Args:
            conversation_df: DataFrame with conversation turns
            max_length: Maximum length of summary
            
        Returns:
            Summarized conversation
        """
        # Combine all text
        all_text = ' '.join(conversation_df['text'].astype(str).tolist())
        
        # Summarize
        summary = self.summarize(all_text, max_length=max_length, min_length=50)
        
        return summary
    
    def summarize_by_speaker(self, conversation_df: pd.DataFrame, max_length: int = 100) -> Dict[str, str]:
        """
        Summarize what each speaker said.
        
        Args:
            conversation_df: DataFrame with 'speaker' and 'text' columns
            max_length: Maximum length per speaker summary
            
        Returns:
            Dict mapping speaker to their summary
        """
        speaker_summaries = {}
        
        for speaker in conversation_df['speaker'].unique():
            speaker_texts = conversation_df[conversation_df['speaker'] == speaker]['text'].tolist()
            combined_text = ' '.join([str(t) for t in speaker_texts])
            
            if len(combined_text) > 100:
                summary = self.summarize(combined_text, max_length=max_length, min_length=30)
            else:
                summary = combined_text  # Too short to summarize
            
            speaker_summaries[speaker] = summary
        
        return speaker_summaries
    
    def summarize_by_topic(self, conversation_df: pd.DataFrame, topic_column: str = 'topic', 
                          max_length: int = 100) -> Dict[str, str]:
        """
        Summarize each topic discussed.
        
        Args:
            conversation_df: DataFrame with topic_column
            topic_column: Name of topic column
            max_length: Maximum length per topic summary
            
        Returns:
            Dict mapping topic to summary
        """
        if topic_column not in conversation_df.columns:
            return {}
        
        topic_summaries = {}
        
        for topic in conversation_df[topic_column].unique():
            topic_texts = conversation_df[conversation_df[topic_column] == topic]['text'].tolist()
            combined_text = ' '.join([str(t) for t in topic_texts])
            
            if len(combined_text) > 100:
                summary = self.summarize(combined_text, max_length=max_length, min_length=30)
            else:
                summary = combined_text
            
            topic_summaries[topic] = summary
        
        return topic_summaries
    
    def get_key_points(self, conversation_df: pd.DataFrame, num_points: int = 5) -> List[str]:
        """
        Extract key points from conversation (as short summaries).
        
        Args:
            conversation_df: DataFrame with conversation turns
            num_points: Number of key points to extract
            
        Returns:
            List of key point summaries
        """
        # Split conversation into chunks
        chunk_size = max(1, len(conversation_df) // num_points)
        key_points = []
        
        for i in range(0, len(conversation_df), chunk_size):
            chunk = conversation_df.iloc[i:i+chunk_size]
            chunk_text = ' '.join(chunk['text'].astype(str).tolist())
            
            if len(chunk_text) > 100:
                point = self.summarize(chunk_text, max_length=80, min_length=20)
            else:
                point = chunk_text
            
            if point and point not in key_points:
                key_points.append(point)
            
            if len(key_points) >= num_points:
                break
        
        return key_points[:num_points]
    
    def progressive_summaries(self, conversation_df: pd.DataFrame, interval: int = 5) -> Dict[int, str]:
        """
        Generate progressive summaries at intervals.
        
        Args:
            conversation_df: DataFrame with conversation turns
            interval: Number of turns between summaries
            
        Returns:
            Dict mapping turn number to summary at that point
        """
        progressive = {}
        
        for i in range(interval, len(conversation_df) + 1, interval):
            chunk = conversation_df.iloc[:i]
            summary = self.summarize_conversation(chunk, max_length=150)
            progressive[i] = summary
        
        # Always include final summary
        if len(conversation_df) not in progressive:
            final_summary = self.summarize_conversation(conversation_df, max_length=200)
            progressive[len(conversation_df)] = final_summary
        
        return progressive

