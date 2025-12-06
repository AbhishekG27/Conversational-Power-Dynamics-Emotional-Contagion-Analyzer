"""
Question-Answer Detection Module using BERT/RoBERTa models.
"""

import pandas as pd
import re
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from transformers import pipeline, AutoTokenizer, AutoModelForQuestionAnswering
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

class QADetector:
    """Detect questions and answers in conversations."""
    
    def __init__(self, model_name: str = "distilbert-base-cased-distilled-squad", 
                 use_device: Optional[str] = None):
        """
        Initialize QA detector.
        
        Args:
            model_name: Hugging Face QA model name
            use_device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.has_model = False
        self.qa_pipeline = None
        self.device = use_device
        
        # Question detection patterns
        self.question_patterns = [
            r'^[^.!?]*\?',  # Ends with question mark
            r'\b(what|when|where|who|why|how|which|whose|whom)\b.*\?',
            r'\b(is|are|was|were|do|does|did|can|could|will|would|should|may|might)\b.*\?',
            r'\b(what|which|whose)\s+\w+',  # Question words without ?
        ]
        
        if HAS_TRANSFORMERS:
            self._load_model()
        else:
            print("⚠️ Warning: transformers library not found. Install with: pip install transformers torch")
    
    def _load_model(self):
        """Load the QA model."""
        try:
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            try:
                self.qa_pipeline = pipeline(
                    "question-answering",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1
                )
                self.has_model = True
                print(f"✅ Loaded QA detector: {self.model_name}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {self.model_name} as QA pipeline: {e}")
                print("   Using rule-based question detection only.")
                self.has_model = False
                
        except Exception as e:
            print(f"⚠️ Warning: Error loading QA detector: {e}")
            self.has_model = False
    
    def is_question(self, text: str) -> bool:
        """
        Check if a text is a question.
        
        Args:
            text: Input text to check
            
        Returns:
            True if text is a question
        """
        if not text or len(text.strip()) < 2:
            return False
        
        text = text.strip()
        
        # Check if ends with question mark
        if text.endswith('?'):
            return True
        
        # Check question patterns
        text_lower = text.lower()
        for pattern in self.question_patterns:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        
        # Check for question words at start
        question_words = ['what', 'when', 'where', 'who', 'why', 'how', 'which', 'whose', 'whom']
        first_word = text_lower.split()[0] if text_lower.split() else ""
        if first_word in question_words:
            return True
        
        return False
    
    def detect_questions(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Detect questions in conversation turns.
        
        Args:
            conversation_df: DataFrame with 'text' column
            
        Returns:
            DataFrame with 'is_question' column added
        """
        result_df = conversation_df.copy()
        result_df['is_question'] = result_df['text'].apply(self.is_question)
        
        return result_df
    
    def find_answer(self, question: str, context: str) -> Optional[Dict[str, any]]:
        """
        Find answer to question in context using QA model.
        
        Args:
            question: Question text
            context: Context text where answer might be
            
        Returns:
            Dict with 'answer' and 'score' or None
        """
        if not self.has_model or not self.qa_pipeline:
            return None
        
        try:
            result = self.qa_pipeline(question=question, context=context)
            return result
        except Exception as e:
            print(f"⚠️ Warning: Error finding answer: {e}")
            return None
    
    def extract_qa_pairs(self, conversation_df: pd.DataFrame, 
                        window_size: int = 3) -> List[Dict[str, any]]:
        """
        Extract question-answer pairs from conversation.
        
        Args:
            conversation_df: DataFrame with conversation turns
            window_size: Number of turns after question to search for answer
            
        Returns:
            List of QA pair dictionaries
        """
        qa_pairs = []
        
        # Detect questions first
        if 'is_question' not in conversation_df.columns:
            conversation_df = self.detect_questions(conversation_df)
        
        for i, row in conversation_df.iterrows():
            if row['is_question']:
                question_text = str(row['text'])
                question_speaker = row.get('speaker', 'Unknown')
                question_turn = row.get('turn_id', i)
                
                # Look for answer in next few turns
                answer_found = False
                for j in range(i + 1, min(i + 1 + window_size, len(conversation_df))):
                    answer_row = conversation_df.iloc[j]
                    answer_text = str(answer_row['text'])
                    answer_speaker = answer_row.get('speaker', 'Unknown')
                    
                    # If same speaker, likely not an answer
                    if answer_speaker == question_speaker:
                        continue
                    
                    # Use QA model if available
                    if self.has_model:
                        context = ' '.join(
                            conversation_df.iloc[max(0, i-2):j+1]['text'].astype(str).tolist()
                        )
                        qa_result = self.find_answer(question_text, context)
                        
                        if qa_result and qa_result.get('score', 0) > 0.3:
                            qa_pairs.append({
                                'question': question_text,
                                'answer': qa_result.get('answer', answer_text),
                                'question_speaker': question_speaker,
                                'answer_speaker': answer_speaker,
                                'question_turn': question_turn,
                                'answer_turn': answer_row.get('turn_id', j),
                                'confidence': qa_result.get('score', 0.5),
                                'answer_text_full': answer_text
                            })
                            answer_found = True
                            break
                    else:
                        # Rule-based: next turn from different speaker
                        qa_pairs.append({
                            'question': question_text,
                            'answer': answer_text,
                            'question_speaker': question_speaker,
                            'answer_speaker': answer_speaker,
                            'question_turn': question_turn,
                            'answer_turn': answer_row.get('turn_id', j),
                            'confidence': 0.6,  # Default confidence
                            'answer_text_full': answer_text
                        })
                        answer_found = True
                        break
                
                # If no answer found in window, mark as unanswered
                if not answer_found:
                    qa_pairs.append({
                        'question': question_text,
                        'answer': None,
                        'question_speaker': question_speaker,
                        'answer_speaker': None,
                        'question_turn': question_turn,
                        'answer_turn': None,
                        'confidence': 0.0,
                        'answer_text_full': None
                    })
        
        return qa_pairs
    
    def analyze_qa_patterns(self, conversation_df: pd.DataFrame) -> Dict[str, any]:
        """
        Analyze question-answer patterns in conversation.
        
        Args:
            conversation_df: DataFrame with conversation turns
            
        Returns:
            Dict with QA statistics
        """
        if 'is_question' not in conversation_df.columns:
            conversation_df = self.detect_questions(conversation_df)
        
        total_turns = len(conversation_df)
        total_questions = conversation_df['is_question'].sum()
        question_rate = total_questions / total_turns if total_turns > 0 else 0
        
        # Questions per speaker
        questions_per_speaker = conversation_df[conversation_df['is_question']].groupby('speaker').size().to_dict()
        
        # Answers per speaker (approximation: non-question turns after questions)
        answers_per_speaker = {}
        last_was_question = False
        
        for _, row in conversation_df.iterrows():
            speaker = row.get('speaker', 'Unknown')
            is_q = row.get('is_question', False)
            
            if last_was_question and not is_q:
                answers_per_speaker[speaker] = answers_per_speaker.get(speaker, 0) + 1
            
            last_was_question = is_q
        
        # Extract QA pairs
        qa_pairs = self.extract_qa_pairs(conversation_df)
        answered_questions = sum(1 for pair in qa_pairs if pair['answer'] is not None)
        unanswered_questions = len(qa_pairs) - answered_questions
        
        return {
            'total_questions': int(total_questions),
            'total_answers': len(qa_pairs),
            'question_rate': float(question_rate),
            'answered_questions': answered_questions,
            'unanswered_questions': unanswered_questions,
            'questions_per_speaker': questions_per_speaker,
            'answers_per_speaker': answers_per_speaker,
            'qa_pairs': qa_pairs[:10]  # Limit to first 10 for display
        }
    
    def get_qa_network(self, conversation_df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Build network of who asks questions to whom.
        
        Args:
            conversation_df: DataFrame with conversation turns
            
        Returns:
            Dict mapping question_speaker to list of answer_speakers
        """
        qa_pairs = self.extract_qa_pairs(conversation_df)
        
        network = {}
        
        for pair in qa_pairs:
            q_speaker = pair['question_speaker']
            a_speaker = pair['answer_speaker']
            
            if a_speaker:  # Only if answered
                if q_speaker not in network:
                    network[q_speaker] = []
                network[q_speaker].append(a_speaker)
        
        return network

