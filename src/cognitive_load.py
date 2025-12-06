"""
Cognitive Load Analysis Module.
Measures information density, complexity, and cognitive demand in text.
"""

import pandas as pd
import numpy as np
import textstat
from typing import Dict, List
import spacy
from collections import Counter

class CognitiveLoadAnalyzer:
    """Analyzes cognitive load and complexity in conversations."""
    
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
        self.complexity_metrics = {}
    
    def calculate_complexity_scores(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate multiple complexity metrics for each turn.
        
        Metrics:
        - Readability scores (Flesch, SMOG, etc.)
        - Lexical diversity
        - Syntactic complexity
        - Information density
        - Technical term frequency
        """
        complexity_data = []
        
        for _, row in conversation_df.iterrows():
            text = row['text']
            
            # Readability metrics
            flesch_score = textstat.flesch_reading_ease(text)
            smog_index = textstat.smog_index(text)
            flesch_kincaid = textstat.flesch_kincaid_grade(text)
            
            # Lexical diversity (unique words / total words)
            words = text.lower().split()
            unique_words = len(set(words))
            lexical_diversity = unique_words / max(len(words), 1)
            
            # Syntactic complexity (average sentence length, clause complexity)
            if self.has_nlp:
                doc = self.nlp(text)
                sentences = list(doc.sents)
                avg_sentence_length = np.mean([len(sent) for sent in sentences]) if sentences else 0
                
                # Count complex structures (subordinate clauses, passive voice)
                complex_structures = self._count_complex_structures(doc)
                
                # Information density (entities, numbers, technical terms)
                entities = len(doc.ents)
                numbers = len([token for token in doc if token.like_num])
                technical_terms = self._count_technical_terms(doc)
                information_density = (entities + numbers + technical_terms) / max(len(words), 1)
                
                # Jargon detection (domain-specific terms)
                jargon_score = self._detect_jargon(doc)
            else:
                # Fallback: simplified analysis without spaCy
                sentences = text.split('.')
                avg_sentence_length = np.mean([len(s.split()) for s in sentences if s.strip()]) if sentences else len(words)
                complex_structures = len([w for w in words if w in ['because', 'although', 'while', 'if', 'when']])
                entities = 0
                numbers = len([w for w in words if any(char.isdigit() for char in w)])
                technical_terms = len([w for w in words if w in ['algorithm', 'system', 'process', 'methodology', 'framework']])
                information_density = (entities + numbers + technical_terms) / max(len(words), 1)
                jargon_score = len([w for w in words if w in ['leverage', 'synergy', 'optimize', 'facilitate']]) / max(len(words), 1)
            
            # Overall cognitive load (composite score)
            # Higher = more cognitively demanding
            cognitive_load = (
                0.25 * (100 - flesch_score) / 100 +  # Lower readability = higher load
                0.20 * (1 - lexical_diversity) +      # Lower diversity = higher load
                0.15 * min(avg_sentence_length / 30, 1) +  # Longer sentences = higher load
                0.20 * min(complex_structures / 5, 1) +     # More complex structures = higher load
                0.20 * min(information_density * 10, 1)     # More information = higher load
            )
            
            complexity_data.append({
                'turn_id': row['turn_id'],
                'speaker': row['speaker'],
                'flesch_score': flesch_score,
                'smog_index': smog_index,
                'flesch_kincaid': flesch_kincaid,
                'lexical_diversity': lexical_diversity,
                'avg_sentence_length': avg_sentence_length,
                'complex_structures': complex_structures,
                'information_density': information_density,
                'jargon_score': jargon_score,
                'cognitive_load': cognitive_load
            })
        
        return pd.DataFrame(complexity_data)
    
    def _count_complex_structures(self, doc) -> int:
        """Count complex syntactic structures."""
        if not self.has_nlp:
            return 0
            
        count = 0
        
        # Count subordinate clauses (indicated by subordinating conjunctions)
        subord_conj = ['because', 'although', 'while', 'if', 'when', 'since', 
                      'though', 'unless', 'until', 'whereas']
        
        for token in doc:
            if token.text.lower() in subord_conj:
                count += 1
            
            # Passive voice detection (simplified)
            if token.dep_ == "nsubjpass":
                count += 1
        
        return count
    
    def _count_technical_terms(self, doc) -> int:
        """Count technical terms (proper nouns, acronyms, domain-specific terms)."""
        if not self.has_nlp:
            return 0
            
        count = 0
        
        # Proper nouns
        count += len([token for token in doc if token.pos_ == "PROPN"])
        
        # Acronyms (all caps words)
        count += len([token for token in doc if token.text.isupper() and len(token.text) > 1])
        
        # Domain-specific indicators (can be expanded)
        technical_indicators = ['algorithm', 'system', 'process', 'methodology', 
                               'framework', 'architecture', 'implementation']
        count += len([token for token in doc 
                     if token.lemma_.lower() in technical_indicators])
        
        return count
    
    def _detect_jargon(self, doc) -> float:
        """Detect jargon and domain-specific language."""
        if not self.has_nlp:
            return 0.0
            
        # Common jargon indicators
        jargon_terms = [
            'leverage', 'synergy', 'paradigm', 'optimize', 'facilitate',
            'utilize', 'implement', 'deploy', 'execute', 'streamline',
            'scalable', 'robust', 'efficient', 'sustainable', 'innovative'
        ]
        
        jargon_count = sum(1 for token in doc 
                          if token.lemma_.lower() in jargon_terms)
        
        total_words = len([token for token in doc if not token.is_punct])
        jargon_score = jargon_count / max(total_words, 1)
        
        return jargon_score
    
    def identify_high_load_moments(self, complexity_df: pd.DataFrame, 
                                   threshold: float = 0.7) -> pd.DataFrame:
        """Identify moments of high cognitive load."""
        high_load = complexity_df[complexity_df['cognitive_load'] >= threshold].copy()
        return high_load
    
    def calculate_load_over_time(self, complexity_df: pd.DataFrame, 
                                 window_size: int = 3) -> pd.DataFrame:
        """Calculate average cognitive load over time windows."""
        load_over_time = []
        
        for i in range(0, len(complexity_df), window_size):
            window_df = complexity_df.iloc[i:i+window_size]
            if len(window_df) == 0:
                continue
            
            avg_load = window_df['cognitive_load'].mean()
            max_load = window_df['cognitive_load'].max()
            
            load_over_time.append({
                'window_start': i,
                'avg_cognitive_load': avg_load,
                'max_cognitive_load': max_load,
                'load_variance': window_df['cognitive_load'].std(),
                'timestamp': window_df.iloc[0]['turn_id']
            })
        
        return pd.DataFrame(load_over_time)
    
    def compare_speaker_complexity(self, conversation_df: pd.DataFrame, 
                                   complexity_df: pd.DataFrame) -> pd.DataFrame:
        """Compare complexity levels across different speakers."""
        speaker_complexity = []
        
        for speaker in conversation_df['speaker'].unique():
            speaker_complexity_data = complexity_df[
                complexity_df['speaker'] == speaker
            ]
            
            if len(speaker_complexity_data) > 0:
                speaker_complexity.append({
                    'speaker': speaker,
                    'avg_cognitive_load': speaker_complexity_data['cognitive_load'].mean(),
                    'avg_readability': speaker_complexity_data['flesch_score'].mean(),
                    'avg_lexical_diversity': speaker_complexity_data['lexical_diversity'].mean(),
                    'avg_information_density': speaker_complexity_data['information_density'].mean(),
                    'total_turns': len(speaker_complexity_data)
                })
        
        return pd.DataFrame(speaker_complexity)

