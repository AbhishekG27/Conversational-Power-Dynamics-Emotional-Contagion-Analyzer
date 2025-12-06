"""
Advanced Named Entity Recognition using transformer models.
"""

import pandas as pd
from typing import Dict, List, Optional, Set, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from transformers import pipeline
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    import spacy
    HAS_SPACY = True
except ImportError:
    HAS_SPACY = False

class AdvancedNER:
    """Advanced NER using transformer models."""
    
    def __init__(self, model_name: str = "dslim/bert-base-NER", use_device: Optional[str] = None):
        """
        Initialize advanced NER.
        
        Args:
            model_name: Hugging Face NER model name
            use_device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.has_model = False
        self.ner_pipeline = None
        self.device = use_device
        
        # Fallback to spaCy if available
        self.spacy_nlp = None
        if HAS_SPACY:
            try:
                self.spacy_nlp = spacy.load("en_core_web_sm")
                print("✅ Loaded spaCy model as fallback")
            except OSError:
                print("⚠️ Warning: spaCy model 'en_core_web_sm' not found")
        
        if HAS_TRANSFORMERS:
            self._load_model()
        else:
            print("⚠️ Warning: transformers library not found. Install with: pip install transformers torch")
    
    def _load_model(self):
        """Load the NER model."""
        try:
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            try:
                self.ner_pipeline = pipeline(
                    "ner",
                    model=self.model_name,
                    aggregation_strategy="simple",
                    device=0 if self.device == "cuda" else -1
                )
                self.has_model = True
                print(f"✅ Loaded advanced NER: {self.model_name}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {self.model_name} as NER pipeline: {e}")
                print("   Falling back to spaCy NER if available.")
                self.has_model = False
                
        except Exception as e:
            print(f"⚠️ Warning: Error loading advanced NER: {e}")
            self.has_model = False
    
    def extract_entities(self, text: str) -> List[Dict[str, any]]:
        """
        Extract named entities from text.
        
        Args:
            text: Input text
            
        Returns:
            List of entity dicts with 'entity', 'label', 'start', 'end'
        """
        if not text or len(text.strip()) < 3:
            return []
        
        entities = []
        
        if self.has_model and self.ner_pipeline:
            try:
                result = self.ner_pipeline(text)
                
                # Format results
                if isinstance(result, list):
                    for item in result:
                        if isinstance(item, dict):
                            entities.append({
                                'entity': item.get('word', item.get('entity_group', '')),
                                'label': item.get('entity_group', item.get('label', 'MISC')),
                                'start': item.get('start', 0),
                                'end': item.get('end', 0),
                                'score': item.get('score', 1.0)
                            })
                
            except Exception as e:
                print(f"⚠️ Warning: Error in NER extraction: {e}")
                entities = self._spacy_ner(text) if self.spacy_nlp else []
        else:
            entities = self._spacy_ner(text) if self.spacy_nlp else []
        
        return entities
    
    def _spacy_ner(self, text: str) -> List[Dict[str, any]]:
        """Fallback to spaCy NER."""
        if not self.spacy_nlp:
            return []
        
        try:
            doc = self.spacy_nlp(text)
            entities = []
            
            for ent in doc.ents:
                entities.append({
                    'entity': ent.text,
                    'label': ent.label_,
                    'start': ent.start_char,
                    'end': ent.end_char,
                    'score': 1.0
                })
            
            return entities
        except Exception as e:
            print(f"⚠️ Warning: Error in spaCy NER: {e}")
            return []
    
    def extract_entities_from_conversation(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Extract entities from all conversation turns.
        
        Args:
            conversation_df: DataFrame with 'text' column
            
        Returns:
            DataFrame with 'entities' column added (list of entity dicts)
        """
        result_df = conversation_df.copy()
        result_df['entities'] = result_df['text'].apply(self.extract_entities)
        
        return result_df
    
    def get_entity_counts(self, conversation_df: pd.DataFrame, 
                         entity_column: str = 'entities') -> Dict[str, int]:
        """
        Count occurrences of each entity.
        
        Args:
            conversation_df: DataFrame with entity_column
            entity_column: Name of column with entities
            
        Returns:
            Dict mapping entity to count
        """
        if entity_column not in conversation_df.columns:
            conversation_df = self.extract_entities_from_conversation(conversation_df)
        
        entity_counts = {}
        
        for entities in conversation_df[entity_column]:
            if isinstance(entities, list):
                for entity_dict in entities:
                    entity_text = entity_dict.get('entity', '')
                    if entity_text:
                        entity_counts[entity_text] = entity_counts.get(entity_text, 0) + 1
        
        return entity_counts
    
    def get_entities_by_label(self, conversation_df: pd.DataFrame,
                             entity_column: str = 'entities') -> Dict[str, List[str]]:
        """
        Group entities by their label (PERSON, ORG, LOC, etc.).
        
        Args:
            conversation_df: DataFrame with entity_column
            entity_column: Name of column with entities
            
        Returns:
            Dict mapping label to list of unique entities
        """
        if entity_column not in conversation_df.columns:
            conversation_df = self.extract_entities_from_conversation(conversation_df)
        
        entities_by_label = {}
        
        for entities in conversation_df[entity_column]:
            if isinstance(entities, list):
                for entity_dict in entities:
                    label = entity_dict.get('label', 'MISC')
                    entity_text = entity_dict.get('entity', '')
                    
                    if entity_text:
                        if label not in entities_by_label:
                            entities_by_label[label] = set()
                        entities_by_label[label].add(entity_text)
        
        # Convert sets to lists
        return {label: list(entities) for label, entities in entities_by_label.items()}
    
    def get_entities_by_speaker(self, conversation_df: pd.DataFrame,
                               entity_column: str = 'entities') -> Dict[str, List[str]]:
        """
        Get entities mentioned by each speaker.
        
        Args:
            conversation_df: DataFrame with 'speaker' and entity_column
            
        Returns:
            Dict mapping speaker to list of unique entities they mentioned
        """
        if entity_column not in conversation_df.columns:
            conversation_df = self.extract_entities_from_conversation(conversation_df)
        
        if 'speaker' not in conversation_df.columns:
            return {}
        
        entities_by_speaker = {}
        
        for _, row in conversation_df.iterrows():
            speaker = row.get('speaker', 'Unknown')
            entities = row.get(entity_column, [])
            
            if isinstance(entities, list):
                if speaker not in entities_by_speaker:
                    entities_by_speaker[speaker] = set()
                
                for entity_dict in entities:
                    entity_text = entity_dict.get('entity', '')
                    if entity_text:
                        entities_by_speaker[speaker].add(entity_text)
        
        # Convert sets to lists
        return {speaker: list(entities) for speaker, entities in entities_by_speaker.items()}
    
    def get_shared_entities(self, conversation_df: pd.DataFrame,
                           entity_column: str = 'entities') -> List[str]:
        """
        Find entities mentioned by multiple speakers (common interests).
        
        Args:
            conversation_df: DataFrame with 'speaker' and entity_column
            
        Returns:
            List of shared entities
        """
        if entity_column not in conversation_df.columns:
            conversation_df = self.extract_entities_from_conversation(conversation_df)
        
        entity_speakers = {}  # entity -> set of speakers
        
        for _, row in conversation_df.iterrows():
            speaker = row.get('speaker', 'Unknown')
            entities = row.get(entity_column, [])
            
            if isinstance(entities, list):
                for entity_dict in entities:
                    entity_text = entity_dict.get('entity', '')
                    if entity_text:
                        if entity_text not in entity_speakers:
                            entity_speakers[entity_text] = set()
                        entity_speakers[entity_text].add(speaker)
        
        # Find entities mentioned by multiple speakers
        shared = [entity for entity, speakers in entity_speakers.items() if len(speakers) > 1]
        
        return shared
    
    def build_entity_network(self, conversation_df: pd.DataFrame,
                           entity_column: str = 'entities') -> Dict[str, List[str]]:
        """
        Build network of entities mentioned together.
        
        Args:
            conversation_df: DataFrame with entity_column
            
        Returns:
            Dict mapping entity to list of co-mentioned entities
        """
        if entity_column not in conversation_df.columns:
            conversation_df = self.extract_entities_from_conversation(conversation_df)
        
        entity_network = {}
        
        for entities in conversation_df[entity_column]:
            if isinstance(entities, list) and len(entities) > 1:
                entity_texts = [e.get('entity', '') for e in entities if e.get('entity', '')]
                
                for i, entity1 in enumerate(entity_texts):
                    if entity1 not in entity_network:
                        entity_network[entity1] = set()
                    
                    for entity2 in entity_texts[i+1:]:
                        entity_network[entity1].add(entity2)
                        if entity2 not in entity_network:
                            entity_network[entity2] = set()
                        entity_network[entity2].add(entity1)
        
        # Convert sets to lists
        return {entity: list(related) for entity, related in entity_network.items()}

