"""
Semantic Analysis Module using Sentence Transformers.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

try:
    from sentence_transformers import SentenceTransformer
    import torch
    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAS_SENTENCE_TRANSFORMERS = False

try:
    from sklearn.metrics.pairwise import cosine_similarity
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

class SemanticAnalyzer:
    """Semantic similarity analysis using sentence transformers."""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 use_device: Optional[str] = None):
        """
        Initialize semantic analyzer.
        
        Args:
            model_name: Sentence transformer model name
            use_device: Device to use ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.has_model = False
        self.model = None
        self.device = use_device
        
        if HAS_SENTENCE_TRANSFORMERS:
            self._load_model()
        else:
            print("⚠️ Warning: sentence-transformers not found. Install with: pip install sentence-transformers")
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            
            try:
                self.model = SentenceTransformer(self.model_name, device=self.device)
                self.has_model = True
                print(f"✅ Loaded semantic analyzer: {self.model_name}")
            except Exception as e:
                print(f"⚠️ Warning: Could not load {self.model_name}: {e}")
                self.has_model = False
                
        except Exception as e:
            print(f"⚠️ Warning: Error loading semantic analyzer: {e}")
            self.has_model = False
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts to embeddings.
        
        Args:
            texts: List of text strings
            
        Returns:
            NumPy array of embeddings
        """
        if not self.has_model or not self.model:
            # Return random embeddings as fallback (not ideal but allows code to run)
            return np.random.rand(len(texts), 384)
        
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True)
            return embeddings
        except Exception as e:
            print(f"⚠️ Warning: Error encoding texts: {e}")
            return np.random.rand(len(texts), 384)
    
    def similarity(self, text1: str, text2: str) -> float:
        """
        Calculate semantic similarity between two texts.
        
        Args:
            text1: First text
            text2: Second text
            
        Returns:
            Similarity score (0-1)
        """
        if not self.has_model:
            # Simple word overlap as fallback
            words1 = set(text1.lower().split())
            words2 = set(text2.lower().split())
            if not words1 or not words2:
                return 0.0
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            return intersection / union if union > 0 else 0.0
        
        try:
            embeddings = self.encode([text1, text2])
            
            if HAS_SKLEARN:
                similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
            else:
                # Manual cosine similarity
                dot_product = np.dot(embeddings[0], embeddings[1])
                norm1 = np.linalg.norm(embeddings[0])
                norm2 = np.linalg.norm(embeddings[1])
                similarity = dot_product / (norm1 * norm2) if (norm1 * norm2) > 0 else 0.0
            
            return float(similarity)
        except Exception as e:
            print(f"⚠️ Warning: Error calculating similarity: {e}")
            return 0.0
    
    def semantic_similarity_matrix(self, texts: List[str]) -> np.ndarray:
        """
        Calculate pairwise semantic similarity matrix.
        
        Args:
            texts: List of text strings
            
        Returns:
            NxN similarity matrix
        """
        if not self.has_model:
            # Fallback: simple word overlap
            n = len(texts)
            matrix = np.zeros((n, n))
            for i in range(n):
                for j in range(n):
                    matrix[i][j] = self.similarity(texts[i], texts[j])
            return matrix
        
        try:
            embeddings = self.encode(texts)
            
            if HAS_SKLEARN:
                similarity_matrix = cosine_similarity(embeddings)
            else:
                # Manual cosine similarity matrix
                n = len(embeddings)
                similarity_matrix = np.zeros((n, n))
                for i in range(n):
                    for j in range(n):
                        dot_product = np.dot(embeddings[i], embeddings[j])
                        norm_i = np.linalg.norm(embeddings[i])
                        norm_j = np.linalg.norm(embeddings[j])
                        similarity_matrix[i][j] = dot_product / (norm_i * norm_j) if (norm_i * norm_j) > 0 else 0.0
            
            return similarity_matrix
        except Exception as e:
            print(f"⚠️ Warning: Error calculating similarity matrix: {e}")
            n = len(texts)
            return np.eye(n)  # Return identity matrix as fallback
    
    def analyze_conversation_similarity(self, conversation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze semantic similarity between consecutive turns.
        
        Args:
            conversation_df: DataFrame with 'text' column
            
        Returns:
            DataFrame with 'semantic_similarity' column added
        """
        result_df = conversation_df.copy()
        texts = result_df['text'].astype(str).tolist()
        
        similarities = [1.0]  # First turn has perfect similarity to itself
        
        for i in range(1, len(texts)):
            sim = self.similarity(texts[i-1], texts[i])
            similarities.append(sim)
        
        result_df['semantic_similarity'] = similarities
        
        return result_df
    
    def find_similar_turns(self, conversation_df: pd.DataFrame, 
                          query_text: str, top_k: int = 5) -> List[Dict[str, any]]:
        """
        Find most similar turns to a query text.
        
        Args:
            conversation_df: DataFrame with conversation turns
            query_text: Query text to find similar turns for
            top_k: Number of similar turns to return
            
        Returns:
            List of dicts with similar turn info
        """
        texts = conversation_df['text'].astype(str).tolist()
        all_texts = [query_text] + texts
        
        similarities = []
        
        if self.has_model:
            embeddings = self.encode(all_texts)
            query_embedding = embeddings[0]
            turn_embeddings = embeddings[1:]
            
            for i, turn_embedding in enumerate(turn_embeddings):
                if HAS_SKLEARN:
                    sim = cosine_similarity([query_embedding], [turn_embedding])[0][0]
                else:
                    dot_product = np.dot(query_embedding, turn_embedding)
                    norm_q = np.linalg.norm(query_embedding)
                    norm_t = np.linalg.norm(turn_embedding)
                    sim = dot_product / (norm_q * norm_t) if (norm_q * norm_t) > 0 else 0.0
                
                similarities.append({
                    'turn_id': conversation_df.iloc[i].get('turn_id', i),
                    'speaker': conversation_df.iloc[i].get('speaker', 'Unknown'),
                    'text': texts[i],
                    'similarity': float(sim)
                })
        else:
            # Fallback
            for i, text in enumerate(texts):
                sim = self.similarity(query_text, text)
                similarities.append({
                    'turn_id': conversation_df.iloc[i].get('turn_id', i),
                    'speaker': conversation_df.iloc[i].get('speaker', 'Unknown'),
                    'text': text,
                    'similarity': sim
                })
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x['similarity'], reverse=True)
        return similarities[:top_k]
    
    def cluster_conversation_turns(self, conversation_df: pd.DataFrame, 
                                  n_clusters: int = 5) -> pd.DataFrame:
        """
        Cluster conversation turns by semantic similarity.
        
        Args:
            conversation_df: DataFrame with conversation turns
            n_clusters: Number of clusters
            
        Returns:
            DataFrame with 'semantic_cluster' column added
        """
        if not HAS_SKLEARN:
            print("⚠️ Warning: sklearn not found. Cannot perform clustering.")
            result_df = conversation_df.copy()
            result_df['semantic_cluster'] = 0
            return result_df
        
        from sklearn.cluster import KMeans
        
        texts = conversation_df['text'].astype(str).tolist()
        
        if self.has_model:
            embeddings = self.encode(texts)
            
            kmeans = KMeans(n_clusters=min(n_clusters, len(texts)), random_state=42)
            clusters = kmeans.fit_predict(embeddings)
        else:
            # Fallback: assign sequentially
            clusters = [i % n_clusters for i in range(len(texts))]
        
        result_df = conversation_df.copy()
        result_df['semantic_cluster'] = clusters
        
        return result_df

