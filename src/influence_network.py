"""
Influence Network Analysis Module.
Constructs and analyzes influence graphs between speakers.
"""

import pandas as pd
import numpy as np
import networkx as nx
from typing import Dict, List, Tuple
from collections import defaultdict

class InfluenceNetworkAnalyzer:
    """Analyzes influence networks in conversations."""
    
    def __init__(self):
        self.graph = nx.DiGraph()
        self.influence_metrics = {}
    
    def build_influence_graph(self, conversation_df: pd.DataFrame,
                             emotion_df: pd.DataFrame,
                             power_scores: Dict,
                             contagion_matrix: pd.DataFrame) -> nx.DiGraph:
        """
        Build directed graph representing influence relationships.
        
        Edge weights based on:
        - Emotional contagion
        - Response patterns
        - Topic following
        - Power dynamics
        """
        G = nx.DiGraph()
        speakers = conversation_df['speaker'].unique()
        
        # Add nodes (speakers)
        for speaker in speakers:
            G.add_node(speaker, power=power_scores.get(speaker, {}).get('overall_power', 0))
        
        # Add edges based on multiple factors
        for i in range(1, len(conversation_df)):
            prev_speaker = conversation_df.iloc[i-1]['speaker']
            curr_speaker = conversation_df.iloc[i]['speaker']
            
            if prev_speaker != curr_speaker:
                # Calculate edge weight
                weight = self._calculate_influence_weight(
                    prev_speaker, curr_speaker,
                    conversation_df, emotion_df,
                    contagion_matrix, i
                )
                
                # Add or update edge
                if G.has_edge(prev_speaker, curr_speaker):
                    G[prev_speaker][curr_speaker]['weight'] += weight
                    G[prev_speaker][curr_speaker]['interactions'] += 1
                else:
                    G.add_edge(prev_speaker, curr_speaker, 
                              weight=weight, interactions=1)
        
        self.graph = G
        return G
    
    def _calculate_influence_weight(self, source: str, target: str,
                                   conversation_df: pd.DataFrame,
                                   emotion_df: pd.DataFrame,
                                   contagion_matrix: pd.DataFrame,
                                   turn_id: int) -> float:
        """Calculate influence weight between two speakers."""
        weight = 0.0
        
        # 1. Emotional contagion contribution
        if source in contagion_matrix.index and target in contagion_matrix.columns:
            contagion_score = contagion_matrix.loc[source, target]
            weight += 0.4 * min(contagion_score / 5, 1)  # Normalize
        
        # 2. Response time (faster response = stronger influence)
        if turn_id < len(conversation_df):
            response_time = conversation_df.iloc[turn_id]['response_time']
            if response_time > 0:
                # Faster response = higher influence
                weight += 0.3 * (1 / (1 + response_time / 10))
        
        # 3. Emotion matching
        if turn_id < len(emotion_df) and turn_id > 0:
            prev_emotion = emotion_df.iloc[turn_id-1]['dominant_emotion']
            curr_emotion = emotion_df.iloc[turn_id]['dominant_emotion']
            if prev_emotion == curr_emotion:
                weight += 0.3
        
        return weight
    
    def calculate_centrality_metrics(self, graph: nx.DiGraph) -> pd.DataFrame:
        """Calculate various centrality metrics for each node."""
        centrality_data = []
        
        # Degree centrality
        degree_centrality = nx.degree_centrality(graph)
        
        # In-degree centrality (being influenced)
        in_degree_centrality = dict(graph.in_degree())
        if in_degree_centrality:
            max_in_degree = max(in_degree_centrality.values())
            # Avoid division by zero
            if max_in_degree > 0:
                in_degree_norm = {k: v/max_in_degree for k, v in in_degree_centrality.items()}
            else:
                in_degree_norm = {k: 0.0 for k in in_degree_centrality.keys()}
        else:
            in_degree_norm = {}
        
        # Out-degree centrality (influencing others)
        out_degree_centrality = dict(graph.out_degree())
        if out_degree_centrality:
            max_out_degree = max(out_degree_centrality.values())
            # Avoid division by zero
            if max_out_degree > 0:
                out_degree_norm = {k: v/max_out_degree for k, v in out_degree_centrality.items()}
            else:
                out_degree_norm = {k: 0.0 for k in out_degree_centrality.keys()}
        else:
            out_degree_norm = {}
        
        # PageRank (importance in network)
        try:
            pagerank = nx.pagerank(graph, weight='weight')
        except:
            pagerank = {node: 0 for node in graph.nodes()}
        
        # Betweenness centrality (brokerage role)
        try:
            betweenness = nx.betweenness_centrality(graph, weight='weight')
        except:
            betweenness = {node: 0 for node in graph.nodes()}
        
        for node in graph.nodes():
            centrality_data.append({
                'speaker': node,
                'degree_centrality': degree_centrality.get(node, 0),
                'in_degree_centrality': in_degree_norm.get(node, 0),
                'out_degree_centrality': out_degree_norm.get(node, 0),
                'pagerank': pagerank.get(node, 0),
                'betweenness_centrality': betweenness.get(node, 0),
                'power': graph.nodes[node].get('power', 0)
            })
        
        return pd.DataFrame(centrality_data)
    
    def detect_communities(self, graph: nx.DiGraph) -> Dict:
        """Detect communities/clusters in the influence network."""
        # Convert to undirected for community detection
        G_undirected = graph.to_undirected()
        
        try:
            # Use greedy modularity communities
            communities = nx.community.greedy_modularity_communities(G_undirected)
            community_dict = {}
            
            for i, community in enumerate(communities):
                for node in community:
                    community_dict[node] = i
            
            return {
                'communities': community_dict,
                'num_communities': len(communities),
                'modularity': nx.community.modularity(G_undirected, communities)
            }
        except:
            return {
                'communities': {node: 0 for node in graph.nodes()},
                'num_communities': 1,
                'modularity': 0
            }
    
    def identify_influencers(self, graph: nx.DiGraph, top_k: int = 3) -> List[Tuple[str, float]]:
        """Identify top influencers in the network."""
        centrality_df = self.calculate_centrality_metrics(graph)
        
        # Composite influence score
        centrality_df['influence_score'] = (
            0.4 * centrality_df['pagerank'] +
            0.3 * centrality_df['out_degree_centrality'] +
            0.2 * centrality_df['betweenness_centrality'] +
            0.1 * centrality_df['power']
        )
        
        top_influencers = centrality_df.nlargest(top_k, 'influence_score')[
            ['speaker', 'influence_score']
        ]
        
        return list(top_influencers.itertuples(index=False, name=None))
    
    def get_influence_paths(self, graph: nx.DiGraph, source: str, target: str) -> List[List[str]]:
        """Find influence paths between two speakers."""
        try:
            paths = list(nx.all_simple_paths(graph, source, target, cutoff=5))
            return paths
        except:
            return []

