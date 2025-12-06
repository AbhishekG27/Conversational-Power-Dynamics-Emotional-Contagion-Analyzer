"""
Export utilities for generating CSV, PDF reports and saving visualizations.
"""

import pandas as pd
import numpy as np
from io import BytesIO
import base64
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import json

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer, Image
    from reportlab.lib import colors
    HAS_REPORTLAB = True
except ImportError:
    HAS_REPORTLAB = False

def export_to_csv(conversation_df: pd.DataFrame, 
                  power_scores: Dict,
                  emotion_df: pd.DataFrame,
                  complexity_df: pd.DataFrame,
                  centrality_df: pd.DataFrame) -> Dict[str, bytes]:
    """Export all analysis results to CSV format."""
    csv_files = {}
    
    # 1. Conversation data
    csv_files['conversation'] = conversation_df.to_csv(index=False).encode('utf-8')
    
    # 2. Power scores
    power_df = pd.DataFrame([
        {
            'Speaker': speaker,
            'Overall Power': scores['overall_power'],
            'Interruption Power': scores['interruption_power'],
            'Topic Intro Power': scores['topic_intro_power'],
            'Response Dominance': scores['response_dominance'],
            'Turn Length Power': scores['turn_length_power'],
            'Response Speed Power': scores['response_speed_power']
        }
        for speaker, scores in power_scores.items()
    ])
    csv_files['power_scores'] = power_df.to_csv(index=False).encode('utf-8')
    
    # 3. Emotion data
    csv_files['emotions'] = emotion_df.to_csv(index=False).encode('utf-8')
    
    # 4. Cognitive load
    csv_files['cognitive_load'] = complexity_df.to_csv(index=False).encode('utf-8')
    
    # 5. Centrality metrics
    csv_files['centrality'] = centrality_df.to_csv(index=False).encode('utf-8')
    
    # 6. Summary statistics
    summary_data = {
        'Metric': [
            'Total Turns', 'Total Speakers', 'Total Words',
            'Average Power Score', 'Average Emotion Intensity',
            'Average Cognitive Load'
        ],
        'Value': [
            len(conversation_df),
            len(conversation_df['speaker'].unique()),
            conversation_df['word_count'].sum(),
            np.mean([s['overall_power'] for s in power_scores.values()]),
            emotion_df['emotion_intensity'].mean(),
            complexity_df['cognitive_load'].mean()
        ]
    }
    summary_df = pd.DataFrame(summary_data)
    csv_files['summary'] = summary_df.to_csv(index=False).encode('utf-8')
    
    return csv_files

def generate_pdf_report(conversation_df: pd.DataFrame,
                       power_scores: Dict,
                       emotion_df: pd.DataFrame,
                       complexity_df: pd.DataFrame,
                       centrality_df: pd.DataFrame,
                       summary_metrics: Dict) -> bytes:
    """Generate a comprehensive PDF report."""
    if not HAS_REPORTLAB:
        raise ImportError("reportlab not installed. Install with: pip install reportlab")
    
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter)
    story = []
    
    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1f77b4'),
        spaceAfter=30,
    )
    
    # Title
    story.append(Paragraph("Conversation Analysis Report", title_style))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Summary Section
    story.append(Paragraph("<b>Summary Statistics</b>", styles['Heading2']))
    
    summary_data = [
        ['Metric', 'Value'],
        ['Total Turns', str(len(conversation_df))],
        ['Total Speakers', str(len(conversation_df['speaker'].unique()))],
        ['Total Words', str(conversation_df['word_count'].sum())],
        ['Average Power Score', f"{summary_metrics.get('avg_power', 0):.3f}"],
        ['Participation Balance', f"{summary_metrics.get('participation_balance', 0):.3f}"],
        ['Conversation Health Score', f"{summary_metrics.get('health_score', 0):.3f}"]
    ]
    
    summary_table = Table(summary_data)
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Power Scores Section
    story.append(Paragraph("<b>Power Dynamics</b>", styles['Heading2']))
    
    power_data = [['Speaker', 'Overall Power', 'Interruption Power', 'Topic Intro Power']]
    for speaker, scores in power_scores.items():
        power_data.append([
            speaker,
            f"{scores['overall_power']:.3f}",
            f"{scores['interruption_power']:.3f}",
            f"{scores['topic_intro_power']:.3f}"
        ])
    
    power_table = Table(power_data)
    power_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(power_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Emotion Distribution
    story.append(Paragraph("<b>Emotion Distribution</b>", styles['Heading2']))
    
    emotion_counts = emotion_df['dominant_emotion'].value_counts()
    emotion_data = [['Emotion', 'Count', 'Percentage']]
    total = len(emotion_df)
    for emotion, count in emotion_counts.items():
        emotion_data.append([
            emotion,
            str(count),
            f"{(count/total)*100:.1f}%"
        ])
    
    emotion_table = Table(emotion_data)
    emotion_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 10),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(emotion_table)
    
    # Build PDF
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

