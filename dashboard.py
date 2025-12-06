"""
Main Streamlit Dashboard for Conversational Power Dynamics & Emotional Contagion Analyzer
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import networkx as nx
import numpy as np
from datetime import datetime
import tempfile
import os
import json
import time

# Import custom modules
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from preprocessing import ConversationPreprocessor
from power_dynamics import PowerDynamicsAnalyzer
from emotion_contagion import EmotionContagionAnalyzer
from cognitive_load import CognitiveLoadAnalyzer
from influence_network import InfluenceNetworkAnalyzer
from summary_metrics import SummaryMetricsCalculator
from export_utils import export_to_csv, generate_pdf_report

# Additional NLP Models (optional)
try:
    from topic_classifier import TopicClassifier
    HAS_TOPIC_CLASSIFIER = True
except ImportError:
    HAS_TOPIC_CLASSIFIER = False
    TopicClassifier = None

try:
    from summarizer import ConversationSummarizer
    HAS_SUMMARIZER = True
except ImportError:
    HAS_SUMMARIZER = False
    ConversationSummarizer = None

try:
    from qa_detector import QADetector
    HAS_QA_DETECTOR = True
except ImportError:
    HAS_QA_DETECTOR = False
    QADetector = None

try:
    from advanced_ner import AdvancedNER
    HAS_ADVANCED_NER = True
except ImportError:
    HAS_ADVANCED_NER = False
    AdvancedNER = None

try:
    from semantic_analyzer import SemanticAnalyzer
    HAS_SEMANTIC_ANALYZER = True
except ImportError:
    HAS_SEMANTIC_ANALYZER = False
    SemanticAnalyzer = None

# Import multimodal processor (optional)
try:
    from multimodal_processor import MultimodalProcessor
    HAS_MULTIMODAL = True
except ImportError:
    HAS_MULTIMODAL = False
    MultimodalProcessor = None

# Page configuration
st.set_page_config(
    page_title="Conversation Analyzer",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize session state
if 'conversation_df' not in st.session_state:
    st.session_state.conversation_df = None
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'transcribed_text' not in st.session_state:
    st.session_state.transcribed_text = None

# Title
st.markdown('<h1 class="main-header">💬 Conversational Power Dynamics & Emotional Contagion Analyzer</h1>', 
            unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📊 Analysis Controls")

# Input method selection
if HAS_MULTIMODAL:
    input_options = ["Upload File", "Paste Text", "Upload Audio", "Upload Video", "Live Recording", "Sample Data"]
else:
    input_options = ["Upload File", "Paste Text", "Sample Data"]

input_method = st.sidebar.radio(
    "Choose Input Method",
    input_options
)

# Data input
conversation_text = None
multimodal_features = None

# Check if we have transcribed text from previous session
if st.session_state.transcribed_text and input_method in ["Upload Audio", "Upload Video"]:
    conversation_text = st.session_state.transcribed_text

if input_method == "Upload File":
    uploaded_file = st.sidebar.file_uploader("Upload conversation file", type=['txt', 'csv'])
    if uploaded_file:
        conversation_text = uploaded_file.read().decode('utf-8')

elif input_method == "Upload Audio" and HAS_MULTIMODAL:
    st.sidebar.info("📢 Upload audio file (MP3, WAV, M4A, FLAC)")
    uploaded_audio = st.sidebar.file_uploader(
        "Upload audio file", 
        type=['mp3', 'wav', 'm4a', 'flac', 'ogg'],
        help="Supported formats: MP3, WAV, M4A, FLAC, OGG"
    )
    
    if uploaded_audio:
        multimodal_processor = MultimodalProcessor()
        
        # Check availability
        availability = multimodal_processor.is_multimodal_available()
        
        if not availability['multimodal_ready']:
            st.sidebar.warning(
                "⚠️ Audio transcription not available.\n\n"
                "Install required packages:\n"
                "- For Whisper: `pip install openai-whisper`\n"
                "- For SpeechRecognition: `pip install SpeechRecognition pydub`"
            )
        else:
            methods = []
            if availability['whisper']:
                methods.append("whisper")
            if availability['speech_recognition']:
                methods.append("speech_recognition")
            
            if methods:
                transcription_method = st.sidebar.selectbox(
                    "Transcription Method",
                    methods
                )
            else:
                transcription_method = None
            
            if transcription_method and st.sidebar.button("🎤 Transcribe Audio"):
                with st.spinner("Transcribing audio... This may take a while."):
                    try:
                        transcribed_text = multimodal_processor.transcribe_audio_file(
                            uploaded_audio, 
                            method=transcription_method
                        )
                        
                        # Save to session state
                        st.session_state.transcribed_text = transcribed_text
                        
                        # Extract audio features for enhanced analysis
                        try:
                            multimodal_features = multimodal_processor.get_audio_features(uploaded_audio)
                        except:
                            multimodal_features = None
                        
                        st.sidebar.success("✓ Transcription complete!")
                    except Exception as e:
                        st.sidebar.error(f"Error transcribing audio: {str(e)}")
            
            # Show transcribed text if available
            if st.session_state.transcribed_text:
                st.sidebar.markdown("### 📝 Transcribed Text")
                # Allow editing before analysis
                edited_text = st.sidebar.text_area(
                    "Edit transcribed text (format: Speaker: text)",
                    value=st.session_state.transcribed_text,
                    height=200,
                    key="transcribed_editor"
                )
                # Update session state with edited text
                if edited_text != st.session_state.transcribed_text:
                    st.session_state.transcribed_text = edited_text
                
                # Use transcribed text for analysis
                conversation_text = st.session_state.transcribed_text

elif input_method == "Upload Video" and HAS_MULTIMODAL:
    st.sidebar.info("🎥 Upload video file (MP4, AVI, MOV)")
    uploaded_video = st.sidebar.file_uploader(
        "Upload video file",
        type=['mp4', 'avi', 'mov', 'mkv'],
        help="Supported formats: MP4, AVI, MOV, MKV"
    )
    
    if uploaded_video:
        multimodal_processor = MultimodalProcessor()
        
        # Check availability
        availability = multimodal_processor.is_multimodal_available()
        
        # Show availability status
        st.sidebar.markdown("### 📊 Video Processing Status")
        
        if not availability.get('multimodal_ready', False):
            st.sidebar.warning(
                "⚠️ Video transcription not available.\n\n"
                "Install required packages:\n"
                "- For Whisper: `pip install openai-whisper`\n"
                "- For SpeechRecognition: `pip install SpeechRecognition pydub`\n"
                "- For video processing: `pip install pydub`\n"
                "- FFmpeg (install separately)"
            )
        else:
            # Show available methods
            methods = []
            if availability.get('whisper', False):
                methods.append("whisper")
            if availability.get('speech_recognition', False):
                methods.append("speech_recognition")
            
            if methods:
                st.sidebar.markdown("**Step 1: Transcribe Video**")
                transcription_method = st.sidebar.selectbox(
                    "Choose Transcription Method",
                    methods,
                    help="Whisper is more accurate but slower. SpeechRecognition is faster but less accurate."
                )
                
                if st.sidebar.button("🎬 Transcribe Video", type="primary"):
                    with st.spinner("Processing video... Extracting audio and transcribing... This may take a while."):
                        try:
                            transcribed_text = multimodal_processor.process_video_file(
                                uploaded_video,
                                transcription_method
                            )
                            
                            # Save to session state
                            st.session_state.transcribed_text = transcribed_text
                            
                            # Extract audio features (optional)
                            try:
                                # Reset file pointer for feature extraction
                                uploaded_video.seek(0)
                                # Extract audio first for features
                                audio_path = multimodal_processor.extract_audio_from_video(uploaded_video)
                                with open(audio_path, 'rb') as audio_file:
                                    multimodal_features = multimodal_processor.get_audio_features(audio_file)
                                os.unlink(audio_path)
                            except:
                                multimodal_features = None
                            
                            st.sidebar.success("✓ Video transcription complete!")
                            st.rerun()  # Refresh to show transcribed text
                        except Exception as e:
                            st.sidebar.error(f"❌ Error processing video: {str(e)}")
            else:
                st.sidebar.error("❌ No transcription methods available. Please install Whisper or SpeechRecognition.")
        
        # Show transcribed text if available (always show this section if text exists)
        if st.session_state.transcribed_text:
            st.sidebar.markdown("---")
            st.sidebar.markdown("### 📝 Transcribed Text")
            st.sidebar.success("✅ Video transcribed! Review and edit below, then click 'Run Analysis'.")
            
            # Allow editing before analysis
            edited_text = st.sidebar.text_area(
                "Edit transcribed text (format: Speaker: text)",
                value=st.session_state.transcribed_text,
                height=200,
                key="transcribed_editor_video",
                help="Edit the transcribed text if needed. Make sure it follows the format: 'Speaker: text'"
            )
            
            # Update session state with edited text
            if edited_text != st.session_state.transcribed_text:
                st.session_state.transcribed_text = edited_text
            
            # Use transcribed text for analysis
            conversation_text = st.session_state.transcribed_text
            
            st.sidebar.markdown("**Step 2: Run Analysis**")
            st.sidebar.info("Click '🚀 Run Analysis' button below to analyze the transcribed conversation.")

elif input_method == "Live Recording" and HAS_MULTIMODAL:
    st.sidebar.info("🎤 Record live audio from your microphone")
    
    # Try to import live analyzer
    try:
        from live_analysis import LiveAnalyzer
        live_analyzer = LiveAnalyzer()
        live_features = live_analyzer.get_live_features()
        
        st.sidebar.markdown("### 📊 Device Status")
        
        # Check availability
        if live_features.get('camera_available'):
            st.sidebar.success("✅ Camera available")
        else:
            st.sidebar.info("📷 Camera: Not available (install opencv-python for video)")
        
        if live_features.get('microphone_available'):
            st.sidebar.success("✅ Microphone available")
        else:
            st.sidebar.warning("🎤 Microphone: Not available. Install: `pip install pyaudio`")
        
        # Recording options
        st.sidebar.markdown("### 🎬 Live Recording")
        
        if live_features.get('microphone_available'):
            duration = st.sidebar.slider("Recording Duration (seconds)", 5, 60, 10)
            
            if st.sidebar.button("🎤 Start Live Recording", type="primary"):
                with st.spinner(f"🎤 Recording for {duration} seconds... Please speak now!"):
                    try:
                        audio_data = live_analyzer.start_audio_recording(duration)
                        
                        if audio_data:
                            # Save to temporary file for transcription
                            fd, temp_audio_path = tempfile.mkstemp(suffix='.wav')
                            os.close(fd)  # Close file descriptor before writing
                            
                            try:
                                with open(temp_audio_path, 'wb') as temp_audio:
                                    temp_audio.write(audio_data)
                                
                                # Small delay for file to be ready
                                import time
                                time.sleep(0.1)
                                
                                # Transcribe audio
                                multimodal_processor = MultimodalProcessor()
                                availability = multimodal_processor.is_multimodal_available()
                                
                                method = "whisper" if availability.get('whisper') else "speech_recognition"
                                
                                transcribed_text = multimodal_processor.transcribe_audio_file(
                                    temp_audio_path,
                                    method=method
                                )
                                
                                st.session_state.transcribed_text = transcribed_text
                                st.sidebar.success("✅ Recording and transcription complete!")
                                conversation_text = transcribed_text
                                
                            finally:
                                # Clean up temp file with retry logic for Windows
                                max_retries = 5
                                for attempt in range(max_retries):
                                    try:
                                        time.sleep(0.2 * (attempt + 1))  # Increasing delay
                                        if os.path.exists(temp_audio_path):
                                            os.unlink(temp_audio_path)
                                        break  # Successfully deleted
                                    except (PermissionError, OSError) as e:
                                        if attempt == max_retries - 1:
                                            # Last attempt - file might still be locked
                                            # On Windows, temp files will be cleaned up automatically
                                            pass
                                        continue
                            
                            st.rerun()  # Refresh to show transcribed text
                        else:
                            st.sidebar.error("❌ Failed to record audio. Check microphone permissions.")
                    except Exception as e:
                        st.sidebar.error(f"❌ Error during recording: {str(e)}")
        else:
            st.sidebar.error("❌ Microphone not available. Please install pyaudio:")
            st.sidebar.code("pip install pyaudio")
        
        # Show transcribed text if available
        if st.session_state.transcribed_text:
            st.sidebar.markdown("---")
            st.sidebar.markdown("### 📝 Recorded Text")
            st.sidebar.success("✅ Text ready! Edit if needed, then click 'Run Analysis' below.")
            
            edited_text = st.sidebar.text_area(
                "Edit transcribed text (format: Speaker: text)",
                value=st.session_state.transcribed_text,
                height=200,
                key="live_transcribed_editor"
            )
            if edited_text != st.session_state.transcribed_text:
                st.session_state.transcribed_text = edited_text
            conversation_text = st.session_state.transcribed_text
            
    except ImportError:
        st.sidebar.warning(
            "⚠️ Live recording module not found.\n\n"
            "Live recording features require:\n"
            "- `pip install pyaudio` (for microphone)\n"
            "- `pip install opencv-python` (for camera)\n\n"
            "For now, use 'Upload Audio' or 'Upload Video' options."
        )

elif input_method == "Paste Text":
    conversation_text = st.sidebar.text_area(
        "Paste conversation (format: Speaker: text)",
        height=200,
        value="""Alice: Hello everyone, let's start the meeting.
Bob: Sure, I'm ready.
Alice: Today we'll discuss the quarterly results.
Bob: Great, I have some concerns about the numbers.
Charlie: Actually, I think the numbers look good.
Alice: Let me address Bob's concerns first.
Bob: Thank you, I appreciate that.
Charlie: But we should also consider the market trends.
Alice: Good point, Charlie. Let's look at both aspects."""
    )

elif input_method == "Sample Data":
    conversation_text = """Alice: Hello everyone, let's start the meeting.
Bob: Sure, I'm ready.
Alice: Today we'll discuss the quarterly results.
Bob: Great, I have some concerns about the numbers.
Charlie: Actually, I think the numbers look good.
Alice: Let me address Bob's concerns first.
Bob: Thank you, I appreciate that.
Charlie: But we should also consider the market trends.
Alice: Good point, Charlie. Let's look at both aspects.
Bob: I agree, we need a comprehensive view.
Alice: Let's break this down into three key areas.
Charlie: That sounds like a solid approach.
Bob: Can we start with revenue analysis?
Alice: Absolutely, let's begin there."""

# Show transcribed text status
if input_method in ["Upload Audio", "Upload Video"]:
    if st.session_state.transcribed_text:
        st.sidebar.success("✅ Transcribed text ready for analysis!")

# Analysis button
if st.sidebar.button("🚀 Run Analysis", type="primary"):
    # Get conversation text from appropriate source
    text_to_analyze = None
    
    if input_method in ["Upload Audio", "Upload Video"]:
        # Use transcribed text if available
        text_to_analyze = st.session_state.transcribed_text if st.session_state.transcribed_text else conversation_text
        
        if not text_to_analyze:
            st.sidebar.error("❌ No transcribed text available. Please transcribe audio/video first.")
    else:
        # Use current conversation_text for text input methods
        text_to_analyze = conversation_text
    
    if text_to_analyze:
        conversation_text = text_to_analyze  # Set for consistency
        with st.spinner("Analyzing conversation..."):
            # Initialize analyzers
            preprocessor = ConversationPreprocessor()
            power_analyzer = PowerDynamicsAnalyzer()
            emotion_analyzer = EmotionContagionAnalyzer()
            cognitive_analyzer = CognitiveLoadAnalyzer()
            influence_analyzer = InfluenceNetworkAnalyzer()
            
            # Initialize additional NLP models (optional)
            topic_classifier = None
            summarizer = None
            qa_detector = None
            advanced_ner = None
            semantic_analyzer = None
            
            if HAS_TOPIC_CLASSIFIER and TopicClassifier:
                try:
                    topic_classifier = TopicClassifier()
                    st.session_state.has_topic_classifier = topic_classifier.has_model
                except Exception as e:
                    st.session_state.has_topic_classifier = False
            
            if HAS_SUMMARIZER and ConversationSummarizer:
                try:
                    summarizer = ConversationSummarizer()
                    st.session_state.has_summarizer = summarizer.has_model
                except Exception as e:
                    st.session_state.has_summarizer = False
            
            if HAS_QA_DETECTOR and QADetector:
                try:
                    qa_detector = QADetector()
                    st.session_state.has_qa_detector = qa_detector.has_model
                except Exception as e:
                    st.session_state.has_qa_detector = False
            
            if HAS_ADVANCED_NER and AdvancedNER:
                try:
                    advanced_ner = AdvancedNER()
                    st.session_state.has_advanced_ner = advanced_ner.has_model
                except Exception as e:
                    st.session_state.has_advanced_ner = False
            
            if HAS_SEMANTIC_ANALYZER and SemanticAnalyzer:
                try:
                    semantic_analyzer = SemanticAnalyzer()
                    st.session_state.has_semantic_analyzer = semantic_analyzer.has_model
                except Exception as e:
                    st.session_state.has_semantic_analyzer = False
            
            # Preprocess
            conversation_df = preprocessor.parse_conversation(conversation_text)
            interruption_df = preprocessor.detect_interruptions(conversation_df)
            
            # Additional preprocessing with new models
            if topic_classifier and st.session_state.get('has_topic_classifier', False):
                conversation_df = topic_classifier.classify_conversation(conversation_df)
                conversation_df = topic_classifier.detect_topic_shifts(conversation_df)
                st.session_state.topic_distribution = topic_classifier.get_topic_distribution(conversation_df)
                st.session_state.topic_introductions = topic_classifier.get_topic_introduction_power(conversation_df)
            
            if advanced_ner:
                conversation_df = advanced_ner.extract_entities_from_conversation(conversation_df)
                st.session_state.entity_counts = advanced_ner.get_entity_counts(conversation_df)
                st.session_state.entities_by_label = advanced_ner.get_entities_by_label(conversation_df)
                st.session_state.entities_by_speaker = advanced_ner.get_entities_by_speaker(conversation_df)
                st.session_state.shared_entities = advanced_ner.get_shared_entities(conversation_df)
            
            if semantic_analyzer:
                conversation_df = semantic_analyzer.analyze_conversation_similarity(conversation_df)
            
            if qa_detector:
                conversation_df = qa_detector.detect_questions(conversation_df)
                st.session_state.qa_analysis = qa_detector.analyze_qa_patterns(conversation_df)
                st.session_state.qa_pairs = qa_detector.extract_qa_pairs(conversation_df)
            
            # Summarization
            if summarizer and st.session_state.get('has_summarizer', False):
                st.session_state.conversation_summary = summarizer.summarize_conversation(conversation_df)
                st.session_state.speaker_summaries = summarizer.summarize_by_speaker(conversation_df)
                if 'topic' in conversation_df.columns:
                    st.session_state.topic_summaries = summarizer.summarize_by_topic(conversation_df)
                st.session_state.key_points = summarizer.get_key_points(conversation_df)
            
            # Store in session state
            st.session_state.conversation_df = conversation_df
            st.session_state.interruption_df = interruption_df
            st.session_state.topic_classifier = topic_classifier
            st.session_state.summarizer = summarizer
            st.session_state.qa_detector = qa_detector
            st.session_state.advanced_ner = advanced_ner
            st.session_state.semantic_analyzer = semantic_analyzer
            
            # Run analyses
            st.session_state.power_scores = power_analyzer.calculate_power_scores(
                conversation_df, interruption_df
            )
            st.session_state.power_over_time = power_analyzer.calculate_power_over_time(
                conversation_df
            )
            
            st.session_state.emotion_df = emotion_analyzer.detect_emotions(conversation_df)
            st.session_state.contagion_matrix = emotion_analyzer.calculate_contagion_matrix(
                conversation_df, st.session_state.emotion_df
            )
            st.session_state.contagion_scores = emotion_analyzer.calculate_contagion_scores(
                st.session_state.contagion_matrix
            )
            st.session_state.emotion_trajectory = emotion_analyzer.track_emotion_trajectory(
                st.session_state.emotion_df
            )
            
            st.session_state.complexity_df = cognitive_analyzer.calculate_complexity_scores(
                conversation_df
            )
            st.session_state.load_over_time = cognitive_analyzer.calculate_load_over_time(
                st.session_state.complexity_df
            )
            
            st.session_state.influence_graph = influence_analyzer.build_influence_graph(
                conversation_df, st.session_state.emotion_df,
                st.session_state.power_scores, st.session_state.contagion_matrix
            )
            st.session_state.centrality_df = influence_analyzer.calculate_centrality_metrics(
                st.session_state.influence_graph
            )
            st.session_state.communities = influence_analyzer.detect_communities(
                st.session_state.influence_graph
            )
            st.session_state.top_influencers = influence_analyzer.identify_influencers(
                st.session_state.influence_graph
            )
            
            st.session_state.analysis_complete = True
            st.success("Analysis complete! 🎉")

# Main dashboard
if st.session_state.analysis_complete:
    # Tabs for different visualizations
    tab_labels = [
        "📈 Overview", "⚡ Power Dynamics", "😊 Emotions", 
        "🧠 Cognitive Load", "🕸️ Influence Network"
    ]
    
    # Track additional tab indices
    topics_qa_idx = -1
    entities_idx = -1
    summary_idx = -1
    
    # Add optional tabs if models are available
    if st.session_state.get('has_topic_classifier', False) or st.session_state.get('has_qa_detector', False):
        tab_labels.append("🏷️ Topics & Q&A")
        topics_qa_idx = len(tab_labels) - 1
    
    if st.session_state.get('has_advanced_ner', False):
        tab_labels.append("📛 Entities")
        entities_idx = len(tab_labels) - 1
    
    if st.session_state.get('has_summarizer', False):
        tab_labels.append("📝 Summary")
        summary_idx = len(tab_labels) - 1
    
    tabs = st.tabs(tab_labels)
    
    tab1 = tabs[0]  # Overview
    tab2 = tabs[1]  # Power Dynamics
    tab3 = tabs[2]  # Emotions
    tab4 = tabs[3]  # Cognitive Load
    tab5 = tabs[4]  # Influence Network
    
    # Additional tabs (if available)
    tab_topics_qa = tabs[topics_qa_idx] if topics_qa_idx >= 0 and topics_qa_idx < len(tabs) else None
    tab_entities = tabs[entities_idx] if entities_idx >= 0 and entities_idx < len(tabs) else None
    tab_summary = tabs[summary_idx] if summary_idx >= 0 and summary_idx < len(tabs) else None
    
    with tab1:
        st.header("📊 Conversation Overview")
        
        # Summary Metrics Dashboard
        if 'summary_metrics' in st.session_state and st.session_state.summary_metrics:
            metrics = st.session_state.summary_metrics
            
            st.subheader("📈 Summary Metrics Dashboard")
            
            # Key metrics in columns
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Total Turns", metrics.get('total_turns', 0))
            with col2:
                st.metric("Speakers", metrics.get('total_speakers', 0))
            with col3:
                st.metric("Total Words", metrics.get('total_words', 0))
            with col4:
                st.metric("Avg Words/Turn", f"{metrics.get('avg_words_per_turn', 0):.1f}")
            
            # Health scores
            st.markdown("---")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                participation_balance = metrics.get('participation_balance', 0)
                st.metric(
                    "Participation Balance",
                    f"{participation_balance:.3f}",
                    delta=f"{participation_balance*100:.1f}%" if participation_balance > 0 else None,
                    help="Higher score = more balanced participation (0-1)"
                )
            
            with col2:
                health_score = metrics.get('health_score', 0)
                st.metric(
                    "Conversation Health Score",
                    f"{health_score:.3f}",
                    delta=f"{health_score*100:.1f}%" if health_score > 0 else None,
                    help="Overall conversation quality (0-1)"
                )
            
            with col3:
                avg_power = metrics.get('avg_power', 0)
                st.metric(
                    "Average Power Score",
                    f"{avg_power:.3f}",
                    help="Average power dynamics score across all speakers"
                )
            
            # Speaking Time per Speaker
            st.markdown("---")
            st.subheader("⏱️ Speaking Time per Speaker")
            
            if 'speaking_time' in metrics and metrics['speaking_time']:
                speaking_time_df = pd.DataFrame([
                    {
                        'Speaker': speaker,
                        'Seconds': data['seconds'],
                        'Minutes': f"{data['minutes']:.2f}",
                        'Percentage': f"{data['percentage']:.1f}%"
                    }
                    for speaker, data in metrics['speaking_time'].items()
                ])
                st.dataframe(speaking_time_df, width='stretch')
                
                # Visualize speaking time distribution
                fig = px.pie(
                    values=[data['seconds'] for data in metrics['speaking_time'].values()],
                    names=list(metrics['speaking_time'].keys()),
                    title="Speaking Time Distribution"
                )
                st.plotly_chart(fig, width='stretch')
            
            # Average Emotion per Speaker
            st.markdown("---")
            st.subheader("😊 Average Emotion per Speaker")
            
            if 'avg_emotion_per_speaker' in metrics and metrics['avg_emotion_per_speaker']:
                emotion_summary = []
                for speaker, data in metrics['avg_emotion_per_speaker'].items():
                    emotion_summary.append({
                        'Speaker': speaker,
                        'Dominant Emotion': data['dominant_emotion'],
                        'Avg Intensity': f"{data['avg_intensity']:.3f}",
                        'Positive Ratio': f"{data['positive_ratio']:.1%}",
                        'Negative Ratio': f"{data['negative_ratio']:.1%}"
                    })
                
                emotion_summary_df = pd.DataFrame(emotion_summary)
                st.dataframe(emotion_summary_df, width='stretch')
            
            # Important Words
            st.markdown("---")
            st.subheader("🔤 Important Words Spoken")
            
            if 'important_words' in metrics and metrics['important_words']:
                # Create tabs: Overall + each speaker
                speakers_list = [k for k in metrics['important_words'].keys() if k != 'Overall']
                tab_labels = ['Overall'] + speakers_list
                
                if tab_labels:
                    word_tabs = st.tabs(tab_labels)
                    
                    # Overall important words
                    with word_tabs[0]:
                        if 'Overall' in metrics['important_words']:
                            words_df = pd.DataFrame(
                                metrics['important_words']['Overall'],
                                columns=['Word', 'Count']
                            )
                            st.dataframe(words_df, width='stretch')
                            
                            # Word cloud visualization (bar chart)
                            fig = px.bar(
                                words_df.head(15),
                                x='Word',
                                y='Count',
                                title="Top 15 Important Words (Overall)",
                                color='Count',
                                color_continuous_scale='Blues'
                            )
                            fig.update_xaxes(tickangle=-45)
                            st.plotly_chart(fig, width='stretch')
                    
                    # Per-speaker important words
                    for i, speaker in enumerate(speakers_list):
                        if speaker in metrics['important_words']:
                            tab_idx = i + 1  # +1 because first tab is Overall
                            if tab_idx < len(word_tabs):
                                with word_tabs[tab_idx]:
                                    words = metrics['important_words'][speaker]
                                    words_df = pd.DataFrame(words, columns=['Word', 'Count'])
                                    st.write(f"**{speaker}'s Important Words:**")
                                    st.dataframe(words_df, width='stretch')
                                    
                                    # Bar chart
                                    fig = px.bar(
                                        words_df.head(10),
                                        x='Word',
                                        y='Count',
                                        title=f"Top 10 Words by {speaker}",
                                        color='Count',
                                        color_continuous_scale='Greens'
                                    )
                                    fig.update_xaxes(tickangle=-45)
                                    st.plotly_chart(fig, width='stretch')
        
        # Original overview metrics
        st.markdown("---")
        st.subheader("📊 Detailed Overview")
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Turns", len(st.session_state.conversation_df))
        with col2:
            st.metric("Speakers", len(st.session_state.conversation_df['speaker'].unique()))
        with col3:
            st.metric("Total Words", st.session_state.conversation_df['word_count'].sum())
        with col4:
            st.metric("Interruptions", len(st.session_state.interruption_df) if not st.session_state.interruption_df.empty else 0)
        
        # Top influencers
        st.subheader("🏆 Top Influencers")
        if st.session_state.top_influencers:
            for speaker, score in st.session_state.top_influencers:
                st.write(f"**{speaker}**: {score:.3f}")
        
        # Power scores summary
        st.subheader("⚡ Power Scores Summary")
        power_summary = pd.DataFrame([
            {
                'Speaker': speaker,
                'Overall Power': scores['overall_power'],
                'Interruption Power': scores['interruption_power'],
                'Topic Intro Power': scores['topic_intro_power']
            }
            for speaker, scores in st.session_state.power_scores.items()
        ])
        st.dataframe(power_summary, width='stretch')
    
    with tab2:
        st.header("⚡ Power Dynamics Analysis")
        
        # Power scores bar chart
        power_df = pd.DataFrame([
            {'Speaker': speaker, 'Power Score': scores['overall_power']}
            for speaker, scores in st.session_state.power_scores.items()
        ])
        
        fig = px.bar(power_df, x='Speaker', y='Power Score', 
                    title="Overall Power Scores",
                    color='Power Score', color_continuous_scale='Blues')
        st.plotly_chart(fig, width='stretch')
        
        # Power over time heatmap
        if len(st.session_state.power_over_time) > 0:
            power_heatmap = st.session_state.power_over_time.pivot_table(
                index='speaker', columns='window_start', values='power', fill_value=0
            )
            
            fig = px.imshow(power_heatmap, 
                           title="Power Dynamics Over Time (Heatmap)",
                           labels=dict(x="Time Window", y="Speaker", color="Power"),
                           color_continuous_scale='YlOrRd')
            st.plotly_chart(fig, width='stretch')
    
    with tab3:
        st.header("😊 Emotional Analysis")
        
        # Emotion distribution
        emotion_counts = st.session_state.emotion_df['dominant_emotion'].value_counts()
        fig = px.pie(values=emotion_counts.values, names=emotion_counts.index,
                    title="Emotion Distribution")
        st.plotly_chart(fig, width='stretch')
        
        # Emotion trajectory
        fig = px.line(st.session_state.emotion_trajectory, 
                     x='turn_id', y='cumulative_shifts',
                     color='speaker',
                     title="Emotion Trajectory Over Time",
                     labels={'turn_id': 'Turn ID', 'cumulative_shifts': 'Cumulative Emotion Shifts'})
        st.plotly_chart(fig, width='stretch')
        
        # Contagion matrix heatmap
        fig = px.imshow(st.session_state.contagion_matrix,
                       title="Emotional Contagion Matrix",
                       labels=dict(x="Influenced By", y="Influences", color="Contagion Score"),
                       color_continuous_scale='Reds')
        st.plotly_chart(fig, width='stretch')
    
    with tab4:
        st.header("🧠 Cognitive Load Analysis")
        
        # Cognitive load over time
        fig = px.line(st.session_state.load_over_time,
                     x='window_start', y='avg_cognitive_load',
                     title="Average Cognitive Load Over Time",
                     labels={'window_start': 'Time Window', 
                            'avg_cognitive_load': 'Cognitive Load'})
        st.plotly_chart(fig, width='stretch')
        
        # Speaker complexity comparison
        speaker_complexity = st.session_state.complexity_df.groupby('speaker')[
            'cognitive_load'
        ].mean().reset_index()
        speaker_complexity.columns = ['Speaker', 'Avg Cognitive Load']
        
        fig = px.bar(speaker_complexity, x='Speaker', y='Avg Cognitive Load',
                    title="Average Cognitive Load by Speaker",
                    color='Avg Cognitive Load', 
                    color_continuous_scale='Oranges')
        st.plotly_chart(fig, width='stretch')
    
    with tab5:
        st.header("🕸️ Influence Network")
        
        # Network visualization
        G = st.session_state.influence_graph
        
        if len(G.nodes()) > 0:
            # Calculate layout
            pos = nx.spring_layout(G, k=1, iterations=50)
            
            # Extract node and edge positions
            node_x = [pos[node][0] for node in G.nodes()]
            node_y = [pos[node][1] for node in G.nodes()]
            
            edge_x = []
            edge_y = []
            edge_weights = []
            for edge in G.edges():
                x0, y0 = pos[edge[0]]
                x1, y1 = pos[edge[1]]
                edge_x.extend([x0, x1, None])
                edge_y.extend([y0, y1, None])
                edge_weights.append(G[edge[0]][edge[1]].get('weight', 1))
            
            # Create network graph
            fig = go.Figure()
            
            # Add edges
            fig.add_trace(go.Scatter(
                x=edge_x, y=edge_y,
                line=dict(width=2, color='#888'),
                hoverinfo='none',
                mode='lines'
            ))
            
            # Add nodes
            node_info = []
            for node in G.nodes():
                power = G.nodes[node].get('power', 0)
                node_info.append(f"{node}<br>Power: {power:.2f}")
            
            fig.add_trace(go.Scatter(
                x=node_x, y=node_y,
                mode='markers+text',
                text=list(G.nodes()),
                textposition="middle center",
                hovertext=node_info,
                marker=dict(
                    size=[30 + G.nodes[node].get('power', 0) * 50 for node in G.nodes()],
                    color=[G.nodes[node].get('power', 0) for node in G.nodes()],
                    colorscale='Viridis',
                    showscale=True,
                    colorbar=dict(title="Power")
                )
            ))
            
            fig.update_layout(
                title="Influence Network Graph",
                showlegend=False,
                hovermode='closest',
                margin=dict(b=20, l=5, r=5, t=40),
                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                height=600
            )
            
            st.plotly_chart(fig, width='stretch')
            
            # Centrality metrics
            st.subheader("Centrality Metrics")
            st.dataframe(st.session_state.centrality_df, width='stretch')
        else:
            st.info("Network graph requires at least 2 speakers with interactions.")
    
    # Topics & Q&A Tab
    if tab_topics_qa:
        with tab_topics_qa:
            st.header("🏷️ Topics & Question-Answer Analysis")
            
            # Topic Classification
            if st.session_state.get('has_topic_classifier', False) and 'topic' in st.session_state.conversation_df.columns:
                st.subheader("📊 Topic Classification")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Topic distribution
                    if st.session_state.get('topic_distribution'):
                        topic_dist = st.session_state.topic_distribution
                        topic_df = pd.DataFrame(list(topic_dist.items()), columns=['Topic', 'Count'])
                        
                        fig = px.pie(topic_df, values='Count', names='Topic', 
                                    title="Topic Distribution")
                        st.plotly_chart(fig, width='stretch')
                
                with col2:
                    # Topic shifts
                    topic_shifts = st.session_state.conversation_df['topic_shift'].sum() if 'topic_shift' in st.session_state.conversation_df.columns else 0
                    st.metric("Topic Shifts", topic_shifts)
                    
                    # Topic introductions per speaker
                    if st.session_state.get('topic_introductions'):
                        intro_df = pd.DataFrame(
                            list(st.session_state.topic_introductions.items()),
                            columns=['Speaker', 'Topics Introduced']
                        )
                        st.dataframe(intro_df, width='stretch')
                
                # Topic over time
                if 'topic' in st.session_state.conversation_df.columns:
                    topic_timeline = st.session_state.conversation_df.groupby(['turn_id', 'topic']).size().reset_index(name='count')
                    fig = px.scatter(
                        st.session_state.conversation_df,
                        x='turn_id',
                        y='topic',
                        color='speaker',
                        title="Topic Evolution Over Time"
                    )
                    st.plotly_chart(fig, width='stretch')
            
            st.markdown("---")
            
            # Q&A Analysis
            if st.session_state.get('has_qa_detector', False) and st.session_state.get('qa_analysis'):
                st.subheader("❓ Question-Answer Analysis")
                
                qa_stats = st.session_state.qa_analysis
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Total Questions", qa_stats.get('total_questions', 0))
                with col2:
                    st.metric("Answered Questions", qa_stats.get('answered_questions', 0))
                with col3:
                    st.metric("Unanswered Questions", qa_stats.get('unanswered_questions', 0))
                with col4:
                    st.metric("Question Rate", f"{qa_stats.get('question_rate', 0)*100:.1f}%")
                
                # Questions per speaker
                if qa_stats.get('questions_per_speaker'):
                    q_df = pd.DataFrame(
                        list(qa_stats['questions_per_speaker'].items()),
                        columns=['Speaker', 'Questions Asked']
                    )
                    fig = px.bar(q_df, x='Speaker', y='Questions Asked', 
                                title="Questions Asked per Speaker")
                    st.plotly_chart(fig, width='stretch')
                
                # Q&A Pairs
                if st.session_state.get('qa_pairs'):
                    st.subheader("📋 Question-Answer Pairs")
                    qa_list = st.session_state.qa_pairs[:10]  # Show first 10
                    for i, pair in enumerate(qa_list, 1):
                        with st.expander(f"Q&A Pair {i}: {pair.get('question', '')[:50]}..."):
                            st.write(f"**Question:** {pair.get('question', '')}")
                            st.write(f"**Asked by:** {pair.get('question_speaker', 'Unknown')}")
                            if pair.get('answer'):
                                st.write(f"**Answer:** {pair.get('answer', '')}")
                                st.write(f"**Answered by:** {pair.get('answer_speaker', 'Unknown')}")
                                st.write(f"**Confidence:** {pair.get('confidence', 0):.2f}")
                            else:
                                st.write("**Status:** Unanswered")
    
    # Entities Tab
    if tab_entities:
        with tab_entities:
            st.header("📛 Named Entity Recognition")
            
            if st.session_state.get('has_advanced_ner', False):
                # Entity counts
                if st.session_state.get('entity_counts'):
                    st.subheader("🔢 Entity Frequency")
                    entity_df = pd.DataFrame(
                        list(st.session_state.entity_counts.items()),
                        columns=['Entity', 'Count']
                    ).sort_values('Count', ascending=False).head(20)
                    
                    fig = px.bar(entity_df, x='Entity', y='Count', 
                                title="Top 20 Most Mentioned Entities")
                    fig.update_xaxes(tickangle=-45)
                    st.plotly_chart(fig, width='stretch')
                
                # Entities by label
                if st.session_state.get('entities_by_label'):
                    st.subheader("🏷️ Entities by Type")
                    for label, entities in st.session_state.entities_by_label.items():
                        with st.expander(f"{label} ({len(entities)} entities)"):
                            st.write(", ".join(entities[:20]))  # Show first 20
                
                # Entities by speaker
                if st.session_state.get('entities_by_speaker'):
                    st.subheader("👥 Entities Mentioned by Speaker")
                    for speaker, entities in st.session_state.entities_by_speaker.items():
                        with st.expander(f"{speaker} ({len(entities)} entities)"):
                            st.write(", ".join(entities[:15]))  # Show first 15
                
                # Shared entities
                if st.session_state.get('shared_entities'):
                    st.subheader("🤝 Shared Entities (Common Interests)")
                    shared_df = pd.DataFrame(
                        st.session_state.shared_entities,
                        columns=['Entity']
                    )
                    st.dataframe(shared_df, width='stretch')
            else:
                st.info("Advanced NER model not available. Install transformers library.")
    
    # Summary Tab
    if tab_summary:
        with tab_summary:
            st.header("📝 Conversation Summary")
            
            if st.session_state.get('has_summarizer', False):
                # Overall summary
                if st.session_state.get('conversation_summary'):
                    st.subheader("📄 Overall Summary")
                    st.info(st.session_state.conversation_summary)
                
                # Speaker summaries
                if st.session_state.get('speaker_summaries'):
                    st.subheader("👥 Per-Speaker Summaries")
                    for speaker, summary in st.session_state.speaker_summaries.items():
                        with st.expander(f"Summary: {speaker}"):
                            st.write(summary)
                
                # Topic summaries
                if st.session_state.get('topic_summaries'):
                    st.subheader("🏷️ Topic Summaries")
                    for topic, summary in st.session_state.topic_summaries.items():
                        with st.expander(f"Topic: {topic}"):
                            st.write(summary)
                
                # Key points
                if st.session_state.get('key_points'):
                    st.subheader("🔑 Key Points")
                    for i, point in enumerate(st.session_state.key_points, 1):
                        st.write(f"{i}. {point}")
            else:
                st.info("Summarization model not available. Install transformers library.")
    
    # Download results
    st.sidebar.markdown("---")
    st.sidebar.subheader("📥 Export Results")
    
    # Export options
    export_format = st.sidebar.radio(
        "Export Format",
        ["CSV Files", "PDF Report", "Individual Files"]
    )
    
    if export_format == "CSV Files":
        if st.sidebar.button("📊 Export All to CSV", type="primary"):
            try:
                csv_files = export_to_csv(
                    st.session_state.conversation_df,
                    st.session_state.power_scores,
                    st.session_state.emotion_df,
                    st.session_state.complexity_df,
                    st.session_state.centrality_df
                )
                
                # Create zip file or download individually
                st.sidebar.success("✅ CSV files ready for download!")
                
                # Download buttons for each CSV
                for name, data in csv_files.items():
                    st.sidebar.download_button(
                        label=f"Download {name.replace('_', ' ').title()} CSV",
                        data=data,
                        file_name=f"{name}.csv",
                        mime="text/csv"
                    )
                    
            except Exception as e:
                st.sidebar.error(f"Error exporting CSV: {str(e)}")
    
    elif export_format == "PDF Report":
        if st.sidebar.button("📄 Generate PDF Report", type="primary"):
            try:
                pdf_data = generate_pdf_report(
                    st.session_state.conversation_df,
                    st.session_state.power_scores,
                    st.session_state.emotion_df,
                    st.session_state.complexity_df,
                    st.session_state.centrality_df,
                    st.session_state.summary_metrics
                )
                
                st.sidebar.success("✅ PDF report generated!")
                st.sidebar.download_button(
                    label="📥 Download PDF Report",
                    data=pdf_data,
                    file_name=f"conversation_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf"
                )
                
            except ImportError:
                st.sidebar.error(
                    "⚠️ PDF export requires reportlab.\n"
                    "Install with: pip install reportlab"
                )
            except Exception as e:
                st.sidebar.error(f"Error generating PDF: {str(e)}")
    
    elif export_format == "Individual Files":
        st.sidebar.markdown("**Download Individual Files:**")
        
        # Conversation data
        conversation_csv = st.session_state.conversation_df.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button(
            label="📊 Conversation Data",
            data=conversation_csv,
            file_name="conversation_data.csv",
            mime="text/csv"
        )
        
        # Power scores
        power_df = pd.DataFrame([
            {
                'Speaker': speaker,
                'Overall Power': scores['overall_power'],
                'Interruption Power': scores['interruption_power'],
                'Topic Intro Power': scores['topic_intro_power']
            }
            for speaker, scores in st.session_state.power_scores.items()
        ])
        power_csv = power_df.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button(
            label="⚡ Power Scores",
            data=power_csv,
            file_name="power_scores.csv",
            mime="text/csv"
        )
        
        # Emotion data
        emotion_csv = st.session_state.emotion_df.to_csv(index=False).encode('utf-8')
        st.sidebar.download_button(
            label="😊 Emotion Data",
            data=emotion_csv,
            file_name="emotion_data.csv",
            mime="text/csv"
        )
        
        # Summary metrics
        if 'summary_metrics' in st.session_state:
            import json
            summary_json = json.dumps(st.session_state.summary_metrics, indent=2, default=str).encode('utf-8')
            st.sidebar.download_button(
                label="📈 Summary Metrics",
                data=summary_json,
                file_name="summary_metrics.json",
                mime="application/json"
            )

else:
    st.info("👈 Please input conversation data and run analysis from the sidebar.")
    
    # Show sample format
    with st.expander("📝 Expected Input Format"):
        st.code("""
Speaker1: Hello, how are you?
Speaker2: I'm doing well, thanks!
Speaker1: That's great to hear.
Speaker2: How about you?
        """)

