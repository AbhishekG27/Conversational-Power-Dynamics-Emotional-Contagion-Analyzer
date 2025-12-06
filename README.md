# 💬 Conversational Power Dynamics & Emotional Contagion Analyzer

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)](https://streamlit.io/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An advanced NLP application that analyzes multi-party conversations to extract **power dynamics**, **emotional contagion**, **cognitive load**, and **influence networks**. This tool goes beyond simple sentiment analysis to provide deep insights into conversation structure, participant relationships, and communication patterns.

## ✨ Key Features

### 🎯 Multi-Dimensional Analysis
- **Power Dynamics**: Identifies who controls conversations through interruptions, topic shifts, and response patterns
- **Emotional Contagion**: Tracks how emotions propagate between speakers
- **Cognitive Load Mapping**: Analyzes information density and complexity
- **Temporal Influence Networks**: Dynamic visualization of influence relationships
- **Topic Classification**: Automatic topic detection using transformer models
- **Q&A Detection**: Extracts question-answer pairs from conversations
- **Advanced NER**: Named entity recognition with relationship mapping
- **Conversation Summarization**: AI-generated summaries (overall, per-speaker, topic-based)

### 🚀 Advanced NLP Capabilities
- **Transformer Models**: RoBERTa, BERT, BART, T5, DistilBERT from Hugging Face
- **Graph Analysis**: NetworkX for social network analysis
- **Temporal Tracking**: Sliding windows and trajectory analysis
- **Interactive Visualizations**: Plotly-based interactive dashboards
- **Multimodal Support**: Audio/video transcription (Whisper, SpeechRecognition)

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Installation](#-installation)
- [Usage](#-usage)
- [Project Structure](#-project-structure)
- [Features & Visualizations](#-features--visualizations)
- [NLP Techniques](#-nlp-techniques)
- [Real-World Applications](#-real-world-applications)
- [API Reference](#-api-reference)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager
- 4GB+ RAM (8GB+ recommended for transformer models)

### Installation

**Option 1: Automatic Setup (Recommended)**
```bash
python setup.py
```

**Option 2: Manual Installation**
```bash
# Install Python dependencies
pip install -r requirements.txt

# Download spaCy English model
python -m spacy download en_core_web_sm

# Download NLTK data
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('averaged_perceptron_tagger')"
```

### Run the Dashboard

```bash
streamlit run dashboard.py
```

The dashboard will automatically open in your browser at `http://localhost:8501`

### First Analysis

1. **Load Data**: In the sidebar, choose "Sample Data" or paste your own conversation
2. **Run Analysis**: Click the "Run Analysis" button
3. **Explore**: Navigate through the tabs to see different visualizations and insights

### Input Format

Your conversation should be formatted as:
```
Speaker1: Hello, how are you?
Speaker2: I'm doing well, thanks!
Speaker1: That's great to hear.
Speaker2: Yes, I'm excited about the project.
```

## 📁 Project Structure

```
.
├── dashboard.py              # Main Streamlit dashboard
├── setup.py                  # Installation script
├── requirements.txt          # Python dependencies
├── package.json              # Node.js dependencies (for website)
├── server.js                 # Express server (for website)
│
├── src/                      # Core analysis modules
│   ├── preprocessing.py      # Data preprocessing pipeline
│   ├── power_dynamics.py     # Power dynamics analysis
│   ├── emotion_contagion.py  # Emotional contagion modeling
│   ├── cognitive_load.py     # Cognitive complexity analysis
│   ├── influence_network.py  # Graph-based influence modeling
│   ├── topic_classifier.py   # Topic classification (BERT/RoBERTa)
│   ├── summarizer.py         # Conversation summarization (BART/T5)
│   ├── qa_detector.py        # Q&A detection (DistilBERT)
│   ├── advanced_ner.py       # Advanced NER (transformer-based)
│   ├── semantic_analyzer.py  # Semantic similarity analysis
│   ├── summary_metrics.py    # Summary metrics calculator
│   └── export_utils.py       # Export functionality (CSV, PDF)
│
├── data/                     # Sample data
│   └── sample_conversation.txt
│
├── notebooks/                # Jupyter notebooks
│   └── analysis.ipynb       # Exploratory analysis
│
├── public/                   # Website files (optional)
│   ├── index.html
│   ├── css/
│   ├── js/
│   └── images/
│
└── README.md                 # This file
```

## 🎨 Features & Visualizations

### Dashboard Tabs

#### 1. **Overview**
- Speaking time distribution (pie chart)
- Top important words (overall and per speaker)
- Summary metrics (participation balance, health scores)
- Key conversation statistics

#### 2. **Power Dynamics**
- Overall power scores (bar chart)
- Power dynamics heatmap over time
- Interruption analysis
- Topic introduction tracking
- Response dominance metrics

#### 3. **Emotions**
- Emotion distribution (pie chart)
- Emotion trajectory over time (line chart)
- Emotional contagion matrix (heatmap)
- Emotion cascades detection
- Per-speaker emotion analysis

#### 4. **Cognitive Load**
- Average cognitive load over time (line chart)
- Cognitive load by speaker (bar chart)
- Readability scores (Flesch, SMOG, Flesch-Kincaid)
- Lexical diversity metrics
- Syntactic complexity analysis

#### 5. **Influence Network**
- Interactive network graph (Plotly)
- Centrality metrics (PageRank, Betweenness, Degree)
- Community detection
- Influence paths visualization
- Node size/color based on power scores

#### 6. **Topics & Q&A** (Optional)
- Topic distribution (pie chart)
- Topic evolution over time (scatter plot)
- Questions asked per speaker (bar chart)
- Q&A pair extraction
- Topic-aware power dynamics

#### 7. **Entities** (Optional)
- Top mentioned entities (bar chart)
- Entity networks and relationships
- Entity categorization (PERSON, ORG, LOC, etc.)
- Shared entity analysis

#### 8. **Summary** (Optional)
- Overall conversation summary
- Per-speaker summaries
- Topic-based summaries
- Key points extraction

### Export Capabilities
- **CSV Export**: All metrics and analysis results
- **PDF Reports**: Comprehensive analysis reports
- **JSON Export**: Structured data for further processing

## 🔬 NLP Techniques

This project implements **18+ advanced NLP techniques**:

### Transformer-Based Models
1. **Emotion Detection**: Fine-tuned RoBERTa (`j-hartmann/emotion-english-distilroberta-base`)
2. **Topic Classification**: BERT/RoBERTa for automatic topic detection
3. **Summarization**: BART-large-CNN, T5 for conversation summaries
4. **Q&A Detection**: DistilBERT for extractive question-answering
5. **Advanced NER**: BERT-base-NER for named entity recognition
6. **Semantic Analysis**: Sentence transformers (all-MiniLM-L6-v2) for embeddings

### Core NLP Techniques
7. **Named Entity Recognition**: spaCy NER pipeline
8. **POS Tagging**: Statistical tagger with context window
9. **Dependency Parsing**: Transition-based parser for syntactic analysis
10. **Keyword Extraction**: POS-based and frequency-based extraction
11. **Lemmatization**: Word root extraction
12. **Stop Word Filtering**: Common word removal

### Analysis Techniques
13. **Text Readability**: Flesch, SMOG, Flesch-Kincaid metrics
14. **Lexical Diversity**: Type-Token Ratio (TTR)
15. **Syntactic Complexity**: Subordinate clause counting, passive voice detection
16. **Topic Shift Detection**: Pattern-based topic change identification
17. **Interruption Detection**: Temporal and linguistic pattern analysis
18. **Temporal Sequence Analysis**: Emotion trajectory tracking

### Network Analysis
19. **Graph Construction**: Directed graphs with NetworkX
20. **Centrality Metrics**: PageRank, Betweenness, Degree centrality
21. **Community Detection**: Greedy modularity algorithm
22. **Path Analysis**: Influence path finding

## 🌍 Real-World Applications

### 1. **Human Resources**
- Meeting effectiveness analysis
- Leadership assessment
- Team dynamics evaluation
- Participation balance measurement

### 2. **Customer Service**
- Agent performance analysis
- Customer satisfaction prediction
- Conversation quality assessment
- Emotional trajectory tracking

### 3. **Education**
- Student engagement analysis
- Discussion quality assessment
- Peer interaction analysis
- Cognitive load optimization

### 4. **Healthcare & Therapy**
- Therapeutic session analysis
- Group therapy assessment
- Patient-provider communication
- Emotional progress tracking

### 5. **Business & Corporate**
- Negotiation analysis
- Sales conversation optimization
- Board meeting analysis
- Decision-making pattern identification

### 6. **Media & Communication**
- Interview analysis
- Debate dynamics
- Podcast/radio show analysis
- Content optimization

### 7. **Research & Academia**
- Social psychology research
- Communication studies
- Computational social science
- Pattern discovery in social data

## 🔧 Technical Details

### Power Dynamics Calculation

Power scores are calculated using a weighted composite of 5 metrics:

```
Power Score = 0.30 × Interruption Power
            + 0.25 × Topic Introduction Power
            + 0.20 × Response Dominance
            + 0.15 × Turn Length Power
            + 0.10 × Response Speed Power
```

### Emotional Contagion

- Detects emotions in each turn using transformer models
- Tracks emotion matching between consecutive speakers
- Calculates contagion matrix (who influences whom)
- Identifies emotional cascades and propagation patterns

### Influence Network

- **Nodes**: Speakers in the conversation
- **Edges**: Influence relationships (directed)
- **Edge Weights**: Based on contagion, response patterns, and power
- **Metrics**: PageRank, betweenness centrality, degree centrality
- **Layout**: Spring layout algorithm for visualization

### Cognitive Load

Combines multiple metrics:
- Readability scores (Flesch, SMOG, Flesch-Kincaid)
- Lexical diversity (Type-Token Ratio)
- Syntactic complexity (subordinate clauses, passive voice)
- Information density (word count, technical terms)

## 🌐 Website (Optional)

The project includes a beautiful multi-page website showcasing the project:

```bash
# Install Node.js dependencies
npm install

# Start the server
npm start

# Or for development with auto-reload
npm run dev
```

Visit `http://localhost:3000` to see the website.

### Website Features
- Modern, responsive design
- Interactive animations
- Comprehensive project documentation
- API endpoints for techniques and applications
- Beautiful UI/UX

## 🐛 Troubleshooting

### Issue: "spaCy model not found"
```bash
python -m spacy download en_core_web_sm
```

### Issue: "CUDA/GPU errors"
- The system automatically uses CPU if GPU is unavailable
- This is normal and will work, just slower
- Transformer models will run on CPU by default

### Issue: "Module not found"
```bash
pip install -r requirements.txt
```

### Issue: "Transformers models not loading"
- Models are downloaded automatically on first use
- Requires internet connection for initial download
- Models are cached locally after first download
- Check your internet connection and disk space

### Issue: "Memory errors with large conversations"
- Use smaller conversation chunks
- Close other applications to free memory
- Consider using CPU instead of GPU if memory is limited

### Issue: "Slow processing"
- First run is slower (model downloading)
- Large conversations take more time
- Consider using smaller models or CPU mode
- Enable GPU if available for faster processing

## 📊 Performance

- **Small conversations** (< 50 turns): ~5-10 seconds
- **Medium conversations** (50-200 turns): ~15-30 seconds
- **Large conversations** (200+ turns): ~30-60 seconds

Processing time depends on:
- Conversation length
- Number of speakers
- Available hardware (CPU/GPU)
- Model loading time (first run)

## 🔒 Security & Privacy

- **No API Keys Required**: All models run locally
- **No Data Transmission**: All processing happens on your machine
- **Privacy-First**: Conversations are never sent to external servers
- **Offline Capable**: Works without internet after initial setup

## 🛠️ Development

### Running Tests
```bash
python test_installation.py
```

### Code Structure
- **Modular Design**: Each analysis module is independent
- **Graceful Degradation**: Falls back to rule-based methods if models unavailable
- **Error Handling**: Comprehensive try-except blocks
- **Caching**: Results cached in Streamlit session state

### Adding New Features
1. Create new module in `src/`
2. Import in `dashboard.py`
3. Add visualization in appropriate tab
4. Update this README

## 📚 Additional Resources

### Sample Data
- Sample conversation included in `data/sample_conversation.txt`
- Format: `Speaker: Text` (one turn per line)

### Jupyter Notebooks
- `notebooks/analysis.ipynb`: Exploratory analysis examples
- Great for understanding the codebase

### API Endpoints (Website)
- `GET /api/health`: Health check
- `GET /api/techniques`: NLP techniques data
- `GET /api/applications`: Applications data
- `GET /api/stats`: Project statistics

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **Hugging Face**: For transformer models and the transformers library
- **spaCy**: For NLP pipeline and models
- **NetworkX**: For graph analysis capabilities
- **Streamlit**: For the interactive dashboard framework
- **Plotly**: For beautiful interactive visualizations

## 📧 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Check existing issues for solutions
- Review the troubleshooting section above

## 🎯 Key Innovation

This project is unique because it **combines multiple NLP techniques** to provide comprehensive conversation analysis:

1. **Beyond Sentiment**: Not just positive/negative, but specific emotions and their flow
2. **Beyond Classification**: Power dynamics, influence networks, cognitive load
3. **Beyond Static Analysis**: Temporal tracking, trajectory analysis, cascade detection
4. **Beyond Text**: Graph analysis, network metrics, relationship mapping

This makes it valuable for **real-world applications** where understanding conversation dynamics matters more than simple sentiment scores.

---

**Built with ❤️ for advanced conversation analysis**

*Last updated: 2024*
