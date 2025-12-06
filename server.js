const express = require('express');
const path = require('path');
const cors = require('cors');

const app = express();
const PORT = process.env.PORT || 3000;

// Middleware
app.use(cors());
app.use(express.json());
app.use(express.urlencoded({ extended: true }));

// Serve static files from public directory
app.use(express.static(path.join(__dirname, 'public')));

// API Routes
app.get('/api/health', (req, res) => {
    res.json({ 
        status: 'ok', 
        message: 'NLP Conversation Analyzer API is running',
        timestamp: new Date().toISOString()
    });
});

// Get NLP techniques data
app.get('/api/techniques', (req, res) => {
    const techniques = {
        transformer: [
            {
                id: 1,
                name: 'Transformer Emotion Detection',
                model: 'j-hartmann/emotion-english-distilroberta-base',
                description: 'Fine-tuned RoBERTa model for emotion classification',
                features: [
                    'Pre-trained transformer pipeline',
                    'Context-aware emotion detection',
                    'Fallback keyword-based detection'
                ]
            },
            {
                id: 2,
                name: 'Text Classification',
                model: 'RoBERTa Sequence Classification',
                description: 'Transformer-based classification using RoBERTa encoder',
                features: [
                    'Encodes text using transformer',
                    'Classification head outputs probabilities',
                    'Context-aware predictions'
                ]
            }
        ],
        'nlp-core': [
            {
                id: 3,
                name: 'Named Entity Recognition',
                model: 'spaCy en_core_web_sm',
                description: 'Statistical NER with linguistic features',
                features: [
                    'Tokenizes and tags text',
                    'Identifies entity boundaries',
                    'Classifies entity types'
                ]
            },
            {
                id: 4,
                name: 'POS Tagging',
                model: 'Statistical Tagger',
                description: 'Assigns grammatical tags using context window',
                features: [
                    'Context-based disambiguation',
                    'Keyword extraction support',
                    'Technical term identification'
                ]
            },
            {
                id: 5,
                name: 'Dependency Parsing',
                model: 'Transition-based Parser',
                description: 'Builds syntactic tree structure with dependency relationships',
                features: [
                    'Syntactic tree construction',
                    'Passive voice detection',
                    'Complexity analysis'
                ]
            },
            {
                id: 6,
                name: 'Keyword Extraction',
                model: 'POS-based, Frequency-based',
                description: 'Extracts important keywords using POS filtering',
                features: [
                    'POS-based filtering',
                    'Stop word removal',
                    'Lemmatized keywords'
                ]
            }
        ],
        analysis: [
            {
                id: 7,
                name: 'Text Readability Analysis',
                model: 'Flesch, SMOG, Flesch-Kincaid',
                description: 'Calculates readability scores using syllable counts',
                features: [
                    'Multiple readability metrics',
                    'Syllable counting',
                    'Reading difficulty estimation'
                ]
            },
            {
                id: 8,
                name: 'Lexical Diversity',
                model: 'Type-Token Ratio (TTR)',
                description: 'Measures vocabulary richness',
                features: [
                    'Unique word counting',
                    'Vocabulary richness measurement',
                    'Complexity indication'
                ]
            },
            {
                id: 9,
                name: 'Syntactic Complexity',
                model: 'Structure Detection',
                description: 'Detects complex grammatical structures',
                features: [
                    'Subordinate clause counting',
                    'Passive voice detection',
                    'Sentence complexity measurement'
                ]
            },
            {
                id: 10,
                name: 'Topic Shift Detection',
                model: 'Pattern-based Detection',
                description: 'Identifies topic changes using keyword comparison',
                features: [
                    'Transition keyword detection',
                    'Conversation flow monitoring',
                    'Topic introduction tracking'
                ]
            },
            {
                id: 11,
                name: 'Interruption Detection',
                model: 'Temporal & Linguistic Analysis',
                description: 'Detects interruptions using response time analysis',
                features: [
                    'Response time measurement',
                    'Interruption keyword detection',
                    'Turn-taking pattern analysis'
                ]
            },
            {
                id: 12,
                name: 'Temporal Sequence Analysis',
                model: 'Trajectory Tracking',
                description: 'Tracks emotions across conversation turns',
                features: [
                    'Emotion trajectory tracking',
                    'Cascade detection',
                    'Temporal pattern analysis'
                ]
            }
        ],
        network: [
            {
                id: 13,
                name: 'Graph-Based Network Analysis',
                model: 'NetworkX',
                description: 'Social network analysis using directed graphs',
                features: [
                    'Directed graph construction',
                    'Centrality metrics calculation',
                    'Community detection'
                ]
            },
            {
                id: 14,
                name: 'Semantic Similarity',
                model: 'Emotion Category Grouping',
                description: 'Compares emotions by grouping into categories',
                features: [
                    'Emotion category grouping',
                    'Emotion matching detection',
                    'Contagion analysis support'
                ]
            }
        ]
    };
    
    res.json(techniques);
});

// Get applications data
app.get('/api/applications', (req, res) => {
    const applications = [
        {
            id: 1,
            icon: '👥',
            title: 'Human Resources',
            category: 'Meeting Effectiveness & Leadership Assessment',
            features: [
                'Meeting quality analysis',
                'Leadership influence measurement',
                'Team dynamics evaluation'
            ]
        },
        {
            id: 2,
            icon: '🎧',
            title: 'Customer Service',
            category: 'Agent Performance & Satisfaction',
            features: [
                'Agent effectiveness analysis',
                'Customer satisfaction prediction',
                'Conversation quality assessment'
            ]
        },
        {
            id: 3,
            icon: '🎓',
            title: 'Education',
            category: 'Student Engagement & Learning',
            features: [
                'Student engagement analysis',
                'Discussion quality assessment',
                'Peer interaction analysis'
            ]
        },
        {
            id: 4,
            icon: '🏥',
            title: 'Healthcare',
            category: 'Therapy & Patient Communication',
            features: [
                'Therapeutic session analysis',
                'Group therapy assessment',
                'Patient-provider communication'
            ]
        },
        {
            id: 5,
            icon: '💼',
            title: 'Business',
            category: 'Negotiations & Sales',
            features: [
                'Negotiation analysis',
                'Sales conversation optimization',
                'Board meeting analysis'
            ]
        },
        {
            id: 6,
            icon: '📺',
            title: 'Media & Communication',
            category: 'Interviews & Debates',
            features: [
                'Interview analysis',
                'Debate dynamics',
                'Podcast/radio show analysis'
            ]
        }
    ];
    
    res.json(applications);
});

// Get project statistics
app.get('/api/stats', (req, res) => {
    res.json({
        techniques: 18,
        applications: 10,
        dimensions: 5,
        technologies: ['Transformers', 'NetworkX', 'spaCy', 'Streamlit']
    });
});

// Dashboard route (redirects to Streamlit if running, or shows info)
app.get('/dashboard', (req, res) => {
    // In production, this could redirect to the Streamlit app
    // For now, return info about the dashboard
    res.json({
        message: 'Dashboard is available via Streamlit',
        url: 'http://localhost:8501',
        command: 'streamlit run dashboard.py'
    });
});

// 404 handler
app.use((req, res) => {
    res.status(404).sendFile(path.join(__dirname, 'public', 'index.html'));
});

// Error handler
app.use((err, req, res, next) => {
    console.error(err.stack);
    res.status(500).json({
        error: 'Something went wrong!',
        message: process.env.NODE_ENV === 'development' ? err.message : 'Internal server error'
    });
});

// Start server
app.listen(PORT, () => {
    console.log(`
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   💬 NLP Conversation Analyzer - Web Server             ║
║                                                          ║
║   Server running on: http://localhost:${PORT}              ║
║   Environment: ${process.env.NODE_ENV || 'development'}                    ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
    `);
});

module.exports = app;

