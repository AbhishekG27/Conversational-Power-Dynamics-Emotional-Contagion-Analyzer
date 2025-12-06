// ===================================
// Navigation
// ===================================
const hamburger = document.querySelector('.hamburger');
const navMenu = document.querySelector('.nav-menu');
const navLinks = document.querySelectorAll('.nav-link');

hamburger?.addEventListener('click', () => {
    navMenu.classList.toggle('active');
    hamburger.classList.toggle('active');
});

navLinks.forEach(link => {
    link.addEventListener('click', () => {
        navMenu.classList.remove('active');
    });
});

// Active nav link on scroll
const sections = document.querySelectorAll('section[id]');

function scrollActive() {
    const scrollY = window.pageYOffset;

    sections.forEach(section => {
        const sectionHeight = section.offsetHeight;
        const sectionTop = section.offsetTop - 100;
        const sectionId = section.getAttribute('id');
        const navLink = document.querySelector(`.nav-link[href="#${sectionId}"]`);

        if (scrollY > sectionTop && scrollY <= sectionTop + sectionHeight) {
            navLink?.classList.add('active');
        } else {
            navLink?.classList.remove('active');
        }
    });
}

window.addEventListener('scroll', scrollActive);

// ===================================
// Tab Switching
// ===================================
const tabButtons = document.querySelectorAll('.tab-btn');
const tabPanes = document.querySelectorAll('.tab-pane');

tabButtons.forEach(button => {
    button.addEventListener('click', () => {
        const targetTab = button.getAttribute('data-tab');

        // Remove active class from all buttons and panes
        tabButtons.forEach(btn => btn.classList.remove('active'));
        tabPanes.forEach(pane => pane.classList.remove('active'));

        // Add active class to clicked button and corresponding pane
        button.classList.add('active');
        document.getElementById(targetTab)?.classList.add('active');
    });
});

// ===================================
// Counter Animation
// ===================================
function animateCounter(element, target, duration = 2000) {
    let start = 0;
    const increment = target / (duration / 16);
    
    const timer = setInterval(() => {
        start += increment;
        if (start >= target) {
            element.textContent = Math.floor(target);
            clearInterval(timer);
        } else {
            element.textContent = Math.floor(start);
        }
    }, 16);
}

// Observe stat numbers
const statNumbers = document.querySelectorAll('.stat-number');
const observerOptions = {
    threshold: 0.5,
    rootMargin: '0px'
};

const statsObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            const target = parseInt(entry.target.getAttribute('data-target'));
            animateCounter(entry.target, target);
            statsObserver.unobserve(entry.target);
        }
    });
}, observerOptions);

statNumbers.forEach(stat => {
    statsObserver.observe(stat);
});

// ===================================
// Scroll Animations (AOS)
// ===================================
const aosObserver = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
        if (entry.isIntersecting) {
            entry.target.classList.add('aos-animate');
        }
    });
}, {
    threshold: 0.1,
    rootMargin: '0px 0px -100px 0px'
});

document.querySelectorAll('[data-aos]').forEach(el => {
    aosObserver.observe(el);
});

// ===================================
// Smooth Scroll for Anchor Links
// ===================================
document.querySelectorAll('a[href^="#"]').forEach(anchor => {
    anchor.addEventListener('click', function (e) {
        e.preventDefault();
        const target = document.querySelector(this.getAttribute('href'));
        if (target) {
            const offsetTop = target.offsetTop - 80;
            window.scrollTo({
                top: offsetTop,
                behavior: 'smooth'
            });
        }
    });
});

// ===================================
// Parallax Effect for Hero
// ===================================
window.addEventListener('scroll', () => {
    const scrolled = window.pageYOffset;
    const hero = document.querySelector('.hero');
    if (hero) {
        const orbs = hero.querySelectorAll('.gradient-orb');
        orbs.forEach((orb, index) => {
            const speed = 0.5 + (index * 0.1);
            orb.style.transform = `translateY(${scrolled * speed}px)`;
        });
    }
});

// ===================================
// Dynamic Tab Content Loading
// ===================================
// This could be extended to load content dynamically from the backend
// For now, all content is in the HTML

// ===================================
// Form Handling (if demo form is added)
// ===================================
// Example: Handle demo form submission
const demoForm = document.querySelector('#demo-form');
if (demoForm) {
    demoForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        // Handle form submission
        // Could send to backend API
    });
}

// ===================================
// Performance Optimization
// ===================================
// Lazy load images if any are added
if ('IntersectionObserver' in window) {
    const imageObserver = new IntersectionObserver((entries, observer) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                const img = entry.target;
                if (img.dataset.src) {
                    img.src = img.dataset.src;
                    img.removeAttribute('data-src');
                    imageObserver.unobserve(img);
                }
            }
        });
    });

    document.querySelectorAll('img[data-src]').forEach(img => {
        imageObserver.observe(img);
    });
}

// ===================================
// Graph Tab Switching
// ===================================
const graphTabButtons = document.querySelectorAll('.graph-tab-btn');
const graphTabPanes = document.querySelectorAll('.graph-tab-pane');

graphTabButtons.forEach(button => {
    button.addEventListener('click', () => {
        const targetTab = button.getAttribute('data-graph-tab');
        
        // Remove active class from all buttons and panes
        graphTabButtons.forEach(btn => btn.classList.remove('active'));
        graphTabPanes.forEach(pane => pane.classList.remove('active'));
        
        // Add active class to clicked button and corresponding pane
        button.classList.add('active');
        const targetPane = document.getElementById(`${targetTab}-graphs`);
        if (targetPane) {
            targetPane.classList.add('active');
            // Initialize graphs when tab becomes active
            initializeGraphs(targetTab);
        }
    });
});

// ===================================
// Sample Graphs Creation
// ===================================
function initializeGraphs(tabName) {
    switch(tabName) {
        case 'power':
            createPowerBarChart();
            createPowerHeatmap();
            break;
        case 'emotions':
            createEmotionPieChart();
            createEmotionLineChart();
            createContagionHeatmap();
            break;
        case 'cognitive':
            createCognitiveLineChart();
            createCognitiveBarChart();
            break;
        case 'network':
            createNetworkGraph();
            break;
        case 'overview':
            createSpeakingTimePie();
            createWordsBarChart();
            break;
    }
}

// Power Dynamics - Bar Chart
function createPowerBarChart() {
    const data = [{
        x: ['Alice', 'Bob', 'Charlie', 'Diana'],
        y: [0.75, 0.45, 0.35, 0.28],
        type: 'bar',
        marker: {
            color: ['#4a90e2', '#7b68ee', '#ff6b6b', '#f39c12'],
            line: { width: 2, color: '#fff' }
        }
    }];
    
    const layout = {
        title: { text: 'Power Scores by Speaker', font: { size: 18 } },
        xaxis: { title: 'Speaker' },
        yaxis: { title: 'Power Score', range: [0, 1] },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 60, r: 30 }
    };
    
    Plotly.newPlot('power-bar-chart', data, layout, { responsive: true });
}

// Power Dynamics - Heatmap
function createPowerHeatmap() {
    const speakers = ['Alice', 'Bob', 'Charlie', 'Diana'];
    const timeWindows = ['0-5', '5-10', '10-15', '15-20', '20-25'];
    
    const z = [
        [0.8, 0.7, 0.6, 0.5, 0.4],
        [0.3, 0.4, 0.5, 0.4, 0.3],
        [0.2, 0.3, 0.4, 0.3, 0.2],
        [0.1, 0.2, 0.3, 0.2, 0.1]
    ];
    
    const data = [{
        z: z,
        x: timeWindows,
        y: speakers,
        type: 'heatmap',
        colorscale: 'YlOrRd',
        showscale: true
    }];
    
    const layout = {
        title: { text: 'Power Dynamics Over Time', font: { size: 18 } },
        xaxis: { title: 'Time Window' },
        yaxis: { title: 'Speaker' },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 80, r: 30 }
    };
    
    Plotly.newPlot('power-heatmap', data, layout, { responsive: true });
}

// Emotions - Pie Chart
function createEmotionPieChart() {
    const data = [{
        values: [35, 20, 15, 10, 8, 7, 5],
        labels: ['Joy', 'Neutral', 'Surprise', 'Sadness', 'Anger', 'Fear', 'Disgust'],
        type: 'pie',
        marker: {
            colors: ['#2ecc71', '#95a5a6', '#3498db', '#9b59b6', '#e74c3c', '#f39c12', '#1abc9c']
        },
        textinfo: 'label+percent',
        textposition: 'outside'
    }];
    
    const layout = {
        title: { text: 'Emotion Distribution', font: { size: 18 } },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 50, r: 50 }
    };
    
    Plotly.newPlot('emotion-pie-chart', data, layout, { responsive: true });
}

// Emotions - Line Chart
function createEmotionLineChart() {
    const turns = Array.from({ length: 20 }, (_, i) => i + 1);
    
    const data = [
        {
            x: turns,
            y: [0, 0.2, 0.3, 0.5, 0.4, 0.6, 0.7, 0.5, 0.6, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.2, 0.3, 0.4],
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Alice',
            line: { color: '#4a90e2', width: 3 }
        },
        {
            x: turns,
            y: [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1],
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Bob',
            line: { color: '#7b68ee', width: 3 }
        },
        {
            x: turns,
            y: [0, 0.3, 0.2, 0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0.2, 0.3],
            type: 'scatter',
            mode: 'lines+markers',
            name: 'Charlie',
            line: { color: '#ff6b6b', width: 3 }
        }
    ];
    
    const layout = {
        title: { text: 'Emotion Trajectory Over Time', font: { size: 18 } },
        xaxis: { title: 'Turn ID' },
        yaxis: { title: 'Emotion Shift' },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 60, r: 30 },
        legend: { x: 0, y: 1 }
    };
    
    Plotly.newPlot('emotion-line-chart', data, layout, { responsive: true });
}

// Emotions - Contagion Heatmap
function createContagionHeatmap() {
    const speakers = ['Alice', 'Bob', 'Charlie', 'Diana'];
    
    const z = [
        [0.0, 0.6, 0.3, 0.2],
        [0.4, 0.0, 0.5, 0.3],
        [0.2, 0.4, 0.0, 0.1],
        [0.1, 0.2, 0.1, 0.0]
    ];
    
    const data = [{
        z: z,
        x: speakers,
        y: speakers,
        type: 'heatmap',
        colorscale: 'Reds',
        showscale: true,
        text: z.map(row => row.map(val => val.toFixed(2))),
        texttemplate: '%{text}',
        textfont: { size: 12, color: 'white' }
    }];
    
    const layout = {
        title: { text: 'Emotional Contagion Matrix', font: { size: 18 } },
        xaxis: { title: 'Influencer' },
        yaxis: { title: 'Influenced' },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 80, r: 30 }
    };
    
    Plotly.newPlot('contagion-heatmap', data, layout, { responsive: true });
}

// Cognitive Load - Line Chart
function createCognitiveLineChart() {
    const timeWindows = Array.from({ length: 15 }, (_, i) => i + 1);
    
    const data = [{
        x: timeWindows,
        y: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.75, 0.65, 0.7, 0.8, 0.75, 0.6, 0.5, 0.4, 0.3],
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Average Cognitive Load',
        line: { color: '#f39c12', width: 3, shape: 'spline' },
        fill: 'tozeroy',
        fillcolor: 'rgba(243, 156, 18, 0.2)'
    }];
    
    const layout = {
        title: { text: 'Cognitive Load Over Time', font: { size: 18 } },
        xaxis: { title: 'Time Window' },
        yaxis: { title: 'Cognitive Load', range: [0, 1] },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 60, r: 30 }
    };
    
    Plotly.newPlot('cognitive-line-chart', data, layout, { responsive: true });
}

// Cognitive Load - Bar Chart
function createCognitiveBarChart() {
    const data = [{
        x: ['Alice', 'Bob', 'Charlie', 'Diana'],
        y: [0.65, 0.45, 0.55, 0.40],
        type: 'bar',
        marker: {
            color: ['#f39c12', '#e67e22', '#d35400', '#e74c3c'],
            line: { width: 2, color: '#fff' }
        }
    }];
    
    const layout = {
        title: { text: 'Average Cognitive Load by Speaker', font: { size: 18 } },
        xaxis: { title: 'Speaker' },
        yaxis: { title: 'Cognitive Load', range: [0, 1] },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 60, r: 30 }
    };
    
    Plotly.newPlot('cognitive-bar-chart', data, layout, { responsive: true });
}

// Network Graph
function createNetworkGraph() {
    // Create nodes
    const nodes = [
        { id: 'Alice', power: 0.75, x: 0, y: 0 },
        { id: 'Bob', power: 0.45, x: 1, y: 1 },
        { id: 'Charlie', power: 0.35, x: -1, y: 1 },
        { id: 'Diana', power: 0.28, x: 0, y: 2 }
    ];
    
    // Create edges (influence relationships)
    const edges = [
        { from: 'Alice', to: 'Bob', weight: 0.6 },
        { from: 'Alice', to: 'Charlie', weight: 0.3 },
        { from: 'Bob', to: 'Charlie', weight: 0.5 },
        { from: 'Alice', to: 'Diana', weight: 0.2 },
        { from: 'Bob', to: 'Diana', weight: 0.3 }
    ];
    
    // Create node traces
    const nodeTrace = {
        x: nodes.map(n => n.x),
        y: nodes.map(n => n.y),
        mode: 'markers+text',
        type: 'scatter',
        text: nodes.map(n => n.id),
        textposition: 'middle center',
        marker: {
            size: nodes.map(n => 20 + n.power * 40),
            color: nodes.map(n => n.power),
            colorscale: 'Blues',
            showscale: true,
            colorbar: { title: 'Power Score' },
            line: { width: 2, color: '#fff' }
        },
        hovertemplate: '<b>%{text}</b><br>Power: %{marker.color:.2f}<extra></extra>'
    };
    
    // Create edge traces
    const edgeTraces = edges.map(edge => {
        const fromNode = nodes.find(n => n.id === edge.from);
        const toNode = nodes.find(n => n.id === edge.to);
        return {
            x: [fromNode.x, toNode.x],
            y: [fromNode.y, toNode.y],
            mode: 'lines',
            type: 'scatter',
            line: {
                width: edge.weight * 5,
                color: 'rgba(100, 100, 100, 0.5)'
            },
            showlegend: false,
            hoverinfo: 'skip'
        };
    });
    
    const data = [...edgeTraces, nodeTrace];
    
    const layout = {
        title: { text: 'Influence Network Graph', font: { size: 18 } },
        xaxis: { showgrid: false, zeroline: false, showticklabels: false },
        yaxis: { showgrid: false, zeroline: false, showticklabels: false },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 50, r: 50 },
        hovermode: 'closest'
    };
    
    Plotly.newPlot('network-graph', data, layout, { responsive: true });
}

// Overview - Speaking Time Pie
function createSpeakingTimePie() {
    const data = [{
        values: [45, 25, 20, 10],
        labels: ['Alice', 'Bob', 'Charlie', 'Diana'],
        type: 'pie',
        marker: {
            colors: ['#4a90e2', '#7b68ee', '#ff6b6b', '#f39c12']
        },
        textinfo: 'label+percent',
        textposition: 'outside',
        hole: 0.4
    }];
    
    const layout = {
        title: { text: 'Speaking Time Distribution', font: { size: 18 } },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 50, r: 50 },
        showlegend: true
    };
    
    Plotly.newPlot('speaking-time-pie', data, layout, { responsive: true });
}

// Overview - Words Bar Chart
function createWordsBarChart() {
    const words = ['project', 'meeting', 'results', 'analysis', 'team', 'data', 'strategy', 'goals', 'performance', 'discussion'];
    const frequencies = [25, 22, 18, 15, 14, 12, 11, 10, 9, 8];
    
    const data = [{
        x: frequencies,
        y: words,
        type: 'bar',
        orientation: 'h',
        marker: {
            color: frequencies,
            colorscale: 'Blues',
            line: { width: 1, color: '#fff' }
        }
    }];
    
    const layout = {
        title: { text: 'Top 10 Important Words', font: { size: 18 } },
        xaxis: { title: 'Frequency' },
        yaxis: { title: 'Words' },
        plot_bgcolor: 'rgba(0,0,0,0)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        margin: { t: 50, b: 50, l: 100, r: 30 }
    };
    
    Plotly.newPlot('words-bar-chart', data, layout, { responsive: true });
}

// Initialize graphs when page loads (for the first active tab)
document.addEventListener('DOMContentLoaded', () => {
    const activeTab = document.querySelector('.graph-tab-btn.active');
    if (activeTab) {
        const tabName = activeTab.getAttribute('data-graph-tab');
        initializeGraphs(tabName);
    }
});

// ===================================
// Console Welcome Message
// ===================================
console.log('%c💬 NLP Conversation Analyzer', 'font-size: 20px; font-weight: bold; color: #4a90e2;');
console.log('%cAdvanced multi-dimensional conversation analysis', 'font-size: 12px; color: #7f8c8d;');
console.log('%cBuilt with ❤️ using modern web technologies', 'font-size: 10px; color: #7f8c8d;');

