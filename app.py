"""
Insurance Document Classifier - Enhanced Streamlit Application
Fixed version with corrected CSS and removed balloon effect
"""

import streamlit as st
from pathlib import Path
import time
from datetime import datetime
import pandas as pd

from config.logging_config import configure_logging
from src.utils.logger import get_logger, create_log_entry, save_classification_log
from src.utils.validators import validate_pdf_file
from src.utils.metrics import (
    to_percentage,
    calculate_confidence_level,
    format_time,
)
from src.extraction.ocr_engine import extract_with_fallback
from src.preprocessing.text_cleaner import advanced_clean
from src.classification.ensemble import ensemble_classify, EnsembleResult
from src.classification.embedding_classifier import load_category_index
from src.models.model_loader import load_config

# Configure logging
configure_logging()
logger = get_logger(__name__)

# Page configuration
st.set_page_config(
    page_title="Insurance Document Classifier",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Fixed and optimized CSS
st.markdown("""
    <style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    .main {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Header */
    .main-header {
        text-align: center;
        padding: 2rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 10px 30px rgba(0,0,0,0.2);
    }
    
    .main-header h1 {
        color: white;
        font-size: 2.5rem;
        font-weight: 700;
        margin: 0;
    }
    
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.1rem;
        margin: 0.5rem 0 0 0;
    }
    
    /* Result Card */
    .result-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2.5rem;
        border-radius: 20px;
        box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
        margin: 2rem 0;
    }
    
    .result-card h1 {
        margin: 0.5rem 0;
        font-size: 2.5rem;
    }
    
    .result-card h2 {
        margin: 0;
        font-size: 1.5rem;
        opacity: 0.9;
    }
    
    .result-card p {
        font-size: 1.2rem;
        margin: 0.5rem 0;
        opacity: 0.95;
    }
    
    /* Component Cards */
    .component-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.1);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .component-card h4 {
        margin: 0 0 0.5rem 0;
        color: #2c3e50;
    }
    
    .component-card p {
        margin: 0.5rem 0;
        color: #6c757d;
    }
    
    /* Metric Cards */
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 5px 15px rgba(0,0,0,0.08);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
    }
    
    .metric-card h4 {
        margin: 0 0 0.5rem 0;
        color: #667eea;
        font-size: 1rem;
    }
    
    .metric-card p {
        margin: 0;
        color: #6c757d;
        font-size: 0.9rem;
    }
    
    /* Progress Bar */
    .stProgress > div > div > div > div {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 5px 20px rgba(102, 126, 234, 0.4);
    }
    
    /* Sidebar */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #667eea 0%, #764ba2 100%);
    }
    
    section[data-testid="stSidebar"] * {
        color: white !important;
    }
    
    section[data-testid="stSidebar"] .stMarkdown {
        color: white !important;
    }
    
    /* Stats */
    .stat-number {
        font-size: 2.5rem;
        font-weight: 700;
        color: white;
        text-align: center;
    }
    
    .stat-label {
        color: rgba(255,255,255,0.8);
        text-align: center;
        font-size: 0.9rem;
    }
    
    /* Footer */
    .footer {
        text-align: center;
        padding: 2rem;
        margin-top: 3rem;
        background: white;
        border-radius: 15px;
        box-shadow: 0 -5px 15px rgba(0,0,0,0.05);
    }
    
    .footer p {
        color: #6c757d;
        margin: 0.5rem 0;
    }
    
    /* File Uploader */
    section[data-testid="stFileUploader"] {
        background: white;
        border-radius: 15px;
        padding: 2rem;
        border: 2px dashed #667eea;
    }
    
    /* Expander */
    .streamlit-expanderHeader {
        background: white;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if "classification_history" not in st.session_state:
        st.session_state.classification_history = []
    if "models_loaded" not in st.session_state:
        st.session_state.models_loaded = False
    if "total_documents" not in st.session_state:
        st.session_state.total_documents = 0
    if "avg_confidence" not in st.session_state:
        st.session_state.avg_confidence = 0.0


def load_models_once():
    """Load models once and cache in session state."""
    if not st.session_state.models_loaded:
        with st.spinner("🔄 Loading AI models..."):
            try:
                cfg = load_config()
                
                index_path = Path("data/embeddings/category_vectors.index")
                mapping_path = Path("data/embeddings/id_to_label.yaml")
                
                if index_path.exists() and mapping_path.exists():
                    load_category_index(index_path, mapping_path)
                    logger.info("FAISS index loaded")
                else:
                    st.warning("⚠️ Embedding index not found. Run `python scripts/generate_embeddings.py`")
                
                st.session_state.models_loaded = True
                st.success("✅ Models loaded successfully!")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"❌ Failed to load models: {str(e)}")
                logger.error(f"Model loading failed: {str(e)}")


def display_header():
    """Display application header."""
    st.markdown("""
        <div class="main-header">
            <h1>🤖 Insurance Document Classifier</h1>
            <p>AI-Powered • Zero-Shot Learning • Real-time Classification</p>
        </div>
    """, unsafe_allow_html=True)


def display_sidebar():
    """Display sidebar with settings."""
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        
        try:
            cfg = load_config()
            classification_cfg = cfg.get("classification", {})
        except:
            classification_cfg = {}
        
        # Confidence threshold
        min_confidence = st.slider(
            "Confidence Threshold",
            min_value=0.0,
            max_value=1.0,
            value=classification_cfg.get("confidence_threshold", 0.5),
            step=0.05,
            help="Predictions below this will be marked as 'Uncertain'"
        )
        
        st.markdown("---")
        
        # Ensemble weights
        st.markdown("#### Ensemble Weights")
        weights = classification_cfg.get("ensemble_weights", {})
        
        w_zero_shot = st.slider(
            "Zero-Shot",
            0.0, 1.0,
            value=weights.get("zero_shot", 0.6),
            step=0.05
        )
        
        w_embed = st.slider(
            "Embedding",
            0.0, 1.0,
            value=weights.get("embedding", 0.4),
            step=0.05
        )
        
        st.markdown("---")
        
        # Statistics
        st.markdown("### 📊 Statistics")
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown(f"""
                <div class='stat-number'>{st.session_state.total_documents}</div>
                <div class='stat-label'>Documents</div>
            """, unsafe_allow_html=True)
        
        with col2:
            avg_conf = st.session_state.avg_confidence
            st.markdown(f"""
                <div class='stat-number'>{avg_conf:.0f}%</div>
                <div class='stat-label'>Avg Confidence</div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Categories
        st.markdown("### 📋 Categories")
        labels = classification_cfg.get("labels", [])
        for label in labels:
            st.markdown(f"- {label}")
        
        return min_confidence, w_zero_shot, w_embed


def process_document(uploaded_file, min_confidence, w_zero_shot, w_embed):
    """Process uploaded document."""
    
    temp_dir = Path("data/input")
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / uploaded_file.name
    
    with open(temp_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    is_valid, error = validate_pdf_file(temp_path)
    if not is_valid:
        st.error(f"❌ {error}")
        return None
    
    # Progress tracking
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    start_time = time.time()
    
    # Extract
    status_text.text("📄 Extracting text...")
    progress_bar.progress(30)
    
    try:
        text = extract_with_fallback(temp_path)
        extraction_time = time.time() - start_time
        
        if not text or len(text.strip()) < 50:
            st.error("❌ Insufficient text extracted")
            return None
    except Exception as e:
        st.error(f"❌ Extraction failed: {str(e)}")
        return None
    
    # Clean
    status_text.text("🧹 Preprocessing...")
    progress_bar.progress(50)
    cleaned_text = advanced_clean(text)
    
    # Classify
    status_text.text("🤖 Classifying...")
    progress_bar.progress(70)
    
    try:
        cfg = load_config()
        classification_cfg = cfg.get("classification", {})
        
        labels = classification_cfg.get("labels", [])
        zero_shot_model = classification_cfg.get("zero_shot_model")
        embedding_model = classification_cfg.get("embedding_model")
        use_gpu = classification_cfg.get("use_gpu", False)
        
        classification_start = time.time()
        
        result: EnsembleResult = ensemble_classify(
            cleaned_text,
            labels,
            zero_shot_model=zero_shot_model,
            embedding_model=embedding_model,
            w_zero_shot=w_zero_shot,
            w_embed=w_embed,
            min_conf=min_confidence,
            use_gpu=use_gpu,
            categories_path="config/categories.yaml"
        )
        
        classification_time = time.time() - classification_start
    except Exception as e:
        st.error(f"❌ Classification failed: {str(e)}")
        return None
    
    total_time = time.time() - start_time
    progress_bar.progress(100)
    status_text.text("✅ Complete!")
    time.sleep(0.5)
    progress_bar.empty()
    status_text.empty()
    
    # Create result
    result_dict = {
        "filename": uploaded_file.name,
        "label": result.label,
        "confidence": result.confidence,
        "timestamp": datetime.now().isoformat(),
        "duration": total_time,
        "extraction_time": extraction_time,
        "classification_time": classification_time,
        "text_length": len(text),
        "zero_shot_label": result.zero_shot_label,
        "zero_shot_score": result.zero_shot_score,
        "embedding_label": result.embedding_label,
        "embedding_score": result.embedding_score,
        "heuristic_label": result.heuristic_label,
        "heuristic_score": result.heuristic_score,
        "text_preview": cleaned_text[:500]
    }
    
    # Update stats
    st.session_state.total_documents += 1
    if result.confidence > 0:
        all_confidences = [r["confidence"] for r in st.session_state.classification_history]
        all_confidences.append(result.confidence)
        st.session_state.avg_confidence = (sum(all_confidences) / len(all_confidences)) * 100
    
    # Log
    log_entry = create_log_entry(
        uploaded_file.name,
        result.label,
        result.confidence,
        total_time
    )
    save_classification_log(log_entry)
    st.session_state.classification_history.append(result_dict)
    
    return result_dict


def display_result(result):
    """Display classification result."""
    
    confidence_level = calculate_confidence_level(result["confidence"])
    
    # Main result card
    st.markdown(f"""
        <div class="result-card">
            <h2>🎯 Classification Result</h2>
            <hr style='border: 1px solid rgba(255,255,255,0.3); margin: 1.5rem 0;'>
            <h1>{result['label']}</h1>
            <p>Confidence: {to_percentage(result['confidence'])}% • {confidence_level}</p>
        </div>
    """, unsafe_allow_html=True)
    
    # Metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("⚡ Total Time", format_time(result["duration"]))
    
    with col2:
        st.metric("📝 Text Length", f"{result['text_length']:,} chars")
    
    with col3:
        st.metric("🔍 Extraction", format_time(result["extraction_time"]))
    
    with col4:
        st.metric("🤖 Classification", format_time(result["classification_time"]))
    
    st.markdown("---")
    
    # Component details
    st.markdown("### 🔍 Component Predictions")
    
    col1, col2, col3 = st.columns(3)
    
    components = [
        ("Zero-Shot", result.get("zero_shot_label"), result.get("zero_shot_score", 0), "🎯"),
        ("Embedding", result.get("embedding_label"), result.get("embedding_score", 0), "🔍"),
        ("Heuristic", result.get("heuristic_label"), result.get("heuristic_score", 0), "📝")
    ]
    
    for col, (name, label, score, emoji) in zip([col1, col2, col3], components):
        with col:
            if label and score > 0:
                st.markdown(f"""
                    <div class="component-card">
                        <h4>{emoji} {name}</h4>
                        <p style='font-size: 1.3rem; font-weight: 600; color: #667eea;'>{label}</p>
                        <p style='margin-top: 0.5rem;'>{to_percentage(score)}% confidence</p>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="component-card" style='opacity: 0.6;'>
                        <h4>{emoji} {name}</h4>
                        <p>No strong match</p>
                    </div>
                """, unsafe_allow_html=True)
    
    # Text preview
    with st.expander("📖 Extracted Text Preview"):
        st.text_area(
            "First 500 characters",
            result.get("text_preview", ""),
            height=200,
            disabled=True
        )
    
    # Download
    st.markdown("---")
    st.markdown("### 💾 Export Results")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        import json
        json_str = json.dumps(result, indent=2)
        st.download_button(
            "📄 Download JSON",
            json_str,
            file_name=f"result_{result['filename']}.json",
            mime="application/json",
            use_container_width=True
        )
    
    with col2:
        df = pd.DataFrame([{
            "Filename": result["filename"],
            "Label": result["label"],
            "Confidence": f"{to_percentage(result['confidence'])}%",
            "Duration": format_time(result["duration"])
        }])
        csv = df.to_csv(index=False)
        st.download_button(
            "📊 Download CSV",
            csv,
            file_name=f"result_{result['filename']}.csv",
            mime="text/csv",
            use_container_width=True
        )
    
    with col3:
        report = f"""CLASSIFICATION REPORT
{'='*40}

Document: {result['filename']}
Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

PREDICTION
Label: {result['label']}
Confidence: {to_percentage(result['confidence'])}%
Level: {confidence_level}

COMPONENT SCORES
Zero-Shot: {result.get('zero_shot_label', 'N/A')} ({to_percentage(result.get('zero_shot_score', 0))}%)
Embedding: {result.get('embedding_label', 'N/A')} ({to_percentage(result.get('embedding_score', 0))}%)
Heuristic: {result.get('heuristic_label', 'N/A') if result.get('heuristic_label') else 'No match'}

PERFORMANCE
Total: {format_time(result['duration'])}
Extraction: {format_time(result['extraction_time'])}
Classification: {format_time(result['classification_time'])}
Text Length: {result['text_length']} chars
"""
        st.download_button(
            "📝 Download Report",
            report,
            file_name=f"report_{result['filename']}.txt",
            mime="text/plain",
            use_container_width=True
        )


def display_features():
    """Display features showcase."""
    st.markdown("### 🎯 Supported Document Types")
    
    col1, col2 = st.columns(2)
    
    features = [
        ("📝 Claim Forms", "Insurance claim submissions"),
        ("💰 Invoices", "Billing documents"),
        ("📄 Policy Documents", "Insurance policies"),
        ("🔍 Inspection Reports", "Property assessments"),
        ("✉️ Correspondence", "Letters and emails"),
        ("📎 Mixed Documents", "Multi-page files")
    ]
    
    for i, (title, desc) in enumerate(features):
        with col1 if i % 2 == 0 else col2:
            st.markdown(f"""
                <div class="metric-card">
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
            """, unsafe_allow_html=True)


def main():
    """Main application."""
    
    initialize_session_state()
    display_header()
    min_confidence, w_zero_shot, w_embed = display_sidebar()
    
    # Load models
    load_models_once()
    
    # Upload section
    st.markdown("### 📤 Upload Document")
    
    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload an insurance document for classification"
    )
    
    if uploaded_file is not None:
        file_size_mb = uploaded_file.size / (1024 * 1024)
        st.success(f"✅ {uploaded_file.name} ({file_size_mb:.2f} MB)")
        
        col1, col2, col3 = st.columns([2, 1, 3])
        
        with col1:
            classify_button = st.button("🚀 Classify", type="primary", use_container_width=True)
        
        with col2:
            if st.button("🗑️ Clear", use_container_width=True):
                st.rerun()
        
        if classify_button:
            st.markdown("---")
            result = process_document(uploaded_file, min_confidence, w_zero_shot, w_embed)
            
            if result:
                st.markdown("---")
                display_result(result)
    
    else:
        st.info("👆 Upload a PDF to get started")
        display_features()
    
    # Footer
    st.markdown("""
        <div class="footer">
            <p><strong>Insurance Document Classifier v1.0</strong></p>
            <p>Built with ❤️ using Streamlit • Powered by Transformers</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
