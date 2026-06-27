import streamlit as st
import pickle
import json
import random

# Import model classes
from models import UnigramModel, BigramModel, TrigramModel

# Page configuration
st.set_page_config(
    page_title="BBC Urdu Article Generator",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for RTL and professional styling (dark theme compatible)
st.markdown("""
    <style>
    .urdu-text {
        direction: rtl;
        text-align: right;
        font-family: 'Jameel Noori Nastaleeq', 'Noto Nastaliq Urdu', 'Nafees Web Naskh', Arial;
        line-height: 2;
        font-size: 1.1rem;
    }
    
    /* Article container - dark theme compatible */
    .article-container {
        background-color: rgba(28, 131, 225, 0.1);
        padding: 2rem;
        border-radius: 10px;
        border-left: 4px solid #1e88e5;
        margin: 1rem 0;
    }
    
    /* Dark theme text color */
    .article-container .urdu-text {
        color: inherit;
    }
    
    .headline {
        direction: rtl;
        text-align: right;
        font-family: 'Jameel Noori Nastaleeq', 'Noto Nastaliq Urdu', 'Nafees Web Naskh', Arial;
        font-size: 1.3rem;
        font-weight: bold;
        color: #1e88e5;
        margin: 0.5rem 0;
    }
    
    .stats-badge {
        background-color: rgba(28, 131, 225, 0.2);
        padding: 0.5rem 1rem;
        border-radius: 5px;
        display: inline-block;
        margin: 0.5rem 0.5rem 0.5rem 0;
        font-size: 0.9rem;
        border: 1px solid rgba(28, 131, 225, 0.3);
    }
    
    .success-msg {
        background-color: rgba(40, 167, 69, 0.15);
        color: #28a745;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #28a745;
        margin: 1rem 0;
    }
    
    .info-box {
        background-color: rgba(255, 193, 7, 0.15);
        color: #ffc107;
        padding: 1rem;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    
    /* Seed preview box - dark theme compatible */
    .seed-preview {
        background-color: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        padding: 1rem;
        border-radius: 5px;
        margin-bottom: 1rem;
        direction: rtl;
        text-align: right;
        font-family: 'Jameel Noori Nastaleeq', 'Noto Nastaliq Urdu', 'Nafees Web Naskh', Arial;
        line-height: 1.8;
        font-size: 1.1rem;
    }
    
    .main-header {
        color: #1e88e5;
        font-size: 2.5rem;
        font-weight: bold;
        margin-bottom: 0.5rem;
    }
    
    .sub-header {
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .stButton > button {
        width: 100%;
        background-color: #1e88e5;
        color: white;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 5px;
        border: none;
        font-size: 1rem;
    }
    
    .stButton > button:hover {
        background-color: #1565c0;
    }
    
    /* Fix for text input in dark theme */
    .stTextInput > div > div > input {
        direction: rtl;
        text-align: right;
    }
    
    /* Remove white background artifacts */
    div[data-testid="stVerticalBlock"] > div:has(div.stMarkdown) {
        background-color: transparent;
    }
    
    /* Ensure proper contrast in dark mode */
    @media (prefers-color-scheme: dark) {
        .sub-header {
            color: #aaa;
        }
    }
    </style>
""", unsafe_allow_html=True)


class ArticleGenerator:
    """Urdu News Article Generator."""
    
    def __init__(self, bigram_model, trigram_model):
        self.bigram_model = bigram_model
        self.trigram_model = trigram_model
        self.sentence_endings = ['۔', '؟', '!']
    
    def validate_seed_prompt(self, seed_prompt):
        """Validate seed prompt (5-8 words)."""
        words = seed_prompt.strip().split()
        
        if len(words) < 5:
            return False, f"Seed must have at least 5 words (you have {len(words)})"
        if len(words) > 8:
            return False, f"Seed must have at most 8 words (you have {len(words)})"
        
        return True, "Valid seed"
    
    def is_sentence_end(self, word):
        """Check if word is sentence-ending punctuation."""
        return word in self.sentence_endings
    
    def generate_with_bigram(self, seed_prompt, min_words=200, target_words=250, max_words=300, min_sentences=5):
        """Generate article using Bigram model."""
        is_valid, message = self.validate_seed_prompt(seed_prompt)
        if not is_valid:
            return {'error': message}
        
        seed_words = seed_prompt.strip().split()
        generated_words = seed_words.copy()
        sentence_count = 0
        current_word = seed_words[-1]
        
        while len(generated_words) < max_words:
            next_word = self.bigram_model.generate_next_word(current_word)
            
            # Filter out <END> token — treat as sentence boundary, restart from <START>
            if next_word == self.bigram_model.end_token:
                if not self.is_sentence_end(generated_words[-1]):
                    generated_words.append('۔')
                sentence_count += 1
                if len(generated_words) >= min_words and sentence_count >= min_sentences:
                    break
                current_word = self.bigram_model.start_token
                continue
            
            # Skip <START> token in output
            if next_word == self.bigram_model.start_token:
                current_word = next_word
                continue
            
            generated_words.append(next_word)
            
            if self.is_sentence_end(next_word):
                sentence_count += 1
                
                if len(generated_words) >= min_words and sentence_count >= min_sentences:
                    break
                if len(generated_words) >= target_words and sentence_count >= min_sentences:
                    break
            
            current_word = next_word
            
            if len(generated_words) >= max_words - 1 and not self.is_sentence_end(next_word):
                generated_words.append('۔')
                sentence_count += 1
                break
        
        return {
            'text': ' '.join(generated_words),
            'word_count': len(generated_words),
            'sentence_count': sentence_count,
            'model': 'Bigram',
            'seed': seed_prompt
        }
    
    def generate_with_trigram(self, seed_prompt, min_words=200, target_words=250, max_words=300, min_sentences=5):
        """Generate article using Trigram model with backoff."""
        is_valid, message = self.validate_seed_prompt(seed_prompt)
        if not is_valid:
            return {'error': message}
        
        seed_words = seed_prompt.strip().split()
        generated_words = seed_words.copy()
        sentence_count = 0
        
        if len(seed_words) < 2:
            seed_words = [self.trigram_model.start_token] + seed_words
        
        w1 = seed_words[-2]
        w2 = seed_words[-1]
        
        while len(generated_words) < max_words:
            next_word = self.trigram_model.generate_next_word(w1, w2)
            
            # Filter out <END> token — treat as sentence boundary, restart from <START>
            if next_word == self.trigram_model.end_token:
                if not self.is_sentence_end(generated_words[-1]):
                    generated_words.append('۔')
                sentence_count += 1
                if len(generated_words) >= min_words and sentence_count >= min_sentences:
                    break
                w1 = self.trigram_model.start_token
                w2 = self.trigram_model.start_token
                continue
            
            # Skip <START> token in output
            if next_word == self.trigram_model.start_token:
                w1 = w2
                w2 = next_word
                continue
            
            generated_words.append(next_word)
            
            if self.is_sentence_end(next_word):
                sentence_count += 1
                
                if len(generated_words) >= min_words and sentence_count >= min_sentences:
                    break
                if len(generated_words) >= target_words and sentence_count >= min_sentences:
                    break
            
            w1 = w2
            w2 = next_word
            
            if len(generated_words) >= max_words - 1 and not self.is_sentence_end(next_word):
                generated_words.append('۔')
                sentence_count += 1
                break
        
        return {
            'text': ' '.join(generated_words),
            'word_count': len(generated_words),
            'sentence_count': sentence_count,
            'model': 'Trigram with Backoff',
            'seed': seed_prompt
        }
    
    def generate_headline(self, seed_prompt=None, max_words=15):
        """Generate a news headline."""
        if seed_prompt is None:
            seed_words = random.sample(
                list(self.bigram_model.vocab - {self.bigram_model.start_token, self.bigram_model.end_token}), 
                2
            )
            seed_prompt = ' '.join(seed_words)
        
        seed_words = seed_prompt.strip().split()
        generated_words = seed_words.copy()
        
        if len(seed_words) < 2:
            w1 = self.trigram_model.start_token
            w2 = seed_words[0]
        else:
            w1 = seed_words[-2]
            w2 = seed_words[-1]
        
        while len(generated_words) < max_words:
            next_word = self.trigram_model.generate_next_word(w1, w2)
            
            if self.is_sentence_end(next_word):
                generated_words.append(next_word)
                break
            
            generated_words.append(next_word)
            w1 = w2
            w2 = next_word
        
        if not self.is_sentence_end(generated_words[-1]):
            generated_words.append('۔')
        
        return {
            'text': ' '.join(generated_words),
            'word_count': len(generated_words),
            'type': 'headline'
        }


@st.cache_resource
def load_models():
    """Load trained models from disk (cached)."""
    try:
        with open('models/unigram_model.pkl', 'rb') as f:
            unigram_model = pickle.load(f)
        
        with open('models/bigram_model.pkl', 'rb') as f:
            bigram_model = pickle.load(f)
        
        with open('models/trigram_model.pkl', 'rb') as f:
            trigram_model = pickle.load(f)
        
        return unigram_model, bigram_model, trigram_model, None
    
    except FileNotFoundError as e:
        return None, None, None, f"Model files not found. Please run the notebook first to train and save models."
    except Exception as e:
        return None, None, None, f"Error loading models: {str(e)}"


def display_article(article_data, article_number):
    """Display generated article in professional format."""
    st.markdown(f"""
        <div class="article-container">
            <h3 style="color: #1e88e5; margin-bottom: 1rem;">Article {article_number}</h3>
            <div class="stats-badge">📊 {article_data['word_count']} words</div>
            <div class="stats-badge">📝 {article_data['sentence_count']} sentences</div>
            <div class="stats-badge">🤖 {article_data['model']}</div>
            <hr style="margin: 1rem 0; opacity: 0.3;">
            <div class="urdu-text">
                {article_data['text']}
            </div>
        </div>
    """, unsafe_allow_html=True)


def main():
    # Header
    st.markdown('<p class="main-header">📰 BBC Urdu Article Generator</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Generate authentic Urdu news articles using statistical language models</p>', unsafe_allow_html=True)
    
    # Load models
    unigram_model, bigram_model, trigram_model, error = load_models()
    
    if error:
        st.error(f"❌ {error}")
        st.info("💡 Please ensure you have run the notebook and saved the models to the 'models/' directory.")
        return
    
    st.success("✅ Models loaded successfully!")
    
    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_type = st.selectbox(
            "Select Language Model",
            ["Trigram (with Backoff)", "Bigram"],
            help="Trigram model uses Trigram → Bigram → Unigram backoff"
        )
        
        st.markdown("---")
        
        # Parameters
        st.subheader("📐 Parameters")
        
        min_words = st.slider("Minimum Words", 100, 250, 200, 10)
        target_words = st.slider("Target Words", 200, 300, 250, 10)
        max_words = st.slider("Maximum Words", 250, 300, 300, 10)
        min_sentences = st.slider("Minimum Sentences", 3, 10, 5, 1)
        
        st.markdown("---")
        
        # Instructions
        st.subheader("ℹ️ Instructions")
        st.markdown("""
        **Seed Requirements:**
        - Must be 5-8 Urdu words
        - Single words not allowed
        
        **Example Seeds:**
        - پاکستان میں مہنگائی کی شرح میں
        - حکومت نے نئے قوانین کا اعلان
        - کراچی میں بارش کے بعد صورتحال
        """)
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("✍️ Seed Prompt")
        
        seed_input = st.text_input(
            "Enter seed prompt (5-8 Urdu words)",
            value="بارش والے موسم میں شہر کی حالت",
            help="Start your article with 5-8 Urdu words",
            label_visibility="collapsed"
        )
        
        if seed_input:
            st.markdown(f'<div class="seed-preview">{seed_input}</div>', unsafe_allow_html=True)
        
        # Validate
        generator = ArticleGenerator(bigram_model, trigram_model)
        is_valid, validation_msg = generator.validate_seed_prompt(seed_input)
        
        if not is_valid:
            st.markdown(f'<div class="info-box">⚠️ {validation_msg}</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="success-msg">✓ {validation_msg}</div>', unsafe_allow_html=True)
    
    with col2:
        st.subheader("🎯 Actions")
        
        generate_article = st.button("🚀 Generate Article", disabled=not is_valid, use_container_width=True)
        generate_headline = st.button("📌 Generate Headline", use_container_width=True)
        
        if st.button("🗑️ Clear Output", use_container_width=True):
            if 'articles' in st.session_state:
                del st.session_state.articles
            if 'headlines' in st.session_state:
                del st.session_state.headlines
            st.rerun()
    
    # Generate Article
    if generate_article and is_valid:
        with st.spinner("Generating article..."):
            if model_type == "Bigram":
                article = generator.generate_with_bigram(
                    seed_input, min_words, target_words, max_words, min_sentences
                )
            else:
                article = generator.generate_with_trigram(
                    seed_input, min_words, target_words, max_words, min_sentences
                )
            
            if 'articles' not in st.session_state:
                st.session_state.articles = []
            st.session_state.articles.insert(0, article)
            st.session_state.articles = st.session_state.articles[:5]
    
    # Generate Headline
    if generate_headline:
        with st.spinner("Generating headline..."):
            headline = generator.generate_headline(seed_input if is_valid else None)
            
            if 'headlines' not in st.session_state:
                st.session_state.headlines = []
            st.session_state.headlines.insert(0, headline)
            st.session_state.headlines = st.session_state.headlines[:10]
    
    # Display Articles
    if 'articles' in st.session_state and st.session_state.articles:
        st.markdown("---")
        st.subheader("📄 Generated Articles")
        
        for idx, article in enumerate(st.session_state.articles):
            display_article(article, idx + 1)
            
            col1, col2, col3 = st.columns([1, 1, 2])
            with col1:
                st.download_button(
                    "📥 Download Text",
                    article['text'],
                    f"article_{idx+1}.txt",
                    "text/plain",
                    key=f"txt_{idx}"
                )
            with col2:
                st.download_button(
                    "📥 Download JSON",
                    json.dumps(article, ensure_ascii=False, indent=2),
                    f"article_{idx+1}.json",
                    "application/json",
                    key=f"json_{idx}"
                )
    
    # Display Headlines
    if 'headlines' in st.session_state and st.session_state.headlines:
        st.markdown("---")
        st.subheader("📌 Generated Headlines")
        
        for idx, headline in enumerate(st.session_state.headlines):
            st.markdown(f'<div class="headline">{idx+1}. {headline["text"]}</div>', unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
        <div style="text-align: center; color: #666; padding: 2rem 0;">
            <p>Built with Streamlit | BBC Urdu Article Generator</p>
            <p style="font-size: 0.9rem;">Statistical Language Models (Bigram & Trigram with Laplace Smoothing)</p>
        </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()