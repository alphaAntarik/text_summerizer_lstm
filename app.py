import streamlit as st
import torch
from transformers import pipeline

# --- Configuration ---
# IMPORTANT: Ensure this path is correct relative to where you run the streamlit app.
MODEL_PATH = "notebook/bart_summerizar/checkpoint-50000"

# --- Model Loading (Cached) ---
# Use st.cache_resource to load the heavy model only once across all user sessions.
@st.cache_resource
def load_summarizer():
    """Loads the fine-tuned BART model into the Hugging Face pipeline."""
    try:
        # Check for GPU availability
        device = 0 if torch.cuda.is_available() else -1
        
        # Load the pipeline from the local checkpoint
        summarizer = pipeline(
            "summarization",
            model=MODEL_PATH,
            device=device
        )
        return summarizer
    except Exception as e:
        st.error(f"Error loading model from '{MODEL_PATH}'. "
                 f"Please ensure the directory contains 'config.json' and 'pytorch_model.bin'. "
                 f"Error details: {e}")
        return None

# --- Main Streamlit App Layout ---
def main():
    st.set_page_config(
        page_title="BART Text Summarizer",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # Header and Instructions
    st.title("🤖 Text Summarizer")
    st.markdown(
        """
        Summarize long articles and documents using your locally trained BART model.
        The model is loaded once for efficient performance.
        """
    )

    # Load the model
    model_summarizer = load_summarizer()

    if model_summarizer:
        # Input Section
        col1, col2 = st.columns([2, 1])

        with col1:
            input_text = st.text_area(
                "Paste Text to Summarize",
                height=350,
                placeholder="Paste your long article or text here...",
                value=""
            )

        with col2:
            st.subheader("Summarization Settings")
            
            # Max length setting (Adjusted to be a slider)
            max_length = st.slider(
                "Maximum Summary Length",
                min_value=20,
                max_value=500, # Increased max range from 300 to 500
                value=100, # Changed default value from 50 to 100
                step=10,
                help="The maximum number of tokens (words/pieces) in the generated summary."
            )

            # Min length setting
            min_length = st.slider(
                "Minimum Summary Length",
                min_value=10,
                max_value=int(max_length * 0.8),
                value=20, # Matches your example code
                step=5,
                help="The minimum number of tokens (words/pieces) in the generated summary."
            )

            # Execution button
            summarize_button = st.button("Generate Summary", type="primary", use_container_width=True)

        st.divider()
        
        # Output Section
        if summarize_button and input_text:
            if len(input_text.split()) < 20:
                st.warning("Input text is very short. Please provide a longer document for best results.")
            
            with st.spinner("Summarizing text... This may take a moment depending on the text length."):
                # Generate the summary using the pipeline
                summary_result = model_summarizer(
                    input_text,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False,
                    no_repeat_ngram_size=3
                )
                
                # Display the result
                summary_text = summary_result[0]['summary_text']
                
                st.subheader("✅ Summarized Text")
                st.info(summary_text)

                # Show some metrics
                st.markdown("---")
                st.text(f"Original Length (words): {len(input_text.split())}")
                st.text(f"Summary Length (words): {len(summary_text.split())}")

        elif summarize_button and not input_text:
            st.warning("Please paste some text into the input box before summarizing.")

if __name__ == "__main__":
    main()
