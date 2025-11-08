import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import io
import time
import warnings
import os
import types

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Page configuration
st.set_page_config(
    page_title="DeepSeek OCR",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 2rem;
    }
    .stSelectbox label {
        font-size: 1.1rem;
        font-weight: bold;
    }
    .upload-section {
        border: 2px dashed #cccccc;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
        margin: 20px 0;
    }
    .result-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
    }
</style>
""", unsafe_allow_html=True)

def patch_model_for_device(model, device):
    """Monkey-patch the model's infer method to work with any device"""
    from contextlib import nullcontext
    import torch.cuda.amp as amp

    original_infer = model.infer

    def device_agnostic_infer(self, tokenizer, prompt='', image_file='', output_path='',
                             base_size=1024, image_size=640, crop_mode=True,
                             test_compress=False, save_results=False, eval_mode=True):
        # Save original methods
        original_cuda = torch.Tensor.cuda
        original_to = torch.Tensor.to
        _original_autocast = amp.autocast

        def to_device(tensor_self, *args, **kwargs):
            # If trying to move to cuda, use our device instead
            if args and args[0] == 'cuda':
                return original_to(tensor_self, device)
            # If trying to convert to bfloat16, use float32 instead for CPU compatibility
            if 'dtype' in kwargs and kwargs['dtype'] == torch.bfloat16:
                kwargs['dtype'] = torch.float32
            if args and args[0] == torch.bfloat16:
                args = (torch.float32,) + args[1:]
            return original_to(tensor_self, *args, **kwargs)

        # Simple function to replace autocast
        def fake_autocast(*args, **kwargs):
            return nullcontext()

        try:
            # Monkey-patch cuda(), to(), and autocast
            torch.Tensor.cuda = lambda self, *args, **kwargs: original_to(self, device)
            torch.Tensor.to = to_device
            amp.autocast = fake_autocast

            # Call original infer with eval_mode=True to get clean output
            result = original_infer(
                tokenizer=tokenizer,
                prompt=prompt,
                image_file=image_file,
                output_path=output_path,
                base_size=base_size,
                image_size=image_size,
                crop_mode=crop_mode,
                test_compress=test_compress,
                save_results=save_results,
                eval_mode=True  # Use eval mode for clean output
            )
            return result

        finally:
            # Restore original methods
            torch.Tensor.cuda = original_cuda
            torch.Tensor.to = original_to
            amp.autocast = _original_autocast

    model.infer = types.MethodType(device_agnostic_infer, model)
    return model

@st.cache_resource
def load_model(use_cpu=False):
    """Load the DeepSeek OCR model and tokenizer with progress tracking"""
    if use_cpu:
        device = "cpu"
    else:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_name = 'deepseek-ai/DeepSeek-OCR'

    # Progress container
    progress_container = st.empty()

    try:
        # Step 1: Load tokenizer
        progress_container.info("🔄 Step 1/3: Loading tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True
        )

        # Step 2: Load model (this is the slow part)
        progress_container.info("🔄 Step 2/3: Downloading and loading model... (This may take 5-10 minutes on first run)")

        # Suppress specific warnings during model loading
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*weights.*not initialized.*")
            warnings.filterwarnings("ignore", message=".*TRAIN.*down-stream task.*")
            warnings.filterwarnings("ignore", message=".*model of type.*not supported.*")

            if device == "cpu":
                # For CPU, use float32 consistently
                model = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float32
                )
            else:
                # For MPS, use float32 as well for stability
                model = AutoModel.from_pretrained(
                    model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float32
                )

        # Step 3: Move to device and patch
        progress_container.info("🔄 Step 3/3: Moving model to device and patching...")
        model = model.eval().to(device)

        # Convert all model parameters to float32 to avoid dtype mismatches
        model = model.float()

        # Patch the model to work with MPS/CPU
        model = patch_model_for_device(model, device)

        # Clear progress and show success
        progress_container.empty()

        return model, tokenizer, device

    except Exception as e:
        progress_container.error(f"❌ Error loading model: {str(e)}")
        raise e

def run_ocr(model, tokenizer, device, image, prompt, temp_dir="/tmp/deepseek-ocr"):
    """Run OCR on the uploaded image using patched model.infer()"""
    import tempfile
    import gc

    try:
        # Clear MPS cache if using MPS
        if device == "mps":
            torch.mps.empty_cache()
            gc.collect()

        # Create temporary directory for images
        os.makedirs(temp_dir, exist_ok=True)

        # Save image temporarily
        with tempfile.NamedTemporaryFile(suffix='.png', dir=temp_dir, delete=False) as tmp_file:
            image.save(tmp_file.name, 'PNG')
            temp_image_path = tmp_file.name

        try:
            # Use the patched model.infer() method (now works with MPS/CPU)
            result = model.infer(
                tokenizer=tokenizer,
                prompt=prompt,
                image_file=temp_image_path,
                output_path=temp_dir,
                base_size=1024,
                image_size=640,
                crop_mode=True,
                save_results=False,
                test_compress=False,
                eval_mode=True
            )
            return result

        except RuntimeError as e:
            if "MPS backend out of memory" in str(e):
                st.warning("⚠️ MPS out of memory. Falling back to CPU (this will be slower)...")

                # Clear MPS cache
                torch.mps.empty_cache()
                gc.collect()

                # Move model to CPU
                st.session_state.model = st.session_state.model.to("cpu")
                st.session_state.device = "cpu"

                # Patch model again for CPU
                st.session_state.model = patch_model_for_device(st.session_state.model, "cpu")

                # Retry on CPU
                result = st.session_state.model.infer(
                    tokenizer=tokenizer,
                    prompt=prompt,
                    image_file=temp_image_path,
                    output_path=temp_dir,
                    base_size=1024,
                    image_size=640,
                    crop_mode=True,
                    save_results=False,
                    test_compress=False,
                    eval_mode=True
                )
                return result
            else:
                raise

        finally:
            # Clean up temporary file
            try:
                os.unlink(temp_image_path)
            except:
                pass

            # Clear memory after inference
            if device == "mps":
                torch.mps.empty_cache()
            gc.collect()

    except Exception as e:
        st.error(f"Error during OCR processing: {str(e)}")
        import traceback
        st.error(traceback.format_exc())
        return None

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 DeepSeek OCR</h1>', unsafe_allow_html=True)
    st.markdown("**Extract text from images with AI-powered optical character recognition**")

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")

        # OCR Mode Selection
        ocr_mode = st.selectbox(
            "Select OCR Mode:",
            options=[
                "Free OCR",
                "Convert to Markdown",
                "Extract Tables",
                "Parse Figures",
                "Describe Image"
            ],
            index=0,
            help="Choose the type of text extraction you want to perform"
        )

        # Model loading status
        st.header("🤖 Model Status")
        if 'model_loaded' not in st.session_state:
            st.session_state.model_loaded = False

        if not st.session_state.model_loaded:
            st.warning("⚠️ Model not loaded")

            # Show loading information
            with st.expander("📋 Model Loading Info", expanded=True):
                st.markdown("""
                **First-time loading:** 5-10 minutes (downloads ~3GB model)
                **Subsequent loads:** 30-60 seconds (cached)
                **Device:** CPU (recommended) or MPS (may run out of memory)

                💡 **Tips:**
                - Keep the terminal window open to see download progress
                - You may see warnings in terminal - these are normal and can be ignored
                - The model will work perfectly despite initialization warnings
                - **Use CPU for stability** - MPS may run out of memory with large images
                """)

            # Device selection
            use_cpu = st.checkbox("Use CPU (recommended for stability)", value=True,
                                 help="CPU is slower but more stable. MPS may run out of memory.")

            if st.button("🚀 Load Model", type="primary"):
                try:
                    # Show a persistent loading message
                    loading_placeholder = st.empty()
                    loading_placeholder.info("🔄 Loading model... Please wait (this may take several minutes on first run)")

                    model, tokenizer, device = load_model(use_cpu=use_cpu)
                    st.session_state.model = model
                    st.session_state.tokenizer = tokenizer
                    st.session_state.device = device
                    st.session_state.model_loaded = True

                    loading_placeholder.empty()
                    st.success("✅ Model loaded successfully!")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Failed to load model: {str(e)}")
                    st.info("💡 Try refreshing the page and loading again")
        else:
            st.success("✅ Model loaded and ready!")

            # Show model info
            device_info = st.session_state.get('device', 'unknown')
            st.info(f"🖥️ Using device: **{device_info.upper()}**")

    # Main content area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📤 Upload Image")

        # File uploader
        uploaded_file = st.file_uploader(
            "Choose an image file",
            type=['png', 'jpg', 'jpeg', 'webp', 'bmp'],
            help="Upload an image containing text you want to extract"
        )

        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption=f"Uploaded: {uploaded_file.name}", width='stretch')

            # Image info
            st.info(f"**Image Size:** {image.size[0]} × {image.size[1]} pixels")

    with col2:
        st.header("📝 OCR Results")

        if uploaded_file is not None and st.session_state.get('model_loaded', False):

            # Define prompts based on mode
            prompts = {
                "Free OCR": "<image>\nFree OCR.",
                "Convert to Markdown": "<image>\n<|grounding|>Convert the document to markdown.",
                "Extract Tables": "<image>\n<|grounding|>Extract all tables and convert to markdown format.",
                "Parse Figures": "<image>\nParse the figure.",
                "Describe Image": "<image>\nDescribe this image in detail."
            }

            prompt = prompts[ocr_mode]

            # Run OCR button
            if st.button("🚀 Run OCR", type="primary"):

                start_time = time.time()

                with st.spinner(f"Processing image with {ocr_mode} mode..."):
                    result = run_ocr(
                        st.session_state.model,
                        st.session_state.tokenizer,
                        st.session_state.device,
                        image,
                        prompt
                    )

                end_time = time.time()
                processing_time = end_time - start_time

                if result:
                    # Display results
                    st.markdown("### 📋 Extracted Text:")
                    st.markdown(f"**Processing Time:** {processing_time:.2f} seconds")

                    # Results in expandable container
                    with st.expander("📄 Full Results", expanded=True):
                        if ocr_mode == "Convert to Markdown":
                            st.markdown(result)
                        else:
                            st.text_area("Results", result, height=400)

                    # Download button
                    st.download_button(
                        label="💾 Download Results",
                        data=result,
                        file_name=f"ocr_results_{ocr_mode.lower().replace(' ', '_')}.txt",
                        mime="text/plain"
                    )

        elif not st.session_state.get('model_loaded', False):
            st.warning("⚠️ Please load the model first using the sidebar.")

        else:
            st.info("📷 Please upload an image to begin OCR processing.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666666;'>
        <p>Powered by <strong>DeepSeek OCR</strong> | Built with Streamlit</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()