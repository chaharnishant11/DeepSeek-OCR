import streamlit as st
import torch
from transformers import AutoModel, AutoTokenizer
from PIL import Image
import time
import warnings
import os
import types

# Suppress warnings and disable file watching
warnings.filterwarnings("ignore")
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

# Page config
st.set_page_config(
    page_title="DeepSeek OCR",
    page_icon="🔍",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .stButton > button {
        width: 100%;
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

def load_model_fast():
    """Load model from local cache (faster since you've already downloaded it)"""
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model_name = 'deepseek-ai/DeepSeek-OCR'

    progress_bar = st.progress(0, text="Loading tokenizer...")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
        local_files_only=True  # Use local cache only
    )
    progress_bar.progress(33, text="Loading model...")

    # Load model with warning suppression
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if device == "mps":
            # For MPS (Apple Silicon), use float32
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.float32,
                local_files_only=True,
                use_safetensors=True
            )
        else:
            # For other devices, use the official parameters
            model = AutoModel.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                local_files_only=True,
                use_safetensors=True
            )

    progress_bar.progress(66, text="Moving to device and patching...")
    model = model.eval().to(device)

    # Convert all model parameters to float32 to avoid dtype mismatches
    model = model.float()

    # Patch the model to work with MPS/CPU
    model = patch_model_for_device(model, device)

    progress_bar.progress(100, text="Model ready!")
    time.sleep(0.5)
    progress_bar.empty()

    return model, tokenizer, device

def run_ocr_simple(model, tokenizer, device, image, prompt, temp_dir="/tmp/claude"):
    """Simple OCR function using patched model.infer()"""
    import tempfile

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
    finally:
        # Clean up temporary file
        try:
            os.unlink(temp_image_path)
        except:
            pass

def main():
    st.markdown('<h1 class="main-header">🔍 DeepSeek OCR</h1>', unsafe_allow_html=True)

    # Initialize session state
    if 'model_loaded' not in st.session_state:
        st.session_state.model_loaded = False

    # Sidebar
    with st.sidebar:
        st.header("🤖 Model")

        if not st.session_state.model_loaded:
            st.info("Model not loaded")

            if st.button("🚀 Load Model", type="primary"):
                try:
                    with st.spinner("Loading model from cache..."):
                        model, tokenizer, device = load_model_fast()
                        st.session_state.model = model
                        st.session_state.tokenizer = tokenizer
                        st.session_state.device = device
                        st.session_state.model_loaded = True
                    st.success("✅ Model loaded!")
                    st.rerun()
                except Exception as e:
                    if "local_files_only" in str(e):
                        st.error("❌ Model not found in cache. Please run the regular app first to download the model.")
                    else:
                        st.error(f"❌ Error: {str(e)}")
        else:
            st.success("✅ Model ready!")
            device_name = st.session_state.get('device', 'unknown').upper()
            st.info(f"Device: {device_name}")

        st.header("⚙️ OCR Mode")
        mode = st.selectbox(
            "Select mode:",
            ["Free OCR", "Convert to Markdown", "Extract Tables", "Parse Figures"],
            key="ocr_mode"
        )

    # Main area
    col1, col2 = st.columns([1, 1])

    with col1:
        st.header("📤 Upload Image")
        uploaded_file = st.file_uploader(
            "Choose image",
            type=['png', 'jpg', 'jpeg', 'webp', 'bmp']
        )

        if uploaded_file:
            image = Image.open(uploaded_file).convert('RGB')
            st.image(image, caption=uploaded_file.name, width='stretch')
            st.info(f"Size: {image.size[0]} × {image.size[1]}")

    with col2:
        st.header("📝 Results")

        if uploaded_file and st.session_state.get('model_loaded', False):

            # Define prompts
            prompts = {
                "Free OCR": "<image>\nFree OCR.",
                "Convert to Markdown": "<image>\n<|grounding|>Convert the document to markdown.",
                "Extract Tables": "<image>\n<|grounding|>Extract all tables and convert to markdown format.",
                "Parse Figures": "<image>\nParse the figure."
            }

            if st.button("🚀 Run OCR", type="primary"):
                prompt = prompts[mode]

                start_time = time.time()
                with st.spinner(f"Processing with {mode}..."):
                    try:
                        result = run_ocr_simple(
                            st.session_state.model,
                            st.session_state.tokenizer,
                            st.session_state.device,
                            image,
                            prompt
                        )

                        processing_time = time.time() - start_time

                        st.success(f"✅ Completed in {processing_time:.2f}s")

                        # Display results
                        if mode == "Convert to Markdown":
                            st.markdown("### Result:")
                            st.markdown(result)
                        else:
                            st.text_area("Result:", result, height=400, key="result_area")

                        # Download button
                        st.download_button(
                            "💾 Download",
                            result,
                            file_name=f"ocr_{mode.lower().replace(' ', '_')}.txt",
                            mime="text/plain"
                        )

                    except Exception as e:
                        st.error(f"❌ OCR failed: {str(e)}")

        elif not st.session_state.get('model_loaded', False):
            st.warning("⚠️ Load model first")
        else:
            st.info("📷 Upload an image to start")

if __name__ == "__main__":
    main()