"""
Simplified Gradio Inference Interface for Sinhala F5-TTS
Uses F5TTS API for model loading and inference
"""

import os
import glob
import tempfile
import gradio as gr

from f5_tts.api import F5TTS

# Device configuration
device = "cuda"

# Paths
CHECKPOINT_DIR = "/home/absolx/F5-TTS/ckpts/sinhala_tts_1"
# Use the vocabulary that was actually used during training
VOCAB_PATH = "/home/absolx/F5-TTS/data/sinhala_tts_1_pinyin/vocab.txt"
TRAINING_DATA_DIR = "/home/absolx/F5-TTS/data/sinhala_tts_1_pinyin"
WAVS_DIR = os.path.join(TRAINING_DATA_DIR, "wavs")
METADATA_FILE = os.path.join(TRAINING_DATA_DIR, "metadata.csv")

if not os.path.exists(VOCAB_PATH):
    raise ValueError(f"Training vocabulary not found at: {VOCAB_PATH}")

# Preset reference voices (you can customize these)
PRESET_VOICES = {
    "Custom": {"audio": None, "text": ""},
    "Male Voice": {
        "audio": os.path.join(WAVS_DIR, "sinh_0014.wav"),
        "text": "'අලුතෙන් පත්වෙලා ආපු උපුල්දෙණිය බන්ධනාගාර කොමසාරිස්වරයාට නිලධාරීන් උදවු කළ යුතුයි."
    },
    "Female Voice": {
        "audio": os.path.join(WAVS_DIR, "sinh_6419.wav"),
        "text": "සෞන්දර්යය සරසවි සංගීත පීඨයත් ස්වේච්ඡා තනතුරු අතහරියි."
    },
}

# Global variables
tts_api = None
current_checkpoint = None

# Get available checkpoints
def get_checkpoint_list():
    """Get all available model checkpoints"""
    checkpoints = []

    # Add model_last.pt
    model_last = os.path.join(CHECKPOINT_DIR, "model_last.pt")
    if os.path.exists(model_last):
        checkpoints.append(("Latest (model_last.pt)", model_last))

    # Add numbered checkpoints
    pattern = os.path.join(CHECKPOINT_DIR, "model_*.pt")
    checkpoint_files = sorted(glob.glob(pattern), reverse=True)

    for ckpt_path in checkpoint_files:
        if "model_last" not in ckpt_path and "pretrained" not in ckpt_path:
            basename = os.path.basename(ckpt_path)
            step_num = basename.replace("model_", "").replace(".pt", "")
            checkpoints.append((f"Step {step_num}", ckpt_path))

    return checkpoints

def load_tts_model(checkpoint_path):
    """Load the F5-TTS model from checkpoint using F5TTS API"""
    global tts_api, current_checkpoint

    if current_checkpoint == checkpoint_path and tts_api is not None:
        print(f"Model already loaded: {checkpoint_path}")
        return tts_api

    print(f"Loading TTS model from: {checkpoint_path}")
    print(f"Using vocab: {VOCAB_PATH if VOCAB_PATH else 'default (pinyin)'}")

    # Load model using F5TTS API
    tts_api = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=checkpoint_path,
        vocab_file=VOCAB_PATH,
        device=device,
        use_ema=True,
    )

    current_checkpoint = checkpoint_path
    print(f"TTS model loaded successfully on device: {tts_api.device}")
    return tts_api

def synthesize_speech(
    checkpoint_selection,
    voice_preset,
    ref_audio,
    ref_text,
    gen_text,
    remove_silence,
    nfe_steps,
    speed,
    seed,
):
    """Main synthesis function"""

    # Handle preset voices
    if voice_preset != "Custom":
        preset = PRESET_VOICES[voice_preset]
        ref_audio = preset["audio"]
        ref_text = preset["text"]

    # Validate inputs
    if not ref_audio:
        return None, None, None, "Please upload reference audio or select a preset voice!"

    if not ref_text.strip():
        return None, None, None, "Please provide reference text (Sinhala transcription of reference audio)!"

    if not gen_text.strip():
        return None, None, None, "Please provide text to generate!"

    try:
        # Load model
        print("Loading model...")
        checkpoint_path = checkpoint_selection
        model = load_tts_model(checkpoint_path)

        # Set seed
        if seed == -1:
            seed = None

        # Generate speech using F5TTS API
        print("Generating speech...")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as f_wave:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as f_spec:
                wav, sr, spec = model.infer(
                    ref_file=ref_audio,
                    ref_text=ref_text.strip(),
                    gen_text=gen_text.strip(),
                    nfe_step=nfe_steps,
                    speed=speed,
                    remove_silence=remove_silence,
                    file_wave=f_wave.name,
                    file_spec=f_spec.name,
                    seed=seed,
                )

                print(f"Speech generation complete! (Seed: {model.seed})")
                return f_wave.name, ref_audio, ref_text, f"Successfully generated! (Seed: {model.seed}, Device: {model.device})"

    except Exception as e:
        error_msg = f"Error during synthesis: {str(e)}"
        print(error_msg)
        import traceback
        traceback.print_exc()
        return None, None, None, error_msg

# Create Gradio interface
def create_interface():
    """Create the Gradio web interface"""

    # Get available checkpoints
    checkpoints = get_checkpoint_list()

    if not checkpoints:
        raise ValueError(f"No checkpoints found in {CHECKPOINT_DIR}")

    checkpoint_choices = {name: path for name, path in checkpoints}
    default_checkpoint = checkpoints[0][1]  # Use the first checkpoint as default

    with gr.Blocks(title="Sinhala F5-TTS Inference") as app:
        gr.Markdown("# Sinhala F5-TTS - Voice Cloning Inference")
        gr.Markdown(
            "Generate Sinhala speech with voice cloning. Provide a reference audio sample (3-10 seconds) "
            "with its Sinhala transcription, then enter the text you want to generate."
        )

        with gr.Row():
            with gr.Column():
                # Model selection
                checkpoint_dropdown = gr.Dropdown(
                    choices=list(checkpoint_choices.keys()),
                    value=checkpoints[0][0],
                    label="Select Model Checkpoint - Choose which trained checkpoint to use"
                )

                # Voice preset selector
                gr.Markdown("### Reference Voice Selection")
                voice_preset_dropdown = gr.Dropdown(
                    choices=list(PRESET_VOICES.keys()),
                    value="Male Voice",
                    label="Voice Preset - Select a preset voice or choose Custom to upload your own"
                )

                # Reference audio and text (for custom upload)
                with gr.Group(visible=False) as custom_voice_group:
                    gr.Markdown("### Custom Reference Audio")
                    ref_audio_input = gr.Audio(
                        label="Reference Audio (3-10 seconds of clean speech)",
                        type="filepath"
                    )

                    ref_text_input = gr.Textbox(
                        label="Reference Text - Sinhala transcription of the reference audio",
                        placeholder="මෙහි යොමු ශ්‍රව්‍ය පටිගත කිරීමේ සින්හල පිටපත ඇතුළත් කරන්න...",
                        lines=2
                    )

                # Generation text
                gr.Markdown("### Text to Generate")
                gen_text_input = gr.Textbox(
                    label="Generation Text - The Sinhala text you want to synthesize",
                    placeholder="ජනනය කිරීමට අවශ්‍ය සින්හල පාඨය මෙහි ඇතුළත් කරන්න...",
                    lines=4
                )

                # Advanced settings
                with gr.Accordion("Advanced Settings", open=False):
                    nfe_slider = gr.Slider(
                        label="NFE Steps - Number of denoising steps (higher = better quality but slower)",
                        minimum=8,
                        maximum=64,
                        value=32,
                        step=2
                    )

                    speed_slider = gr.Slider(
                        label="Speed - Speaking speed multiplier",
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.1
                    )

                    remove_silence_checkbox = gr.Checkbox(
                        label="Remove Silence - Automatically detect and remove long silences",
                        value=False
                    )

                    seed_input = gr.Number(
                        label="Seed - Random seed (-1 for random)",
                        value=-1,
                        precision=0
                    )

                # Generate button
                generate_btn = gr.Button("Generate Speech", variant="primary", size="lg")

            with gr.Column():
                # Output
                gr.Markdown("### Generated Audio")
                audio_output = gr.Audio(label="Generated Speech")

                gr.Markdown("### Reference Voice Used")
                ref_audio_display = gr.Audio(label="Reference Audio", interactive=False)
                ref_text_display = gr.Textbox(label="Reference Text", lines=2, interactive=False)

                status_output = gr.Textbox(label="Status", lines=2)

        # Example inputs
        gr.Markdown("### How to Use")
        gr.Markdown(
            "1. **Select a Voice Preset** (Male Voice, Female Voice) or choose **Custom** to upload your own\n"
            "2. If Custom: Upload reference audio and enter its transcription\n"
            "3. Enter the Sinhala text you want to generate\n"
            "4. Click 'Generate Speech' and wait for the result\n\n"
            "The model will clone the selected voice and speak the generation text."
        )

        # Toggle custom voice visibility
        def toggle_custom_voice(preset):
            return gr.update(visible=(preset == "Custom"))

        voice_preset_dropdown.change(
            fn=toggle_custom_voice,
            inputs=[voice_preset_dropdown],
            outputs=[custom_voice_group]
        )

        # Connect the interface
        def on_generate(*args):
            # Map checkpoint name to path
            checkpoint_name = args[0]
            checkpoint_path = checkpoint_choices[checkpoint_name]
            # Replace first arg with actual path
            new_args = (checkpoint_path,) + args[1:]
            return synthesize_speech(*new_args)

        generate_btn.click(
            fn=on_generate,
            inputs=[
                checkpoint_dropdown,
                voice_preset_dropdown,
                ref_audio_input,
                ref_text_input,
                gen_text_input,
                remove_silence_checkbox,
                nfe_slider,
                speed_slider,
                seed_input,
            ],
            outputs=[audio_output, ref_audio_display, ref_text_display, status_output],
        )

    return app

if __name__ == "__main__":
    # Verify paths exist
    if not os.path.exists(CHECKPOINT_DIR):
        raise ValueError(f"Checkpoint directory not found: {CHECKPOINT_DIR}")

    print(f"Checkpoint directory: {CHECKPOINT_DIR}")
    print(f"Vocabulary file: {VOCAB_PATH if VOCAB_PATH else 'Using default tokenizer'}")

    # Create and launch interface
    app = create_interface()
    app.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        inbrowser=True,
    )
