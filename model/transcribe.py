import config
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

def transcribe_audio(audio_file_path: str, model_id: str = "openai/whisper-large-v3") -> dict:
    """
    Returns the text transcription of an audio file using Hugging Face transformers.
    The response is a dictionary with:
    text -> the entire text transcription;
    chunks -> individual segments with timestamps (if return_timestamps=True)

    Args:
        audio_file_path: Path to the audio file
        model_id: Hugging Face model ID (default: openai/whisper-large-v3)
    """
    # Setup device
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    # Load model
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        model_id,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
        use_safetensors=True,
        cache_dir=config.WHISPER_MODELS_DIR
    )
    model.to(device)

    # Load processor
    processor = AutoProcessor.from_pretrained(model_id)

    # Create pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model=model,
        tokenizer=processor.tokenizer,
        feature_extractor=processor.feature_extractor,
        max_new_tokens=128,
        chunk_length_s=30,
        batch_size=16,
        return_timestamps=True,
        torch_dtype=torch_dtype,
        device=device,
    )

    # Transcribe
    result = pipe(audio_file_path)

    return result

if __name__ == "__main__":
    file_path = "/Users/pavi/Downloads/AUDIO-2025-10-13-22-33-46.mp3"

    # You can use different models:
    # - openai/whisper-large-v3 (best quality, largest)
    # - openai/whisper-medium (balanced)
    # - openai/whisper-small (faster, smaller)

    transcript = transcribe_audio(file_path, model_id="openai/whisper-large-v3")

    # Print the entire transcript text
    print(transcript["text"])

    # Print with timestamps if available
    if "chunks" in transcript and transcript["chunks"]:
        print("\n--- Segments with timestamps ---")
        for chunk in transcript["chunks"]:
            timestamp = chunk.get("timestamp", "")
            text = chunk.get("text", "")
            print(f"[{timestamp}] {text}")
