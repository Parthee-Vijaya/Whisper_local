import config
from openai import OpenAI

def transcribe_audio(audio_file_path: str) -> str:
    """
    Returns the entire text transcription of an audio file.
    """
    client = OpenAI(api_key=config.API_KEY)
    with open(audio_file_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="whisper-1",
            file=audio_file
        )
        return transcript.text

if __name__ == "__main__":
    file_path = "/Users/pavi/Downloads/AUDIO-2025-10-13-22-33-46.mp3"
    transcript = transcribe_audio(file_path)
    print(transcript)
