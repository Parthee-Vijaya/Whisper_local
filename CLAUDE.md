# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

whisper-lyrics is a tool that automatically extracts lyrics from audio files using OpenAI's Whisper model. The project supports two approaches:
- **model/**: Local Whisper model inference (medium model)
- **api/**: OpenAI Whisper API integration

Each approach has its own transcribe.py implementation and config requirements.

## Setup and Configuration

### Initial Setup
```bash
# Choose your approach: model or api
cd model  # OR cd api

# Copy and configure settings
cp config_dist.py config.py
# Edit config.py with appropriate values:
# - model/config.py: WHISPER_MODELS_DIR path
# - api/config.py: OPENAI API_KEY

# Create virtual environment
python -m venv .env
source .env/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running Transcription
```bash
# Ensure you're in model/ or api/ directory with activated venv
python transcribe.py
```

Edit transcribe.py line 16 (model) or line 12 (api) to set `file_path = "{YOUR_AUDIO_FILE_PATH}"`

## Code Architecture

### Two-Approach Design
The codebase maintains parallel implementations for local model vs API usage:

**model/transcribe.py:**
- Loads Whisper model locally (`whisper.load_model("medium")`)
- Returns full transcript dict with `text`, `segments`, and `language`
- Provides segment-level data with timestamps
- Requires larger dependencies (torch, numba, ffmpeg-python)

**api/transcribe.py:**
- Uses OpenAI API (`openai.Audio.transcribe()`)
- Returns simple text string
- Requires API key authentication
- Lighter dependencies

### Testing Framework
**test/compare.py:**
- Bigram-based similarity comparison between transcription methods
- Compares accuracy of API vs model vs human-transcribed lyrics
- Use for quality benchmarking when evaluating model changes

**test/lyrics.py:**
- Contains sample lyrics data for comparison testing
- `HUMAN_LYRICS`: ground truth (empty by default)
- `WHISPER_MEDIUM_MODEL_LYRICS`: model output
- `WHISPER_API_LYRICS`: API output

### Running Tests
```bash
cd test
# Add human lyrics to lyrics.py HUMAN_LYRICS variable first
python compare.py
```

## Common Issues

**SSL Certificate Error:**
See: https://stackoverflow.com/questions/52805115/certificate-verify-failed-unable-to-get-local-issuer-certificate

**SHA256 Checksum Mismatch:**
See: https://github.com/openai/whisper/discussions/1027

## Contributing

Fork and submit PRs to `transcribe` or `test` branches.
