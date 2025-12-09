# Voice-to-Text Dictation Tool

Dictate audio from your MacBook microphone and have it transcribed to text using OpenAI's Whisper API.

## Features

- 🎤 Record audio from your MacBook microphone
- 🤖 Transcribe using OpenAI's Whisper API
- 📋 Automatically copy to clipboard
- 💻 Output to stdout for easy integration with Cursor/Claude Code
- 🌍 Multi-language support

## Setup

### 1. Install Dependencies

First, install the required packages:

```bash
pip install -r requirements.txt
```

### 2. Configure OpenAI API Key

Make sure you have your OpenAI API key configured. Create a `.env` file in the project root:

```bash
OPENAI_API_KEY=your-api-key-here
```

Or export it as an environment variable:

```bash
export OPENAI_API_KEY=your-api-key-here
```

### 3. MacOS Audio Permissions

The first time you run the tool, macOS will ask for microphone permissions. Make sure to grant access.

## Usage

### Quick Start

The easiest way to use the dictation tool:

```bash
./dictate
```

This will:
1. Prompt you to press Enter to start recording
2. Record audio while you speak
3. Press Enter again to stop recording
4. Automatically transcribe the audio
5. Print the text to stdout
6. Copy the text to your clipboard

### Advanced Options

```bash
# Disable clipboard copy
./dictate --no-clipboard

# Specify language (for better accuracy)
./dictate --language en

# Spanish dictation
./dictate --language es

# Use directly with Python
python scripts/dictate.py --help
```

### Integration with Cursor/Claude Code

Since the transcribed text is printed to stdout, you can easily capture it:

```bash
# Save to a file
./dictate > my_notes.txt

# Append to a file
./dictate >> meeting_notes.txt

# Pipe to another command
./dictate | pbcopy  # Alternative clipboard method
```

## Workflow Examples

### 1. Quick Dictation

```bash
./dictate
# Speak your thoughts
# Text is copied to clipboard
# Paste into Cursor with Cmd+V
```

### 2. Create Documentation

```bash
./dictate >> docs/project_notes.md
```

### 3. Generate Code Comments

```bash
# Dictate your explanation
./dictate
# Then paste into your code file in Cursor
```

### 4. Meeting Notes

```bash
# Start a meeting notes session
./dictate >> meetings/$(date +%Y%m%d)_meeting.txt
# Dictate during the meeting
# Repeat as needed
```

## Tips for Best Results

1. **Speak clearly** - Enunciate your words for better accuracy
2. **Minimize background noise** - Find a quiet environment
3. **Specify language** - Use `--language` flag for non-English content
4. **Use punctuation commands** - Say "period", "comma", "question mark" naturally
5. **Keep recordings reasonable** - For long dictations, break into smaller segments

## Troubleshooting

### No audio devices found

```bash
# List available audio devices
python -c "import sounddevice as sd; print(sd.query_devices())"
```

### Permission denied errors

Make sure macOS has granted microphone access:
1. System Preferences → Security & Privacy → Privacy → Microphone
2. Enable access for Terminal or your IDE

### API key not found

Make sure your `.env` file exists and contains:
```
OPENAI_API_KEY=sk-...
```

Or that you've exported the environment variable.

### Poor transcription quality

Try:
- Specifying the language with `--language en`
- Speaking more clearly and slowly
- Reducing background noise
- Using a better microphone

## Supported Languages

Whisper supports many languages. Use ISO-639-1 codes:

- `en` - English
- `es` - Spanish
- `fr` - French
- `de` - German
- `it` - Italian
- `pt` - Portuguese
- `zh` - Chinese
- `ja` - Japanese
- `ko` - Korean
- And many more...

## Cost Considerations

OpenAI Whisper API pricing (as of 2024):
- $0.006 per minute of audio

A typical 1-minute dictation costs less than $0.01.

## Technical Details

- **Audio Format**: 16kHz mono WAV files
- **API**: OpenAI Whisper API (whisper-1 model)
- **Recording Library**: sounddevice
- **Clipboard**: pyperclip (cross-platform)

## License

Part of the AI_Agency_Sprint project.
