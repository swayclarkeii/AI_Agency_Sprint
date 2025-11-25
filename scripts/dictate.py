#!/usr/bin/env python3
"""
Voice-to-Text Dictation Tool using OpenAI Whisper

This script allows you to record audio from your microphone and transcribe it
using OpenAI's Whisper API. The transcribed text is printed to stdout and
optionally copied to your clipboard.

Usage:
    python dictate.py [--no-clipboard] [--model MODEL] [--language LANG]
"""

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import sounddevice as sd
import soundfile as sf
from openai import OpenAI
from dotenv import load_dotenv

try:
    import pyperclip
    CLIPBOARD_AVAILABLE = True
except ImportError:
    CLIPBOARD_AVAILABLE = False


class VoiceDictation:
    """Handles voice recording and transcription."""

    def __init__(
        self,
        use_clipboard: bool = True,
        model: str = "whisper-1",
        language: Optional[str] = None,
        sample_rate: int = 16000
    ):
        """
        Initialize the dictation system.

        Args:
            use_clipboard: Whether to copy transcribed text to clipboard
            model: Whisper model to use (default: whisper-1)
            language: ISO-639-1 language code (e.g., 'en', 'es', 'fr')
            sample_rate: Audio sample rate in Hz
        """
        load_dotenv()
        self.api_key = os.getenv("OPENAI_API_KEY")

        if not self.api_key:
            raise ValueError(
                "OPENAI_API_KEY not found. Please set it in your .env file or environment."
            )

        self.client = OpenAI(api_key=self.api_key)
        self.use_clipboard = use_clipboard and CLIPBOARD_AVAILABLE
        self.model = model
        self.language = language
        self.sample_rate = sample_rate
        self.recording = []

        if use_clipboard and not CLIPBOARD_AVAILABLE:
            print("⚠️  pyperclip not available. Clipboard functionality disabled.", file=sys.stderr)

    def record_audio(self) -> Optional[Path]:
        """
        Record audio from the microphone until the user presses Enter.

        Returns:
            Path to the temporary audio file, or None if recording failed
        """
        print("🎤 Recording... Press Enter to stop.", file=sys.stderr)

        self.recording = []

        def callback(indata, frames, time_info, status):
            if status:
                print(f"⚠️  Recording status: {status}", file=sys.stderr)
            self.recording.append(indata.copy())

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=1,
                callback=callback
            ):
                input()  # Wait for Enter key

            print("⏹️  Recording stopped.", file=sys.stderr)

            if not self.recording:
                print("❌ No audio recorded.", file=sys.stderr)
                return None

            # Save to temporary WAV file
            import numpy as np
            audio_data = np.concatenate(self.recording, axis=0)

            temp_file = tempfile.NamedTemporaryFile(
                delete=False,
                suffix='.wav',
                prefix='dictation_'
            )
            temp_path = Path(temp_file.name)
            temp_file.close()

            sf.write(temp_path, audio_data, self.sample_rate)

            file_size = temp_path.stat().st_size
            duration = len(audio_data) / self.sample_rate
            print(f"📁 Saved {duration:.1f}s of audio ({file_size / 1024:.1f} KB)", file=sys.stderr)

            return temp_path

        except Exception as e:
            print(f"❌ Recording error: {e}", file=sys.stderr)
            return None

    def transcribe_audio(self, audio_path: Path) -> Optional[str]:
        """
        Transcribe audio file using OpenAI Whisper API.

        Args:
            audio_path: Path to the audio file

        Returns:
            Transcribed text, or None if transcription failed
        """
        print("🔄 Transcribing audio...", file=sys.stderr)

        try:
            with open(audio_path, 'rb') as audio_file:
                transcript_params = {
                    "model": self.model,
                    "file": audio_file,
                }

                if self.language:
                    transcript_params["language"] = self.language

                transcript = self.client.audio.transcriptions.create(**transcript_params)

            return transcript.text

        except Exception as e:
            print(f"❌ Transcription error: {e}", file=sys.stderr)
            return None

    def run(self) -> bool:
        """
        Run the complete dictation flow: record, transcribe, output.

        Returns:
            True if successful, False otherwise
        """
        print("=" * 60, file=sys.stderr)
        print("🎙️  Voice-to-Text Dictation", file=sys.stderr)
        print("=" * 60, file=sys.stderr)
        print("Press Enter to start recording...", file=sys.stderr)
        input()

        # Record audio
        audio_path = self.record_audio()
        if not audio_path:
            return False

        try:
            # Transcribe
            text = self.transcribe_audio(audio_path)
            if not text:
                return False

            # Output results
            print("=" * 60, file=sys.stderr)
            print("📝 Transcription:", file=sys.stderr)
            print("=" * 60, file=sys.stderr)
            print(text)  # Print to stdout for easy capture
            print("=" * 60, file=sys.stderr)

            # Copy to clipboard if enabled
            if self.use_clipboard:
                try:
                    pyperclip.copy(text)
                    print("✅ Copied to clipboard!", file=sys.stderr)
                except Exception as e:
                    print(f"⚠️  Could not copy to clipboard: {e}", file=sys.stderr)

            return True

        finally:
            # Clean up temporary file
            if audio_path.exists():
                audio_path.unlink()


def main():
    """Main entry point for the dictation tool."""
    parser = argparse.ArgumentParser(
        description="Voice-to-text dictation using OpenAI Whisper",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dictate.py                    # Basic dictation with clipboard
  python dictate.py --no-clipboard     # Without clipboard copy
  python dictate.py --language en      # Specify English language
  python dictate.py --language es      # Specify Spanish language
        """
    )

    parser.add_argument(
        "--no-clipboard",
        action="store_true",
        help="Disable automatic clipboard copy"
    )

    parser.add_argument(
        "--model",
        default="whisper-1",
        help="Whisper model to use (default: whisper-1)"
    )

    parser.add_argument(
        "--language",
        help="ISO-639-1 language code (e.g., 'en', 'es', 'fr')"
    )

    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Audio sample rate in Hz (default: 16000)"
    )

    args = parser.parse_args()

    try:
        dictation = VoiceDictation(
            use_clipboard=not args.no_clipboard,
            model=args.model,
            language=args.language,
            sample_rate=args.sample_rate
        )

        success = dictation.run()
        sys.exit(0 if success else 1)

    except KeyboardInterrupt:
        print("\n👋 Cancelled by user.", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"❌ Fatal error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
