"""
Multimodal Processing Module.
Handles audio transcription and video analysis for conversations.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import tempfile
import os

# Optional imports for audio/video processing
try:
    import speech_recognition as sr
    HAS_SPEECH_REC = True
except ImportError:
    HAS_SPEECH_REC = False

try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ImportError:
    HAS_PYDUB = False

try:
    import whisper
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False

class MultimodalProcessor:
    """Processes audio and video files to extract conversation text."""
    
    def __init__(self):
        self.speech_recognizer = None
        self.whisper_model = None
        
        # Initialize speech recognition if available
        if HAS_SPEECH_REC:
            try:
                self.speech_recognizer = sr.Recognizer()
                self.has_speech_rec = True
            except:
                self.has_speech_rec = False
        else:
            self.has_speech_rec = False
        
        # Initialize Whisper if available
        if HAS_WHISPER:
            try:
                self.whisper_model = whisper.load_model("base")
                self.has_whisper = True
            except:
                self.has_whisper = False
        else:
            self.has_whisper = False
    
    def transcribe_audio_file(self, audio_file, method: str = "whisper") -> str:
        """
        Transcribe audio file to text.
        
        Args:
            audio_file: Audio file path or file-like object
            method: "whisper" (more accurate) or "speech_recognition" (faster)
        
        Returns:
            Transcribed text in format: "Speaker1: text\nSpeaker2: text"
        """
        if method == "whisper" and self.has_whisper:
            return self._transcribe_with_whisper(audio_file)
        elif method == "speech_recognition" and self.has_speech_rec:
            return self._transcribe_with_speech_recognition(audio_file)
        else:
            raise ValueError(
                f"Method '{method}' not available. Install required packages:\n"
                "For Whisper: pip install openai-whisper\n"
                "For Speech Recognition: pip install SpeechRecognition pydub"
            )
    
    def _transcribe_with_whisper(self, audio_file) -> str:
        """Transcribe using OpenAI Whisper (more accurate)."""
        if isinstance(audio_file, str):
            audio_path = audio_file
            should_cleanup = False
        else:
            # Reset file pointer to beginning
            if hasattr(audio_file, 'seek'):
                audio_file.seek(0)
            
            # Save uploaded file temporarily - use proper extension
            file_ext = os.path.splitext(audio_file.name)[1] if hasattr(audio_file, 'name') else '.wav'
            if not file_ext:
                file_ext = '.wav'
            
            # Use tempfile with proper path handling for Windows
            fd, audio_path = tempfile.mkstemp(suffix=file_ext)
            try:
                with os.fdopen(fd, 'wb') as tmp_file:
                    tmp_file.write(audio_file.read())
                should_cleanup = True
            except Exception as e:
                os.close(fd)
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                raise Exception(f"Error saving temporary file: {str(e)}")
        
        try:
            # Transcribe with Whisper (handles multiple formats)
            result = self.whisper_model.transcribe(audio_path)
            transcript = result["text"]
            
            # Try to detect speakers (simple approach - can be enhanced)
            # For now, just return the text - speaker diarization needs separate model
            return self._format_transcript(transcript)
        except Exception as e:
            raise Exception(f"Error transcribing with Whisper: {str(e)}. Make sure the audio file is valid.")
        finally:
            # Clean up temp file
            if should_cleanup and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except:
                    pass  # Ignore cleanup errors
    
    def _transcribe_with_speech_recognition(self, audio_file) -> str:
        """Transcribe using SpeechRecognition library (faster but less accurate)."""
        original_path = None
        wav_path = None
        should_cleanup_original = False
        should_cleanup_wav = False
        
        if isinstance(audio_file, str):
            audio_path = audio_file
        else:
            # Reset file pointer to beginning
            if hasattr(audio_file, 'seek'):
                audio_file.seek(0)
            
            # Save uploaded file temporarily - use proper extension
            file_ext = os.path.splitext(audio_file.name)[1] if hasattr(audio_file, 'name') else '.wav'
            if not file_ext:
                file_ext = '.wav'
            
            # Use tempfile with proper path handling for Windows
            fd, audio_path = tempfile.mkstemp(suffix=file_ext)
            try:
                with os.fdopen(fd, 'wb') as tmp_file:
                    tmp_file.write(audio_file.read())
                original_path = audio_path
                should_cleanup_original = True
            except Exception as e:
                os.close(fd)
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                raise Exception(f"Error saving temporary file: {str(e)}")
        
        try:
            # Convert to WAV if needed (SpeechRecognition requires WAV)
            if HAS_PYDUB and not audio_path.lower().endswith('.wav'):
                try:
                    audio = AudioSegment.from_file(audio_path)
                    fd, wav_path = tempfile.mkstemp(suffix='.wav')
                    os.close(fd)
                    audio.export(wav_path, format="wav")
                    audio_path = wav_path
                    should_cleanup_wav = True
                except Exception as e:
                    raise Exception(
                        f"Error converting audio to WAV: {str(e)}. "
                        "Make sure FFmpeg is installed and in PATH. "
                        "Download from: https://ffmpeg.org/download.html"
                    )
            
            # Recognize speech
            try:
                with sr.AudioFile(audio_path) as source:
                    audio_data = self.speech_recognizer.record(source)
                    transcript = self.speech_recognizer.recognize_google(audio_data)
            except sr.UnknownValueError:
                raise Exception("Could not understand audio. Try Whisper for better accuracy.")
            except sr.RequestError as e:
                raise Exception(f"Error with speech recognition service: {str(e)}")
            
            return self._format_transcript(transcript)
        finally:
            # Clean up temp files
            if should_cleanup_wav and wav_path and os.path.exists(wav_path):
                try:
                    os.unlink(wav_path)
                except:
                    pass
            if should_cleanup_original and original_path and os.path.exists(original_path):
                try:
                    os.unlink(original_path)
                except:
                    pass
    
    def _format_transcript(self, text: str) -> str:
        """
        Format transcribed text into conversation format.
        This is a simple formatter - speaker diarization would enhance this.
        """
        # Simple formatting: split by sentences and assign generic speakers
        # In production, use speaker diarization (pyannote.audio, resemblyzer)
        sentences = text.split('. ')
        
        # Alternate speakers for now (simple approach)
        formatted_lines = []
        speakers = ["Speaker1", "Speaker2"]
        for i, sentence in enumerate(sentences):
            if sentence.strip():
                speaker = speakers[i % len(speakers)]
                formatted_lines.append(f"{speaker}: {sentence.strip()}")
        
        return "\n".join(formatted_lines)
    
    def extract_audio_from_video(self, video_file) -> str:
        """Extract audio from video file and return audio file path."""
        if not HAS_PYDUB:
            raise ValueError("pydub not installed. Install with: pip install pydub")
        
        should_cleanup = False
        video_path = None
        
        if isinstance(video_file, str):
            video_path = video_file
        else:
            # Reset file pointer to beginning
            if hasattr(video_file, 'seek'):
                video_file.seek(0)
            
            # Save uploaded file temporarily - use proper extension
            file_ext = os.path.splitext(video_file.name)[1] if hasattr(video_file, 'name') else '.mp4'
            if not file_ext:
                file_ext = '.mp4'
            
            # Use tempfile with proper path handling for Windows
            fd, video_path = tempfile.mkstemp(suffix=file_ext)
            try:
                with os.fdopen(fd, 'wb') as tmp_file:
                    tmp_file.write(video_file.read())
                should_cleanup = True
            except Exception as e:
                os.close(fd)
                if os.path.exists(video_path):
                    os.unlink(video_path)
                raise ValueError(f"Error saving temporary file: {str(e)}")
        
        try:
            # Extract audio
            try:
                video = AudioSegment.from_file(video_path)
            except Exception as e:
                raise ValueError(
                    f"Error loading video: {str(e)}. "
                    "Make sure FFmpeg is installed and in PATH. "
                    "Download from: https://ffmpeg.org/download.html"
                )
            
            # Create temp file for audio output
            fd, audio_path = tempfile.mkstemp(suffix='.wav')
            os.close(fd)
            
            try:
                video.export(audio_path, format="wav")
            except Exception as e:
                if os.path.exists(audio_path):
                    os.unlink(audio_path)
                raise ValueError(f"Error extracting audio: {str(e)}")
            
            # Note: audio_path will be cleaned up by caller
            return audio_path
        except ValueError:
            raise  # Re-raise ValueError
        except Exception as e:
            raise ValueError(f"Error extracting audio from video: {str(e)}")
        finally:
            # Clean up video temp file
            if should_cleanup and video_path and os.path.exists(video_path):
                try:
                    os.unlink(video_path)
                except:
                    pass
    
    def process_video_file(self, video_file, method: str = "whisper") -> str:
        """
        Process video file: extract audio and transcribe.
        
        Args:
            video_file: Video file path or file-like object
            method: Transcription method ("whisper" or "speech_recognition")
        
        Returns:
            Transcribed text in conversation format
        """
        # Extract audio from video
        audio_path = None
        try:
            audio_path = self.extract_audio_from_video(video_file)
            
            # Transcribe audio using specified method
            transcript = self.transcribe_audio_file(audio_path, method=method)
            return transcript
        except Exception as e:
            raise Exception(f"Error processing video: {str(e)}")
        finally:
            # Clean up audio file
            if audio_path and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except:
                    pass
    
    def get_audio_features(self, audio_file) -> Dict:
        """
        Extract audio features (volume, tempo, pauses) that can enhance analysis.
        
        Returns:
            Dictionary with audio features
        """
        if not HAS_PYDUB:
            return {}
        
        should_cleanup = False
        audio_path = None
        
        try:
            if isinstance(audio_file, str):
                audio_path = audio_file
            else:
                # Reset file pointer to beginning
                if hasattr(audio_file, 'seek'):
                    audio_file.seek(0)
                
                # Save uploaded file temporarily
                file_ext = os.path.splitext(audio_file.name)[1] if hasattr(audio_file, 'name') else '.wav'
                if not file_ext:
                    file_ext = '.wav'
                
                fd, audio_path = tempfile.mkstemp(suffix=file_ext)
                try:
                    with os.fdopen(fd, 'wb') as tmp_file:
                        tmp_file.write(audio_file.read())
                    should_cleanup = True
                except Exception as e:
                    os.close(fd)
                    if os.path.exists(audio_path):
                        os.unlink(audio_path)
                    return {'error': f"Error saving temporary file: {str(e)}"}
            
            try:
                audio = AudioSegment.from_file(audio_path)
            except Exception as e:
                return {
                    'error': f"Error loading audio: {str(e)}. "
                            "Make sure FFmpeg is installed and in PATH. "
                            "Download from: https://ffmpeg.org/download.html"
                }
            
            features = {
                'duration_seconds': len(audio) / 1000.0,
                'average_volume': audio.dBFS,
                'max_volume': audio.max_possible_amplitude,
                'frame_rate': audio.frame_rate,
                'channels': audio.channels,
                'sample_width': audio.sample_width
            }
            
            # Detect pauses (silence)
            silence_threshold = -50  # dB
            chunks = [chunk for chunk in audio[::1000]]  # Sample every second
            silent_chunks = sum(1 for chunk in chunks if chunk.dBFS < silence_threshold)
            features['silence_ratio'] = silent_chunks / len(chunks) if chunks else 0
            
            return features
        except Exception as e:
            return {'error': str(e)}
        finally:
            # Clean up temp file
            if should_cleanup and audio_path and os.path.exists(audio_path):
                try:
                    os.unlink(audio_path)
                except:
                    pass
    
    def is_multimodal_available(self) -> Dict[str, bool]:
        """Check which multimodal features are available."""
        return {
            'speech_recognition': self.has_speech_rec,
            'whisper': self.has_whisper,
            'audio_processing': HAS_PYDUB,
            'multimodal_ready': self.has_whisper or self.has_speech_rec
        }

