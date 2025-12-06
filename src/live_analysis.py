"""
Live analysis module for real-time camera and microphone access.
"""

import streamlit as st
import numpy as np
from typing import Optional, List, Dict
import threading
import queue
from datetime import datetime
import tempfile
import os

# Audio/video imports (optional)
try:
    import cv2
    HAS_CV2 = True
except ImportError:
    HAS_CV2 = False

try:
    import pyaudio
    import wave
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False

try:
    from streamlit_webrtc import webrtc_streamer, WebRtcMode, RTCConfiguration
    HAS_WEBRTC = True
except ImportError:
    HAS_WEBRTC = False

class LiveAnalyzer:
    """Handle live camera and microphone analysis."""
    
    def __init__(self):
        self.is_recording = False
        self.audio_queue = queue.Queue()
        self.video_queue = queue.Queue()
        
    def is_camera_available(self) -> bool:
        """Check if camera is available."""
        if HAS_CV2:
            try:
                cap = cv2.VideoCapture(0)
                available = cap.isOpened()
                cap.release()
                return available
            except:
                return False
        return False
    
    def is_microphone_available(self) -> bool:
        """Check if microphone is available."""
        return HAS_PYAUDIO or HAS_WEBRTC
    
    def start_audio_recording(self, duration: int = 30) -> Optional[bytes]:
        """Record audio from microphone."""
        if not HAS_PYAUDIO:
            return None
        
        try:
            CHUNK = 1024
            FORMAT = pyaudio.paInt16
            CHANNELS = 1
            RATE = 44100
            RECORD_SECONDS = duration
            
            audio = pyaudio.PyAudio()
            
            stream = audio.open(
                format=FORMAT,
                channels=CHANNELS,
                rate=RATE,
                input=True,
                frames_per_buffer=CHUNK
            )
            
            frames = []
            
            for _ in range(0, int(RATE / CHUNK * RECORD_SECONDS)):
                data = stream.read(CHUNK)
                frames.append(data)
            
            stream.stop_stream()
            stream.close()
            audio.terminate()
            
            # Save to temporary WAV file
            fd, temp_path = tempfile.mkstemp(suffix='.wav')
            os.close(fd)  # Close file descriptor before opening with wave
            
            try:
                wf = wave.open(temp_path, 'wb')
                wf.setnchannels(CHANNELS)
                wf.setsampwidth(audio.get_sample_size(FORMAT))
                wf.setframerate(RATE)
                wf.writeframes(b''.join(frames))
                wf.close()  # Make sure file is closed
                
                # Small delay to ensure file is released on Windows
                import time
                time.sleep(0.1)
                
                # Read audio data
                with open(temp_path, 'rb') as f:
                    audio_data = f.read()
                
                return audio_data
                
            finally:
                # Clean up temp file - use retry logic for Windows
                max_retries = 5
                for attempt in range(max_retries):
                    try:
                        # Wait longer on Windows for file to be released
                        import time
                        time.sleep(0.2 * (attempt + 1))  # Increasing delay
                        if os.path.exists(temp_path):
                            os.unlink(temp_path)
                        break  # Successfully deleted, exit loop
                    except (PermissionError, OSError, WindowsError) as e:
                        if attempt == max_retries - 1:
                            # Last attempt failed - file might still be locked
                            # On Windows, temp files in %TEMP% will be cleaned up automatically
                            # Just log and continue - this is not critical
                            pass
                        continue
            
        except Exception as e:
            st.error(f"Error recording audio: {str(e)}")
            return None
    
    def capture_video_frame(self) -> Optional[np.ndarray]:
        """Capture a single frame from camera."""
        if not HAS_CV2:
            return None
        
        try:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                return None
            
            ret, frame = cap.read()
            cap.release()
            
            if ret:
                # Convert BGR to RGB
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                return frame_rgb
            
            return None
            
        except Exception as e:
            st.error(f"Error capturing video: {str(e)}")
            return None
    
    def get_live_features(self) -> Dict:
        """Check availability of live features."""
        return {
            'camera_available': self.is_camera_available(),
            'microphone_available': self.is_microphone_available(),
            'cv2_installed': HAS_CV2,
            'pyaudio_installed': HAS_PYAUDIO,
            'webrtc_installed': HAS_WEBRTC
        }

