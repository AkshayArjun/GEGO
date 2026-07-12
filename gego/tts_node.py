"""Offline text-to-speech node (Piper) -- GEGO's voice.

Subscribes to /gego/operator_feedback and speaks it with a local Piper neural voice
(natural, assistant-like, runs on CPU, no internet, no VLM VRAM used). Publishes
/gego/tts_speaking so the ASR node can mute itself while GEGO talks (avoids echo).

Deps (install once):
    pip install piper-tts sounddevice numpy
Download a voice model (onnx + json), e.g. a natural en_US voice from
    https://huggingface.co/rhasspy/piper-voices  (e.g. en_US-amy-medium)
and pass its path as the `voice_model` parameter.
"""
import os
import queue
import threading
import wave

import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool

try:
    import sounddevice as sd
    from piper.voice import PiperVoice
    _HAVE_TTS = True
except Exception as _e:  # pragma: no cover
    _HAVE_TTS = False
    _IMPORT_ERR = _e


class TTSNode(Node):
    def __init__(self):
        super().__init__('gego_tts')
        default_model = os.path.expanduser('~/piper_voices/en_US-amy-medium.onnx')
        self.declare_parameter('voice_model', default_model)
        self.model_path = self.get_parameter('voice_model').value or default_model
        self.model_path = os.path.expanduser(self.model_path)

        self.speaking_pub = self.create_publisher(Bool, 'gego/tts_speaking', 10)
        self.create_subscription(String, 'gego/operator_feedback', self._on_text, 10)

        if not _HAVE_TTS:
            self.get_logger().error(
                f'TTS deps missing ({_IMPORT_ERR}). Install: pip install piper-tts sounddevice')
            return
        if not os.path.exists(self.model_path):
            self.get_logger().error(
                f'Piper voice model not found: {self.model_path}. Download one from '
                f'huggingface.co/rhasspy/piper-voices and set the voice_model param.')
            self.voice = None
            return

        self.get_logger().info(f'🔊 Loading Piper voice: {os.path.basename(self.model_path)}')
        self.voice = PiperVoice.load(self.model_path)
        self.q = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()
        self.get_logger().info('🗣️  GEGO TTS online.')

    def _on_text(self, msg: String):
        if getattr(self, 'voice', None) is not None and msg.data.strip():
            self.q.put(msg.data.strip())

    def _worker(self):
        while rclpy.ok():
            text = self.q.get()
            try:
                self._speak(text)
            except Exception as e:  # pragma: no cover
                self.get_logger().error(f'TTS failed: {e}')

    def _speak(self, text):
        audio, sr = self._synthesize(text)
        if audio is None or not len(audio):
            return
        self.speaking_pub.publish(Bool(data=True))
        try:
            sd.play(audio, sr)
            sd.wait()
        finally:
            self.speaking_pub.publish(Bool(data=False))

    def _synthesize(self, text):
        """Return (int16 audio, sample_rate). Handles piper-tts API differences."""
        cfg = getattr(self.voice, 'config', None)
        sr = int(getattr(cfg, 'sample_rate', 22050))
        # 1) raw-stream API (stable, bypasses the wave header entirely)
        if hasattr(self.voice, 'synthesize_stream_raw'):
            buf = b''.join(self.voice.synthesize_stream_raw(text))
            return np.frombuffer(buf, dtype=np.int16), sr
        # 2) newer API: synthesize() yields AudioChunk objects
        try:
            chunks = list(self.voice.synthesize(text))
            if chunks and hasattr(chunks[0], 'audio_int16_bytes'):
                buf = b''.join(c.audio_int16_bytes for c in chunks)
                sr = int(getattr(chunks[0], 'sample_rate', sr))
                return np.frombuffer(buf, dtype=np.int16), sr
        except TypeError:
            pass
        # 3) fallback: synthesize into a wav file with an explicit header
        tmp = '/tmp/gego_tts.wav'
        with wave.open(tmp, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            self.voice.synthesize(text, wf)
        with wave.open(tmp, 'rb') as wf:
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        return np.frombuffer(frames, dtype=np.int16), sr


def main(args=None):
    rclpy.init(args=args)
    node = TTSNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
