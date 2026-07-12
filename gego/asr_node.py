"""Offline speech-to-text node (Whisper) -- GEGO's ears.

Listens on the microphone, detects an utterance with simple energy-based VAD,
transcribes it locally with faster-whisper, and publishes the text to
/gego/user_command -- exactly what the GUI text box / browser STT publishes, so the
rest of the system is unchanged.  Fully offline, CPU-friendly, model-agnostic.

Deps (install once):
    pip install faster-whisper sounddevice numpy
The Whisper model auto-downloads on first run.

Caveat: continuous listening can hear the robot's own TTS (echo). Use headphones,
or set `mute_while_speaking` and have the TTS node publish /gego/tts_speaking.
"""
import queue
import threading

import numpy as np

import rclpy
from rclpy.node import Node
from std_msgs.msg import String, Bool

try:
    import sounddevice as sd
    from faster_whisper import WhisperModel
    _HAVE_ASR = True
except Exception as _e:  # pragma: no cover
    _HAVE_ASR = False
    _IMPORT_ERR = _e


class ASRNode(Node):
    def __init__(self):
        super().__init__('gego_asr')
        # multilingual model (NOT the .en variants) so it accepts Hindi / Indic /
        # English / code-switched speech. 'small' is notably better for Indian
        # languages than 'base' (slower on CPU but fine for short commands).
        self.declare_parameter('model_size', 'small')
        self.declare_parameter('language', '')   # '' = auto-detect the spoken language
        self.declare_parameter('sample_rate', 16000)
        self.declare_parameter('silence_rms', 0.012)      # below this = silence
        self.declare_parameter('min_speech_sec', 0.4)
        self.declare_parameter('silence_hang_sec', 0.7)   # silence to end an utterance
        self.declare_parameter('mute_while_speaking', True)

        self.lang = self.get_parameter('language').value or None
        self.sr = int(self.get_parameter('sample_rate').value)
        self.silence_rms = self.get_parameter('silence_rms').value
        self.min_speech = self.get_parameter('min_speech_sec').value
        self.hang = self.get_parameter('silence_hang_sec').value
        self.mute_while_speaking = self.get_parameter('mute_while_speaking').value

        self.pub = self.create_publisher(String, 'gego/user_command', 10)
        self.create_subscription(Bool, 'gego/tts_speaking', self._on_speaking, 10)
        self.speaking = False

        if not _HAVE_ASR:
            self.get_logger().error(
                f'ASR deps missing ({_IMPORT_ERR}). Install: '
                f'pip install faster-whisper sounddevice numpy')
            return

        model_size = self.get_parameter('model_size').value
        self.get_logger().info(f'🎙️  Loading Whisper "{model_size}" (CPU int8)...')
        self.model = WhisperModel(model_size, device='cpu', compute_type='int8')

        self._buf = []             # accumulating float32 chunks of the current utterance
        self._voiced = 0.0         # seconds of voiced audio in buffer
        self._silence = 0.0        # trailing silence seconds
        self.block = int(self.sr * 0.1)   # 100 ms blocks

        # transcription runs in a worker thread so it never blocks the audio callback
        self._jobs = queue.Queue()
        threading.Thread(target=self._transcribe_worker, daemon=True).start()

        self.stream = sd.InputStream(samplerate=self.sr, channels=1, dtype='float32',
                                     blocksize=self.block, callback=self._audio_cb)
        self.stream.start()
        self.get_logger().info('👂 GEGO ASR online. Listening...')

    def _on_speaking(self, msg: Bool):
        self.speaking = msg.data

    def _audio_cb(self, indata, frames, time_info, status):
        if self.mute_while_speaking and self.speaking:
            return  # don't transcribe our own voice
        chunk = indata[:, 0].copy()
        rms = float(np.sqrt(np.mean(chunk ** 2)) + 1e-9)
        dt = len(chunk) / self.sr
        if rms >= self.silence_rms:
            self._buf.append(chunk)
            self._voiced += dt
            self._silence = 0.0
        elif self._buf:
            self._buf.append(chunk)          # keep trailing silence as part of utterance
            self._silence += dt
            if self._silence >= self.hang:
                self._flush()

    def _flush(self):
        voiced, buf = self._voiced, self._buf
        self._buf, self._voiced, self._silence = [], 0.0, 0.0
        if voiced < self.min_speech:
            return  # too short -- noise
        self._jobs.put(np.concatenate(buf).astype(np.float32))  # hand off, don't block audio

    def _transcribe_worker(self):
        while rclpy.ok():
            audio = self._jobs.get()
            try:
                segments, info = self.model.transcribe(
                    audio, language=self.lang, vad_filter=True)  # language=None -> auto-detect
                text = ' '.join(s.text for s in segments).strip()
                lang = getattr(info, 'language', '?')
            except Exception as e:  # pragma: no cover
                self.get_logger().error(f'transcription failed: {e}')
                continue
            if text:
                self.get_logger().info(f'🗣️→📝 [{lang}] "{text}"')
                self.pub.publish(String(data=text))

    def destroy_node(self):
        try:
            if _HAVE_ASR and hasattr(self, 'stream'):
                self.stream.stop(); self.stream.close()
        except Exception:
            pass
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = ASRNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
