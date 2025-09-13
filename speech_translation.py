import queue
import time
import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd
import webrtcvad
import pyttsx3

from faster_whisper import WhisperModel
from transformers import pipeline

# =======================
# CONFIG
# =======================
# Examples: 'en' (English), 'hi' (Hindi), 'es' (Spanish), 'fr' (French), 'de' (German)
SOURCE_LANG = "auto"        # 'auto' lets Whisper detect; or set 'en', 'hi', etc. for slightly lower latency
TARGET_LANG = "hi"          # translate into this language
WHISPER_MODEL_SIZE = "small"  # 'tiny', 'base', 'small', 'medium', 'large-v3' (bigger = better but slower)
SAMPLE_RATE = 16000
DEVICE = None               # set to a specific input device index if needed
CHUNK_MS = 30               # audio chunk size for VAD (10, 20, or 30 ms only)
MAX_UTTERANCE_SECONDS = 15  # safety cap
VAD_AGGRESSIVENESS = 2      # 0-3 (3 = most aggressive)
PRINT_PARTIALS = True

# =======================
# HELPER: choose MarianMT model for translation
# =======================
def mt_model_name(src, tgt):
    """
    Returns a Helsinki-NLP/opus-mt model name for a given src->tgt.
    If Whisper does auto-detect, we pick a multilingual model using English as pivot when needed.
    """
    # direct mapping when available:
    pair = f"{src}-{tgt}"
    table = {
        "en-hi": "Helsinki-NLP/opus-mt-en-hi",
        "hi-en": "Helsinki-NLP/opus-mt-hi-en",
        "en-es": "Helsinki-NLP/opus-mt-en-es",
        "es-en": "Helsinki-NLP/opus-mt-es-en",
        "en-fr": "Helsinki-NLP/opus-mt-en-fr",
        "fr-en": "Helsinki-NLP/opus-mt-fr-en",
        "en-de": "Helsinki-NLP/opus-mt-en-de",
        "de-en": "Helsinki-NLP/opus-mt-de-en",
        "en-ru": "Helsinki-NLP/opus-mt-en-ru",
        "ru-en": "Helsinki-NLP/opus-mt-ru-en",
        "en-zh": "Helsinki-NLP/opus-mt-en-zh",
        "zh-en": "Helsinki-NLP/opus-mt-zh-en",
    }
    if pair in table:
        return table[pair]

    # fallback: try an English pivot (src->en->tgt)
    # we'll do two-step in code if needed
    return None

# =======================
# AUDIO + VAD STREAM
# =======================
@dataclass
class AudioChunk:
    data: bytes
    timestamp: float

class VADStream:
    def __init__(self, sample_rate=SAMPLE_RATE, chunk_ms=CHUNK_MS, aggressiveness=VAD_AGGRESSIVENESS):
        assert chunk_ms in (10, 20, 30)
        self.sample_rate = sample_rate
        self.frame_bytes = int(sample_rate * (chunk_ms / 1000.0)) * 2  # 16-bit mono -> 2 bytes/sample
        self.vad = webrtcvad.Vad(aggressiveness)
        self.q = queue.Queue()
        self.running = False
        self.speech_buffer = bytearray()
        self.in_speech = False
        self.last_voice_time = None

    def _callback(self, indata, frames, time_info, status):
        if status:
            pass
        # Convert float32 [-1,1] to int16
        audio16 = (indata[:, 0] * 32767).astype(np.int16).tobytes()
        # Chop into exact VAD frames
        for i in range(0, len(audio16), self.frame_bytes):
            chunk = audio16[i:i+self.frame_bytes]
            if len(chunk) != self.frame_bytes:
                continue
            self.q.put(AudioChunk(chunk, time.time()))


    def audio_stream(self):
        return sd.RawInputStream(
            samplerate=self.sample_rate,
            blocksize=int(self.sample_rate * (CHUNK_MS / 1000.0)),
            dtype='int16',
            channels=1,
            callback=self._callback,
            device=DEVICE
        )

    def __enter__(self):
        self.stream = self.audio_stream()
        self.stream.start()
        self.running = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.running = False
        self.stream.stop()
        self.stream.close()

    def utterances(self):
        """
        Generator: yields raw PCM bytes for each detected utterance.
        Uses VAD; cuts when silence ~0.6s or max length reached.
        """
        silence_limit = 0.6
        max_len = MAX_UTTERANCE_SECONDS

        start_time = None
        while self.running:
            try:
                frame = self.q.get(timeout=1.0)
            except queue.Empty:
                continue

            is_speech = self.vad.is_speech(frame.data, self.sample_rate)

            if is_speech:
                if not self.in_speech:
                    # start of utterance
                    self.speech_buffer = bytearray()
                    self.in_speech = True
                    start_time = time.time()
                    if PRINT_PARTIALS:
                        print("\n🎤 Listening...")
                self.speech_buffer.extend(frame.data)
                self.last_voice_time = frame.timestamp

                # safety cut if too long
                if start_time and (time.time() - start_time) > max_len:
                    yield bytes(self.speech_buffer)
                    self.in_speech = False
                    self.speech_buffer = bytearray()
                    start_time = None

            else:
                # silence
                if self.in_speech:
                    # if silence long enough, end utterance
                    if self.last_voice_time and (time.time() - self.last_voice_time) > silence_limit:
                        yield bytes(self.speech_buffer)
                        self.in_speech = False
                        self.speech_buffer = bytearray()
                        start_time = None
                        # this is to avoid multiple prints if PRINT_PARTIALS

# =======================
# INIT MODELS
# =======================
print("Loading Whisper model...")
model = WhisperModel(WHISPER_MODEL_SIZE, device="cuda" if False else "cpu", compute_type="int8")  # switch to cuda if you have GPU

def load_translator(src, tgt):
    name = mt_model_name(src, tgt)
    if name:
        return pipeline("translation", model=name)
    # pivot via English if direct pair not in quick table
    if src != "en" and tgt != "en":
        trans_src_en = pipeline("translation", model=mt_model_name(src, "en") or "Helsinki-NLP/opus-mt-mul-en")
        trans_en_tgt = pipeline("translation", model=mt_model_name("en", tgt) or "Helsinki-NLP/opus-mt-en-ROMANCE")
        return (trans_src_en, trans_en_tgt)
    # if one side is English but not in table, try generic
    if tgt == "en":
        return pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")
    if src == "en":
        return pipeline("translation", model="Helsinki-NLP/opus-mt-en-ROMANCE")
    # last resort (may be large/slow): you can swap to NLLB/M2M100 models if you want broader language coverage
    return pipeline("translation", model="Helsinki-NLP/opus-mt-mul-en")

def do_translate(translator, text, src, tgt):
    if isinstance(translator, tuple):
        # pivot: src->en->tgt
        trans_src_en, trans_en_tgt = translator
        mid = trans_src_en(text, max_length=400)[0]["translation_text"]
        out = trans_en_tgt(mid, max_length=400)[0]["translation_text"]
        return out
    else:
        return translator(text, max_length=400)[0]["translation_text"]

# We'll lazily create the translator after we know Whisper's detected language (if SOURCE_LANG == 'auto').
translator = None
detected_lang = None

# =======================
# TTS
# =======================
engine = pyttsx3.init()
# You can tweak rate/volume if needed
engine.setProperty('rate', 185)
engine.setProperty('volume', 1.0)
tts_lock = threading.Lock()

def speak(text):
    with tts_lock:
        engine.say(text)
        engine.runAndWait()

# =======================
# MAIN LOOP
# =======================
def pcm16_to_float32(pcm):
    a = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
    return a

def transcribe_and_translate(pcm_bytes):
    global translator, detected_lang

    audio_f32 = pcm16_to_float32(pcm_bytes)

    segments, info = model.transcribe(
        audio_f32,
        language=None if SOURCE_LANG == "auto" else SOURCE_LANG,
        beam_size=1,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=200),
        condition_on_previous_text=False,
        temperature=0.0,
    )

    # Collect transcript text quickly
    text = "".join(seg.text for seg in segments).strip()

    if not text:
        return None, None, None

    # Language: use detected from whisper if needed
    lang = info.language if SOURCE_LANG == "auto" else SOURCE_LANG
    if detected_lang is None and info.language is not None:
        detected_lang = info.language
        print(f"🌐 Detected source language: {detected_lang}")

    # Prepare translator if not ready
    src_for_mt = detected_lang if SOURCE_LANG == "auto" else SOURCE_LANG
    tgt_for_mt = TARGET_LANG

    global_mt_missing = translator is None
    if translator is None and src_for_mt and tgt_for_mt:
        print(f"Loading MT model for {src_for_mt} → {tgt_for_mt} ... (first time only)")
        translator = load_translator(src_for_mt, tgt_for_mt)

    translated = do_translate(translator, text, src_for_mt, tgt_for_mt) if translator else None
    return text, translated, lang

def main():
    print("🎧 Starting mic. Speak a phrase; I'll translate after each pause.")
    with VADStream() as vs:
        for utt in vs.utterances():
            start = time.time()
            src_text, tgt_text, lang = transcribe_and_translate(utt)
            if not src_text:
                continue
            print(f"\n📝 STT ({lang or SOURCE_LANG}): {src_text}")
            if tgt_text:
                print(f"🌍 → {TARGET_LANG}: {tgt_text}")
                speak(tgt_text)
            else:
                print("⚠️ Translation unavailable; speaking original.")
                speak(src_text)
            print(f"⏱️ Turnaround: {time.time() - start:.2f}s")

if __name__ == "__main__":
    main()


# # Python 3.9–3.11 recommended
# pip install faster-whisper==1.0.3 transformers==4.44.2 sentencepiece==0.2.0 \
#             sounddevice==0.4.7 webrtcvad==2.0.10 numpy==1.26.4 pyttsx3==2.90

# python realtime_translator.py