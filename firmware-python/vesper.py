import itertools             # Cycles through spinner frames
import json                  # Reads each persona's config.json
import queue                 # Producer-consumer queues for streaming TTS
import re                    # Splits streamed text on clause/sentence boundaries
import sqlite3               # Stores isolated conversation memory per persona
import threading             # Runs spinner & streaming TTS in background threads
import time                  # Measures latency (first word + total + TTS)
import winsound              # Built-in Windows wake chime
from pathlib import Path     # Handles file paths cleanly

import numpy as np
import ollama
import sounddevice as sd
from faster_whisper import WhisperModel
from kokoro_onnx import Kokoro
from openwakeword.model import Model as WakeWordModel

# Folder paths
BASE_DIR = Path(__file__).parent / "personas"
KOKORO_MODEL = Path(__file__).parent / "kokoro-v1.0.onnx"
KOKORO_VOICES = Path(__file__).parent / "voices-v1.0.bin"
SAMPLE_RATE = 16000          # Standard 16kHz mono for Whisper & openWakeWord


class ThinkingSpinner:
    """Shows a live animated spinner in the terminal until work finishes."""
    def __init__(self, label: str = "Thinking"):
        self.label = label
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, daemon=True)

    def _spin(self):
        frames = itertools.cycle(["|", "/", "-", "\\"])
        t0 = time.perf_counter()
        while not self._stop.is_set():
            elapsed = time.perf_counter() - t0
            print(f"\r[{next(frames)}] {self.label}... ({elapsed:.1f}s)", end="", flush=True)
            time.sleep(0.1)

    def start(self):
        self._thread.start()

    def stop(self):
        if not self._stop.is_set():
            self._stop.set()
            self._thread.join()
            # Wipe the spinner line cleanly so the next output prints in its place
            print("\r" + " " * 50 + "\r", end="", flush=True)


class SentenceSpeaker:
    """Queues phrases/sentences from the LLM stream, generates Kokoro audio in the
    background, trims dead silence, and plays them over ONE continuous audio stream."""
    def __init__(self, kokoro_model, voice_name: str, lang: str = "en-gb"):
        self.kokoro = kokoro_model
        self.voice = voice_name
        self.lang = lang
        self.text_q = queue.Queue()
        self.audio_q = queue.Queue()
        self._tts_thread = threading.Thread(target=self._tts_worker, daemon=True)
        self._play_thread = threading.Thread(target=self._play_worker, daemon=True)

    @staticmethod
    def _trim_silence(samples: np.ndarray, threshold: float = 0.004, pad: int = 800):
        """Removes extra leading/trailing silence Kokoro adds, keeping a tiny natural pad."""
        above = np.where(np.abs(samples) > threshold)[0]
        if above.size == 0:
            return samples
        start = max(0, above[0] - pad)
        end = min(len(samples), above[-1] + pad)
        return samples[start:end]

    def start(self):
        self._tts_thread.start()
        self._play_thread.start()

    def push(self, sentence: str):
        sentence = sentence.strip()
        if sentence:
            self.text_q.put(sentence)

    def finish(self):
        """Signals no more sentences are coming and waits until playback ends."""
        self.text_q.put(None)
        self._tts_thread.join()
        self._play_thread.join()

    def _tts_worker(self):
        while True:
            text = self.text_q.get()
            if text is None:
                self.audio_q.put(None)
                break
            t0 = time.perf_counter()
            samples, sr = self.kokoro.create(
                text, voice=self.voice, speed=1.0, lang=self.lang
            )
            samples = self._trim_silence(np.asarray(samples, dtype=np.float32))
            print(f"\n[TTS] Ready in {time.perf_counter() - t0:.2f}s: \"{text[:35]}...\"", flush=True)
            self.audio_q.put((samples, sr))

    def _play_worker(self):
        stream = None
        try:
            while True:
                item = self.audio_q.get()
                if item is None:
                    break
                samples, sr = item
                # Open ONE continuous stream on the first chunk and reuse it
                if stream is None:
                    stream = sd.OutputStream(samplerate=sr, channels=1, dtype="float32")
                    stream.start()
                stream.write(samples.reshape(-1, 1))
                # Tiny consistent natural pause (~120ms) between chunks
                stream.write(np.zeros((int(sr * 0.12), 1), dtype=np.float32))
        finally:
            if stream is not None:
                stream.stop()
                stream.close()


def load_wake_word_for_persona(persona_name: str, persona_dir: Path, config: dict):
    """
    Loads the wake word model ONLY for the active persona.
    - Jarvis uses the built-in 'hey_jarvis' model.
    - Friday checks for 'personas/friday/hey_friday.onnx' first, and falls back
      to 'wake_word' in config.json (or 'hey_mycroft') until you add a valid
      openWakeWord-compatible model.
    """
    custom_onnx = persona_dir / f"hey_{persona_name.lower()}.onnx"

    if custom_onnx.exists():
        print(f"[Wake] Loading custom wake word model: {custom_onnx.name}")
        model = WakeWordModel(
            wakeword_models=[str(custom_onnx)],
            inference_framework="onnx",
        )
        wake_key = custom_onnx.stem
        wake_label = f"Hey {config['name']}"
        return model, wake_key, wake_label

    # Fallback to built-in openWakeWord model
    default_ww = "hey_jarvis" if persona_name.lower() == "jarvis" else "hey_mycroft"
    wake_key = config.get("wake_word", default_ww)

    if persona_name.lower() == "friday" and wake_key == "hey_mycroft":
        print(
            "[Wake] No 'hey_friday.onnx' found in personas/friday/. "
            "Using built-in 'hey_mycroft' as Friday's temporary wake word."
        )
        wake_label = "Hey Mycroft (Friday)"
    else:
        wake_label = wake_key.replace("_", " ").title()

    print(f"[Wake] Loading openWakeWord ({wake_key})...")
    model = WakeWordModel(wakeword_models=[wake_key], inference_framework="onnx")
    return model, wake_key, wake_label


def load_persona(persona_name: str):
    """Loads a persona's config.json, Kokoro ONNX voice, wake word, and private memory.db."""
    persona_dir = BASE_DIR / persona_name.lower()
    config_path = persona_dir / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"Persona '{persona_name}' not found.")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    # Load Kokoro ONNX TTS model into memory once
    voice_name = config.get("kokoro_voice", "bm_george")
    print(f"[Audio] Loading Kokoro ONNX voice ({voice_name})...")
    config["tts_pipeline"] = Kokoro(str(KOKORO_MODEL), str(KOKORO_VOICES))
    config["kokoro_voice"] = voice_name

    # Load ONLY this persona's wake word model
    oww_model, wake_key, wake_label = load_wake_word_for_persona(
        persona_name, persona_dir, config
    )
    config["oww_model"] = oww_model
    config["wake_key"] = wake_key
    config["wake_label"] = wake_label

    # Open persona's isolated SQLite memory database
    db_path = persona_dir / "memory.db"
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            role TEXT NOT NULL,
            content TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT NOT NULL
        )
    """)
    conn.commit()
    return config, conn


def save_memory(conn, fact: str):
    """Saves a permanent fact into the persona's memory.db."""
    conn.execute("INSERT INTO memories (fact) VALUES (?)", (fact.strip(),))
    conn.commit()


def get_memories(conn) -> str:
    """Formats all saved facts to inject into the system prompt."""
    rows = conn.execute("SELECT fact FROM memories ORDER BY id ASC").fetchall()
    if not rows:
        return ""
    facts = "\n".join(f"- {r[0]}" for r in rows)
    return f"\n\nThings you remember about the user:\n{facts}"


def get_history(conn, system_prompt: str, limit: int = 30):
    """Grabs the last 30 messages + all permanent facts from memory.db."""
    full_prompt = system_prompt + get_memories(conn)
    rows = conn.execute(
        "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    rows.reverse()

    messages = [{"role": "system", "content": full_prompt}]
    for role, content in rows:
        messages.append({"role": role, "content": content})
    return messages


def save_message(conn, role: str, content: str):
    """Saves a message permanently into memory.db."""
    conn.execute("INSERT INTO messages (role, content) VALUES (?, ?)", (role, content))
    conn.commit()


def speak(text: str, kokoro_model, voice_name: str):
    """One-shot speech playback via sounddevice (used for short system confirmations)."""
    if kokoro_model is None or not text.strip():
        return

    spinner = ThinkingSpinner("Generating voice")
    spinner.start()
    try:
        samples, sample_rate = kokoro_model.create(
            text, voice=voice_name, speed=1.0, lang="en-gb"
        )
    finally:
        spinner.stop()

    sd.play(samples, sample_rate)
    sd.wait()


def wait_for_wake_word(oww_model, wake_key: str, wake_label: str, threshold: float = 0.5):
    """Listens in 80ms chunks until the active persona's wake word is detected."""
    chunk_size = 1280  # 80ms at 16kHz (required by openWakeWord)
    print(f"\n[Wake] Waiting for '{wake_label}'...")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16", blocksize=chunk_size) as stream:
        while True:
            data, _ = stream.read(chunk_size)
            audio_chunk = data.squeeze()
            prediction = oww_model.predict(audio_chunk)
            score = prediction.get(wake_key, 0.0)
            if score >= threshold:
                oww_model.reset()
                winsound.Beep(880, 120)  # Quick chime to confirm wake
                print(f"[Wake] Detected '{wake_label}'! (confidence: {score:.2f})")
                return


def record_audio(
    silence_threshold: float = 0.015,
    silence_duration: float = 1.2,
    max_wait: float = 10.0,
) -> np.ndarray:
    """Records from the mic and automatically stops after you finish speaking."""
    chunk_size = int(SAMPLE_RATE * 0.05)  # 50ms chunks
    frames = []
    speaking = False
    silent_chunks = 0
    max_silent_chunks = int(silence_duration / 0.05)
    max_wait_chunks = int(max_wait / 0.05)
    total_chunks = 0

    print("[Mic] Listening... (just start speaking)")
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=chunk_size) as stream:
        while True:
            data, _ = stream.read(chunk_size)
            volume = float(np.sqrt(np.mean(data ** 2)))  # RMS loudness
            total_chunks += 1

            if volume > silence_threshold:
                if not speaking:
                    speaking = True
                    print("[Mic] Hearing you...")
                silent_chunks = 0
                frames.append(data.copy())
            elif speaking:
                silent_chunks += 1
                frames.append(data.copy())
                if silent_chunks >= max_silent_chunks:
                    break
            elif total_chunks >= max_wait_chunks:
                # Timed out waiting for speech
                return np.array([], dtype="float32")

    return np.concatenate(frames, axis=0).squeeze()


def transcribe(stt_model, audio_data: np.ndarray) -> str:
    """Transcribes the NumPy audio array directly (bypasses PyAV & disk I/O)."""
    t0 = time.perf_counter()
    segments, _ = stt_model.transcribe(audio_data, beam_size=1, language="en")
    text = " ".join(seg.text for seg in segments).strip()
    print(f"[STT] Transcribed in {time.perf_counter() - t0:.2f}s: \"{text}\"")
    return text


def main():
    print("[STT] Loading faster-whisper (tiny.en)...")
    stt_model = WhisperModel("tiny.en", device="cpu", compute_type="int8")

    current_name = "jarvis"
    config, conn = load_persona(current_name)
    print(
        f"\n[Vesper] Active: {config['name']} | LED: {config['led_color'].upper()} "
        f"| Model: {config['model']} | Wake Word: '{config['wake_label']}'"
    )
    print(
        "Say the active wake word once to start a conversation. "
        "Commands: 'remember that...', 'switch friday', 'switch jarvis', 'go to sleep', or 'quit'.\n"
    )

    in_conversation = False

    while True:
        if not in_conversation:
            wait_for_wake_word(
                config["oww_model"],
                config["wake_key"],
                config["wake_label"],
            )
            in_conversation = True

        audio_data = record_audio()
        if audio_data.size == 0:
            print("[Wake] Going back to sleep (silence timeout).")
            in_conversation = False
            continue

        user_input = transcribe(stt_model, audio_data)
        if not user_input:
            continue

        lower_input = user_input.lower().strip(".,!? ")

        if lower_input in ("quit", "exit", "goodbye", "terminate the program", "shut down"):
            break

        # Manual sleep command
        if lower_input in ("go to sleep", "sleep", "stop listening", "never mind"):
            print("[Wake] Going back to sleep.")
            in_conversation = False
            continue

        # Voice persona switching
        if "switch to friday" in lower_input or lower_input == "switch friday":
            target = "friday"
        elif "switch to jarvis" in lower_input or lower_input == "switch jarvis":
            target = "jarvis"
        elif lower_input.startswith("switch "):
            target = lower_input.split(" ", 1)[1].strip()
        else:
            target = None

        if target:
            try:
                conn.close()
                config, conn = load_persona(target)
                current_name = target
                print(
                    f"\n[Vesper] Switched to {config['name']} | LED: {config['led_color'].upper()} "
                    f"| Model: {config['model']} | Wake Word: '{config['wake_label']}'\n"
                )
                speak(f"{config['name']} online.", config["tts_pipeline"], config["kokoro_voice"])
                in_conversation = False  # Forces wake word immediately after switching
            except FileNotFoundError as e:
                print(f"[Vesper] {e}\n")
                config, conn = load_persona(current_name)
            continue

        # Save permanent facts when the user says "remember that..."
        if lower_input.startswith("remember that "):
            fact = user_input[len("remember that "):].strip()
            save_memory(conn, fact)
            reply = f"Got it—I'll remember that {fact}."
            print(f"{config['name']}: {reply}\n")
            speak(reply, config["tts_pipeline"], config["kokoro_voice"])
            continue

        save_message(conn, "user", user_input)
        messages = get_history(conn, config["system_prompt"])

        # Stream LLM reply + stream Kokoro TTS over one continuous audio stream
        t_start = time.perf_counter()
        first_token_time = None
        full_reply = ""
        sentence_buf = ""
        first_chunk_sent = False
        done_reason = None
        eval_count = None
        stripped_prefix = False
        prefix = f"{config['name']}:"

        speaker = SentenceSpeaker(config["tts_pipeline"], config["kokoro_voice"])
        speaker.start()

        spinner = ThinkingSpinner(f"{config['name']} is thinking")
        spinner.start()

        try:
            stream = ollama.chat(
                model=config["model"],
                messages=messages,
                stream=True,
                keep_alive=-1,
                options={
                    "num_predict": -1,
                    "num_ctx": 2048,
                },
            )
            for chunk in stream:
                token = chunk["message"]["content"]
                if first_token_time is None and token:
                    first_token_time = time.perf_counter() - t_start
                    spinner.stop()
                    print(f"{config['name']}: ", end="", flush=True)
                print(token, end="", flush=True)
                full_reply += token
                sentence_buf += token

                # Strip accidental "Jarvis:" or "Friday:" prefix before speaking
                if not stripped_prefix and len(sentence_buf) >= len(prefix):
                    if sentence_buf.lstrip().lower().startswith(prefix.lower()):
                        sentence_buf = sentence_buf.lstrip()[len(prefix):].lstrip()
                    stripped_prefix = True

                # Push completed opening clause (5+ words) OR full sentences to Kokoro
                if not first_chunk_sent and len(sentence_buf.split()) >= 5:
                    clause_parts = re.split(r"(?<=[,;:.!?—])[\s\n]+", sentence_buf, maxsplit=1)
                    if len(clause_parts) > 1:
                        speaker.push(clause_parts[0])
                        sentence_buf = clause_parts[1]
                        first_chunk_sent = True
                else:
                    parts = re.split(r"(?<=[.!?])[\s\n]+", sentence_buf)
                    if len(parts) > 1:
                        for complete in parts[:-1]:
                            speaker.push(complete)
                            first_chunk_sent = True
                        sentence_buf = parts[-1]

                if chunk.get("done"):
                    done_reason = chunk.get("done_reason")
                    eval_count = chunk.get("eval_count")
        finally:
            spinner.stop()

        # Flush any leftover text that didn't end with punctuation
        if sentence_buf.strip():
            speaker.push(sentence_buf)

        total_time = time.perf_counter() - t_start
        if first_token_time is not None:
            print(
                f"\n[Timer] First word: {first_token_time:.2f}s | Total LLM: {total_time:.2f}s "
                f"| Tokens: {eval_count} | Reason: {done_reason}"
            )
        else:
            print(f"\n[Timer] No reply generated ({total_time:.2f}s)")

        clean_reply = full_reply.strip()
        if clean_reply.lower().startswith(prefix.lower()):
            clean_reply = clean_reply[len(prefix):].strip()

        save_message(conn, "assistant", clean_reply)

        # Wait for the remaining queued audio to finish playing before reopening the mic
        speaker.finish()
        print()

    conn.close()


if __name__ == "__main__":
    main()