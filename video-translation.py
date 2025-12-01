import os
import json
import torch
import streamlit as st
import time
import warnings
from parler_tts import ParlerTTSForConditionalGeneration
from IndicTransToolkit.processor import IndicProcessor
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import whisper
import soundfile as sf
import numpy as np
from pydub import AudioSegment
from moviepy.editor import VideoFileClip, AudioFileClip
import shutil
import subprocess
import re
from pytube import YouTube


warnings.filterwarnings("ignore")
temp_dir = "temp"
segment_dir = os.path.join(temp_dir, "segments")
os.makedirs(segment_dir, exist_ok=True)
log_file = os.path.join(temp_dir, "process_log.txt")

def log_time(step, start_time, end_time):
    with open(log_file, "a") as f:
        f.write(f"{step}: Start Time = {start_time:.2f}, End Time = {end_time:.2f}, Total Time = {end_time - start_time:.2f} seconds\n")

def extract_audio(video_path):
    audio_path = os.path.join(temp_dir, "extracted_audio.wav")
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(audio_path, codec="pcm_s16le")
    return audio_path

def split_text_into_segments(text):
    segments = re.split(r'(?<=[.!?])\s+', text)
    return segments

def transcribe_audio(audio_path):
    whisper_model = whisper.load_model("medium")
    result = whisper_model.transcribe(audio_path, word_timestamps=True)

    processed_segments = []
    for segment in result["segments"]:
        text_segments = split_text_into_segments(segment["text"])
        start_time = segment["start"]
        for text in text_segments:
            text = text.strip()
            if text:
                end_time = start_time + len(text) / 15  # Approximate duration based on average speech rate
                if processed_segments and processed_segments[-1]["end"] > start_time:
                    processed_segments[-1]["end"] = start_time
                processed_segments.append({"start": round(start_time, 3), "end": round(end_time, 3), "text": text})
                start_time = end_time

    # Remove segments containing only punctuation
    processed_segments = [s for s in processed_segments if not re.match(r'^\W+$', s["text"].strip())]

    transcript_data = processed_segments
    del whisper_model
    torch.cuda.empty_cache()
    transcript_json = os.path.join(temp_dir, "transcript.json")
    json.dump(transcript_data, open(transcript_json, "w", encoding="utf-8"), indent=4)
    return transcript_json

def translate_text(transcript_json, target_lang):
    start_time = time.time()
    lang_to_code = {
        "Tamil": "tam_Taml",
        "Malayalam": "mal_Mlym",
        "Kannada": "kan_Knda",
        "Telugu": "tel_Telu",
        "Hindi": "hin_Deva",
        "English": "eng_Latn"
    }
    target_code = lang_to_code.get(target_lang)
    if not target_code:
        st.error(f"Unsupported target language: {target_lang}")
        return None
    model_name = "prajdabre/rotary-indictrans2-en-indic-1B"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ip = IndicProcessor(inference=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, torch_dtype=torch.float16, trust_remote_code=True,attn_implementation="flash_attention_2").to(device)
    try:
        with open(transcript_json, "r", encoding="utf-8") as f:
            transcript = json.load(f)
    except Exception as e:
        st.error(f"Error loading transcript JSON file: {e}")
        return None
    translated_segments = []
    for segment in transcript:
        try:
            english_text = segment["text"]
            batch = ip.preprocess_batch([english_text], src_lang="eng_Latn", tgt_lang=target_code)
            batch = tokenizer(batch, padding="longest", truncation=True, max_length=2048, return_tensors="pt").to(device)
            with torch.inference_mode():
                outputs = model.generate(
                    **batch,
                    num_beams=10,
                    length_penalty=1.5,
                    repetition_penalty=2.0,
                    num_return_sequences=1,
                    max_new_tokens=2048,
                    early_stopping=True
                )
            translated_text = tokenizer.batch_decode(outputs, skip_special_tokens=True, clean_up_tokenization_spaces=True)[0]
            translated_text = ip.postprocess_batch([translated_text], lang=target_code)[0]
            translated_segments.append({
                "start": segment["start"],
                "end": segment["end"],
                "text": translated_text
            })
        except Exception as e:
            st.error(f"Error translating text: {e}")
            return None
    translated_json = os.path.join(temp_dir, "translated_transcript.json")
    with open(translated_json, "w", encoding="utf-8") as f:
        json.dump(translated_segments, f, ensure_ascii=False, indent=4)
    end_time = time.time()
    log_time("Translation", start_time, end_time)
    return translated_json

def adjust_audio_speed_ffmpeg(input_audio, target_duration, output_audio):
    """
    Adjusts the playback speed of the generated speech to precisely match the target duration.
    Uses FFmpeg's atempo filter for real-time speed correction.
    """
    audio = AudioSegment.from_wav(input_audio)
    original_duration = len(audio) / 1000  # Convert ms to seconds

    if original_duration <= 0:
        return input_audio  # Avoid processing empty or invalid files

    speed_factor = original_duration / target_duration
    speed_factor = max(1.0, min(speed_factor, 2.0))  # Keep factor in a reasonable range

    command = [
        "ffmpeg", "-i", input_audio, "-filter:a",
        f"atempo={speed_factor}", "-y", output_audio
    ]
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    return output_audio


def generate_speech(model, tokenizer, text, target_duration, output_audio_path):
    """
    Generates speech for a given text and adjusts playback speed dynamically
    to precisely match the target duration.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Use ParlerTTS description (optional for voice quality)
    description_tokenizer = AutoTokenizer.from_pretrained(model.config.text_encoder._name_or_path)
    description_input_ids = description_tokenizer("Divya's voice is monotone yet slightly fast in delivery.", return_tensors="pt").to(device)

    prompt_input_ids = tokenizer(text, return_tensors="pt").to(device)

    # Generate speech
    generation = model.generate(
        input_ids=description_input_ids.input_ids,
        attention_mask=description_input_ids.attention_mask,
        prompt_input_ids=prompt_input_ids.input_ids,
        prompt_attention_mask=prompt_input_ids.attention_mask,
        max_new_tokens=1024
    )

    audio_arr = generation.cpu().numpy().squeeze()
    sf.write(output_audio_path, audio_arr, model.config.sampling_rate)

    # Load generated audio to measure duration
    generated_audio = AudioSegment.from_wav(output_audio_path)
    generated_duration = len(generated_audio) / 1000  # Convert ms to seconds

    # Compute CPS (Characters Per Second)
    cps = len(text) / generated_duration if generated_duration > 0 else 0

    # If the duration is off by more than ±10%, adjust speed
    if abs(generated_duration - target_duration) / target_duration > 0.1:
        speed_factor = generated_duration / target_duration
        adjusted_audio_path = output_audio_path.replace(".wav", "_adjusted.wav")

        # Apply precise speed adjustment using FFmpeg
        adjust_audio_speed_ffmpeg(output_audio_path, target_duration, adjusted_audio_path)
        return adjusted_audio_path, cps

    return output_audio_path, cps  # Return the generated audio and calculated CPS

def merge_audio(translated_json):
    """ Merges speech audio segments, dynamically adjusting CPS for each segment and logging timing info. """
    with open(translated_json, "r", encoding="utf-8") as f:
        segments = json.load(f)

    output_audio = AudioSegment.silent(duration=0)
    model = ParlerTTSForConditionalGeneration.from_pretrained("ai4bharat/indic-parler-tts").to("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("ai4bharat/indic-parler-tts")

    log_output = []

    for i, segment in enumerate(segments):
        audio_path = os.path.join(segment_dir, f"{i}.wav")

        next_start = segments[i + 1]["start"] if i + 1 < len(segments) else segment["end"]
        segment_duration = max(0.1, next_start - segment["start"])  # Ensure min duration > 0

        # Generate speech with adaptive CPS
        adjusted_audio_path, cps = generate_speech(model, tokenizer, segment["text"], segment_duration, audio_path)

        # Load the adjusted audio
        segment_audio = AudioSegment.from_wav(adjusted_audio_path)
        actual_duration = len(segment_audio) / 1000  # Convert to seconds

        # Calculate silence gap (if any)
        silence_gap = max(0, segment["start"] * 1000 - len(output_audio))
        if silence_gap > 0:
            output_audio += AudioSegment.silent(duration=silence_gap)

        output_audio += segment_audio

        # Log the precise details
        log_entry = f"Segment {i}: Start = {segment['start']:.3f}, End = {segment['end']:.3f}, " \
                    f"Target Duration = {segment_duration:.3f}, Actual Duration = {actual_duration:.3f}, " \
                    f"CPS = {cps:.3f}, Silence Gap = {silence_gap / 1000:.3f} sec"
        log_output.append(log_entry)

    # Save log to a file
    log_file = os.path.join(temp_dir, "cps_log.txt")
    with open(log_file, "w") as f:
        f.write("\n".join(log_output))

    # Print logs
    for log in log_output:
        print(log)

    # Export final audio
    final_audio_path = os.path.join(temp_dir, "final_audio.wav")
    output_audio.export(final_audio_path, format="wav")

    del model, tokenizer
    torch.cuda.empty_cache()

    return final_audio_path




def merge_video_audio(video_path, audio_path):
    from moviepy.editor import VideoFileClip, AudioFileClip
    
    video = VideoFileClip(video_path)
    audio = AudioFileClip(audio_path)
    
    if audio.duration < video.duration:
        silence = AudioSegment.silent(duration=(video.duration - audio.duration) * 1000)
        extended_audio = AudioSegment.from_wav(audio_path) + silence
        extended_audio.export(audio_path, format="wav")
    
    final_video_path = os.path.join(temp_dir, "translated_video.mp4")
    
    # Close moviepy objects
    video.close()
    audio.close()
    
    # Use ffmpeg directly
    command = [
        "ffmpeg", "-i", video_path, "-i", audio_path,
        "-c:v", "copy",  # Copy video stream without re-encoding
        "-c:a", "aac",   # Encode audio as AAC
        "-map", "0:v:0", "-map", "1:a:0",
        "-shortest",
        "-y", final_video_path
    ]
    
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    return final_video_path

st.title("Speech-to-Speech Translation")

uploaded_file = st.file_uploader("Upload a video or audio file", type=["mp4", "wav","webm"])

if uploaded_file:
    video_path = os.path.join(temp_dir, "input_video.mp4" if uploaded_file.name.endswith(".mp4") else "input_audio.wav")

    with open(video_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    target_lang = st.selectbox("Select target language", ["Tamil", "Malayalam", "Kannada", "Telugu", "Hindi", "English"])

    if st.button("Translate Video/Audio"):
        st.info("Processing started...")

        # Extract audio from the video (if applicable)
        audio_path = extract_audio(video_path) if video_path.endswith(".mp4") else video_path

        # Transcribe the audio
        transcript_json = transcribe_audio(audio_path)
        st.success("Transcription complete!")

        # Translate the text
        translated_json = translate_text(transcript_json, target_lang)
        st.success("Translation complete!")

        # Generate final audio
        final_audio_path = merge_audio(translated_json)
        st.success("Final speech audio generated!")

        # If it's a video, merge with the translated audio
        if video_path.endswith(".mp4"):
            final_video_path = merge_video_audio(video_path, final_audio_path)
            st.video(final_video_path)
        else:
            st.audio(final_audio_path)

        st.success("Translation complete!")