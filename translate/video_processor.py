import base64
import json
import librosa
import numpy as np
from gradio_client import Client
import os
from deepgram import DeepgramClient, PrerecordedOptions
from gradio_client import Client
import requests
import subprocess
from openai import OpenAI
import asyncio
import re
import torch
import urllib.parse
from faster_whisper import WhisperModel
from moviepy.editor import VideoFileClip
from pydub import AudioSegment
from scipy.io.wavfile import write
from scipy.signal import butter, lfilter, resample
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
from tqdm import tqdm
from transformers import pipeline
from yandex_cloud_ml_sdk import YCloudML
import srt
import datetime
import tempfile
import noisereduce as nr
from pydantic import BaseModel
from dotenv import load_dotenv
import requests
from urllib.parse import urlparse
import tempfile
import os

from pydub import AudioSegment
from tqdm import tqdm
from main.config import Settings
from main.schemas import Params
from translate.helpers import (merge_timestamps, highpass_filter, llm_response,
                     call_yandex_tts_api, call_tatar_tts_api)

def download_file_from_s3(s3_url: str, save_path: str):
    key = os.path.basename(s3_url)
    os.makedirs(save_path, exist_ok=True)
    file_location = os.path.join(save_path, key)

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.download_file(
                Settings.S3_BUCKET, key, file_location)
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))
    else:
        raise RuntimeError(f"S3 download error: {last_err}")

    return file_location


def merge_segments(items, min_pause=0.8, min_length=20):
    merged = []
    current = None
    for item in items:
        text = item['text'].strip()
        if not text:
            continue
        if current is None:
            current = {
                'start': item['start'],
                'end': item['end'],
                'text': text,
                'text_tat': item.get('text_tat', ''),
                'language': item.get('language', 'unknown')
            }
        else:
            pause = item['start'] - current['end']
            if ((pause < min_pause) or (len(current['text']) < min_length) or
                    (not current['text'].endswith(('.', '!', '?', '...')))) and item.get('language') == current['language']:
                current['text'] += ' ' + text
                current['text_tat'] += ' ' + item.get('text_tat', '')
                current['end'] = item['end']
            else:
                merged.append(current)
                current = {
                    'start': item['start'],
                    'end': item['end'],
                    'text': text,
                    'text_tat': item.get('text_tat', ''),
                    'language': item.get('language', 'unknown')
                }
    if current:
        merged.append(current)
    return merged


def extract_audio(video_path, output_audio):
    video = VideoFileClip(video_path)
    video.audio.write_audiofile(output_audio, fps=44100)
    video_duration = video.duration
    video.close()
    return video_duration


def detect_speech_timestamps(audio_path):
    wav = read_audio(audio_path, sampling_rate=Settings.SAMPLE_RATE)
    model = load_silero_vad()
    speech_timestamps = get_speech_timestamps(
        wav,
        model,
        min_speech_duration_ms=100,
        min_silence_duration_ms=200,
        return_seconds=True
    )
    merged_timestamps = merge_timestamps(speech_timestamps, min_pause=0.8)
    print(f'THIS IS SHIT:{merged_timestamps}')
    return merged_timestamps


async def transcribe_audio(audio_path, timestamps, language):
    if language == 'rus_Latn':
        return await transcribe_and_translate_audio_rus(audio_path, timestamps)
    else:
        return transcribe_and_translate_audio_tat(audio_path, timestamps)


async def transcribe_and_translate_audio_rus(audio_path, timestamps):
    items = []
    dg_client = DeepgramClient(Settings.DEEPGRAM_API_KEY)

    async def process_segment(seg):
        try:
            start_ms = int((max(seg["start"] - 0.4, 0)) * 1000)
            end_ms = int(seg["end"] * 1000)
            segment_audio = AudioSegment.from_wav(audio_path)[start_ms:end_ms]
            segment_audio = segment_audio.set_frame_rate(
                Settings.SAMPLE_RATE).set_channels(1)

            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_filename = temp_file.name

            segment_audio.export(temp_filename, format="wav")

            try:
                with open(temp_filename, "rb") as audio_file:
                    buffer_data = audio_file.read()

                options = PrerecordedOptions(
                    punctuate=True,
                    language="ru",
                    model="whisper"
                )

                last_err = None
                for attempt in range(3):
                    try:
                        response = dg_client.listen.prerecorded.v("1").transcribe_file(
                            {"buffer": buffer_data},
                            options
                        )
                        break
                    except Exception as e:
                        last_err = str(e)
                        import time
                        time.sleep(1 * (attempt + 1))
                if response is None:
                    raise RuntimeError(f"Deepgram error: {last_err}")

                # Получаем транскрипцию
                if response.results and response.results.channels:
                    text_rus = response.results.channels[0].alternatives[0].transcript.strip(
                    )
                else:
                    text_rus = ""

                text_tat = ""

                # Перевод через YandexGPT, если есть текст
                if text_rus:
                    corrected_json_str = llm_response(
                        text_rus,
                        Settings.CORRECT_RUS_TEXT_PROMPT
                    )
                    # try:
                    #     corrected_data = safe_parse_json(corrected_json_str)
                    #     text_rus = (corrected_data.get("text", ""))
                    #     print(text_rus)
                    #     #.strip())
                    #     text_tat = translate_text(text_rus, 'rus2tat')
                    # except Exception as e:
                    #     print(f"Ошибка при разборе JSON от YandexGPT: {e}")
                    try:
                        parsed = json.loads(corrected_json_str)
                        print(parsed)
                        text_tat = parsed.get("tat", "")
                        print(text_tat)
                        text_rus = parsed.get("rus", "")
                        print(text_rus)
                    except json.JSONDecodeError as e:
                        print("Ошибка парсинга JSON:", e)
                else:
                    text_rus = ""
                    text_tat_corrected = ""

                # Добавляем результат
                items.append({
                    "start": seg["start"],
                    "end": seg["end"],
                    "text": text_rus,
                    "language": "ru" if text_rus else "unknown",
                    "text_tat": text_tat
                })

                print(
                    f"Обработан сегмент {seg['start']}-{seg['end']}: {text_rus}")

                return True

            finally:
                # Всегда удаляем временный файл
                if os.path.exists(temp_filename):
                    os.unlink(temp_filename)

        except Exception as e:
            print(
                f"Ошибка при обработке сегмента {seg['start']}-{seg['end']}: {e}")

            # Добавляем пустой элемент в случае ошибки
            items.append({
                "start": seg["start"],
                "end": seg["end"],
                "text": "",
                "language": "error",
                "text_tat": ""
            })
            return False

    tasks = []
    for seg in timestamps:
        tasks.append(process_segment(seg))

    results = await asyncio.gather(*tasks, return_exceptions=True)

    items.sort(key=lambda x: x["start"])

    return items


def transcribe_and_translate_audio_tat(audio_path, timestamps):
    results = []
    audio_full = AudioSegment.from_file(audio_path)

    for seg in tqdm(timestamps, desc="Tatsoft ASR segments"):
        start_s = max(seg["start"] - 0.4, 0)
        end_s = seg["end"]
        start_ms = int(start_s * 1000)
        end_ms = int(end_s * 1000)
        segment_audio = audio_full[start_ms:end_ms]
        segment_audio = segment_audio.set_frame_rate(16000).set_channels(1)

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
            segment_audio.export(tmp_path, format="wav")

        files = {"file": open(tmp_path, "rb")}
        params = {"model": "new_model", "punct_and_lang_models": 'true'}
        last_err = None
        response = None
        for attempt in range(3):
            try:
                response = requests.post(
                    'https://tat-asr.api.translate.tatar/listening/', files=files, params=params)
                break
            except requests.exceptions.RequestException as e:
                last_err = str(e)
                import time
                time.sleep(1 * (attempt + 1))
        if response is None:
            print(f"Ошибка Tatsoft ASR API: {last_err}")
            continue
        files["file"].close()
        os.unlink(tmp_path)

        if response.status_code != 200:
            print(
                f"Ошибка Tatsoft ASR API: {response.status_code}, {response.text}")
            continue

        resp_json = response.json()
        text_tat = resp_json.get("text", "").strip()
        print(text_tat)
        text_rus = ""
        if text_tat:
            corrected_json_str = llm_response(
                text_tat, Settings.CORRECT_TAT_TEXT_PROMPT)
            try:
                parsed = json.loads(corrected_json_str)
                print(parsed)
                text_tat = parsed.get("tat", "")
                print(text_tat)
                text_rus = parsed.get("rus", "")
                print(text_rus)
            except json.JSONDecodeError as e:
                print("Ошибка парсинга JSON:", e)

        else:
            text_rus = ""

        results.append({
            "start": seg["start"],
            "end": seg["end"],
            "text": text_rus,
            "text_tat": text_tat,
            "language": "tt"
        })

    return results


def generate_tts_segments(items, params: Params, segments_dir, keep_original_non_russian, audio_path, language):
    if language == 'rus_Latn':
        return generate_tts_segments_tat(items, params, segments_dir, keep_original_non_russian, audio_path)
    else:
        return generate_tts_segments_rus(items, params, segments_dir, keep_original_non_russian, audio_path)


def generate_tts_segments_rus(items, params: Params, segments_dir, keep_original_non_russian, audio_path):
    audio_segments = []
    for it in tqdm(items, desc="Синтез речи"):
        start_ms = int(it["start"] * 1000)
        segment_filename = f"{segments_dir}/segment_{it['start']}-{it['end']}_{'ru' if it['language'] == 'ru' else 'orig'}.wav"
        expected_duration = it['end'] - it['start']
        if it['language'] == 'tt' and it.get("text"):
            print('start')
            audio_np = call_yandex_tts_api(it["text"], 'alena')
            if audio_np is None:
                print(
                    f"[ERROR] Сегмент {it['start']}–{it['end']}: Ошибка синтеза речи")
                continue
            if np.max(np.abs(audio_np)) > 1.0:
                audio_np = audio_np / np.max(np.abs(audio_np))
            elif np.max(np.abs(audio_np)) < 0.1:
                print(
                    f"[WARNING] Амплитуда сегмента {it['start']}–{it['end']} слишком низкая")
            audio_np = nr.reduce_noise(y=audio_np, sr=Settings.SAMPLE_RATE)
            audio_np = highpass_filter(
                audio_np, cutoff=150, fs=Settings.SAMPLE_RATE)
            audio_int16 = (audio_np * 32767).astype(np.int16)
            write(segment_filename, Settings.SAMPLE_RATE, audio_int16)
            audio_tensor = torch.from_numpy(audio_int16).float() / 32767
            audio_segments.append((audio_tensor, start_ms, expected_duration))
        elif keep_original_non_russian and it['text_tat']:
            original_segment = AudioSegment.from_wav(
                audio_path)[int(it["start"]*1000):int(it["end"]*1000)]
            original_segment = original_segment.set_frame_rate(
                Settings.SAMPLE_RATE).set_channels(1)
            audio_np = np.array(
                original_segment.get_array_of_samples(), dtype=np.float32) / 32767
            if audio_np is None:
                print(
                    f"[ERROR] Сегмент {it['start']}–{it['end']}: Ошибка синтеза речи")
                continue
            if np.max(np.abs(audio_np)) > 1.0:
                audio_np = audio_np / np.max(np.abs(audio_np))
            elif np.max(np.abs(audio_np)) < 0.1:
                print(
                    f"[WARNING] Амплитуда оригинального сегмента {it['start']}–{it['end']} слишком низкая")
            actual_duration = len(audio_np) / Settings.SAMPLE_RATE
            if abs(actual_duration - expected_duration) > 2.0:
                print(
                    f"[WARNING] Аномальная длина сегмента {it['start']}–{it['end']}")
            audio_int16 = (audio_np * 32767).astype(np.int16)
            write(segment_filename, Settings.SAMPLE_RATE, audio_int16)
            audio_tensor = torch.from_numpy(audio_np)
            audio_segments.append((audio_tensor, start_ms, expected_duration))
    return audio_segments


def generate_tts_segments_tat(items, params: Params, segments_dir, keep_original_non_russian, audio_path):
    audio_segments = []
    for it in tqdm(items, desc="Синтез речи"):
        start_ms = int(it["start"] * 1000)
        segment_filename = f"{segments_dir}/segment_{it['start']}-{it['end']}_{'tat' if it['language'] == 'ru' else 'orig'}.wav"
        expected_duration = it['end'] - it['start']
        if it['language'] == 'ru' and it.get("text_tat"):
            audio_np, api_sample_rate, error_msg = call_tatar_tts_api(
                params.speaker, it["text_tat"])
            if error_msg:
                print(
                    f"[ERROR] Сегмент {it['start']}–{it['end']}: {error_msg}")
                continue
            if api_sample_rate != Settings.SAMPLE_RATE:
                orig_samples = len(audio_np)
                orig_duration = orig_samples / api_sample_rate
                num_samples = int(orig_duration * Settings.SAMPLE_RATE)
                audio_np = resample(audio_np, num_samples)
            if np.max(np.abs(audio_np)) > 1.0:
                audio_np = audio_np / np.max(np.abs(audio_np))
            elif np.max(np.abs(audio_np)) < 0.1:
                print(
                    f"[WARNING] Амплитуда сегмента {it['start']}–{it['end']} слишком низкая")
            audio_np = nr.reduce_noise(y=audio_np, sr=Settings.SAMPLE_RATE)
            audio_np = highpass_filter(
                audio_np, cutoff=150, fs=Settings.SAMPLE_RATE)
            audio_int16 = (audio_np * 32767).astype(np.int16)
            write(segment_filename, Settings.SAMPLE_RATE, audio_int16)
            audio_tensor = torch.from_numpy(audio_int16).float() / 32767
            audio_segments.append((audio_tensor, start_ms, expected_duration))
        elif keep_original_non_russian and it['text']:
            original_segment = AudioSegment.from_wav(
                audio_path)[int(it["start"]*1000):int(it["end"]*1000)]
            original_segment = original_segment.set_frame_rate(
                Settings.SAMPLE_RATE).set_channels(1)
            audio_np = np.array(
                original_segment.get_array_of_samples(), dtype=np.float32) / 32767
            if np.max(np.abs(audio_np)) > 1.0:
                audio_np = audio_np / np.max(np.abs(audio_np))
            elif np.max(np.abs(audio_np)) < 0.1:
                print(
                    f"[WARNING] Амплитуда оригинального сегмента {it['start']}–{it['end']} слишком низкая")
            actual_duration = len(audio_np) / Settings.SAMPLE_RATE
            if abs(actual_duration - expected_duration) > 2.0:
                print(
                    f"[WARNING] Аномальная длина сегмента {it['start']}–{it['end']}")
            audio_int16 = (audio_np * 32767).astype(np.int16)
            write(segment_filename, Settings.SAMPLE_RATE, audio_int16)
            audio_tensor = torch.from_numpy(audio_np)
            audio_segments.append((audio_tensor, start_ms, expected_duration))
    return audio_segments


def concatenate_audio(audio_segments, items, video_duration, audio_path, params: Params):
    audio_segments = sorted(audio_segments, key=lambda x: x[1])
    items = sorted(items, key=lambda x: x['start'])
    original_audio = AudioSegment.from_wav(audio_path).set_frame_rate(
        Settings.SAMPLE_RATE).set_channels(1)
    original_audio_np = np.array(
        original_audio.get_array_of_samples(), dtype=np.float32) / 32767
    original_audio_tensor = torch.from_numpy(original_audio_np).float()
    total_samples = int(video_duration * Settings.SAMPLE_RATE)
    full_audio = original_audio_tensor[:total_samples].clone()
    if len(full_audio) < total_samples:
        full_audio = torch.cat(
            [full_audio, torch.zeros(total_samples - len(full_audio))])
    for (segment_tensor, start_ms, expected_duration), item in zip(audio_segments, items):
        actual_duration = len(segment_tensor) / Settings.SAMPLE_RATE
        item_start_ms = int(item['start'] * 1000)
        if abs(start_ms - item_start_ms) > 100:
            print(
                f"[WARNING] Несоответствие таймингов: start_ms={start_ms}ms, item_start_ms={item_start_ms}ms")
        start_sample = int(start_ms * Settings.SAMPLE_RATE / 1000)
        end_sample = start_sample + len(segment_tensor)
        mute_start_sample = max(0, start_sample - 40000)
        mute_end_sample = min(len(full_audio), end_sample + 40000)
        if end_sample > len(full_audio):
            segment_tensor = segment_tensor[:len(full_audio) - start_sample]
            end_sample = len(full_audio)
        segment_tensor = segment_tensor / \
            torch.max(torch.abs(segment_tensor)) * params.tatarAudioVolume
        fade_samples = 40000
        if mute_start_sample < start_sample:
            fade_out = np.linspace(
                1.0, params.audioVolume, start_sample - mute_start_sample)
            full_audio[mute_start_sample:start_sample] *= torch.from_numpy(
                fade_out).float()
        full_audio[start_sample:end_sample] *= params.audioVolume
        if end_sample < mute_end_sample:
            fade_in = np.linspace(params.audioVolume, 1.0,
                                  mute_end_sample - end_sample)
            full_audio[end_sample:mute_end_sample] *= torch.from_numpy(
                fade_in).float()
        full_audio[start_sample:end_sample] += segment_tensor
    audio_np = full_audio.cpu().numpy()
    if np.max(np.abs(audio_np)) > 1.0:
        audio_np = audio_np / np.max(np.abs(audio_np))
    audio_int16 = (audio_np * 32767).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        write(temp_file.name, Settings.SAMPLE_RATE, audio_int16)
    return temp_file.name


def generate_subtitles(items, subtitle_path, language):
    subtitles = []
    for i, item in enumerate(items):
        start = datetime.timedelta(seconds=item['start'])
        end = datetime.timedelta(seconds=item['end'])

        text = item['text_tat' if language == 'rus_Latn' else 'text']
        subtitles.append(srt.Subtitle(
            index=i+1, start=start, end=end, content=text))
    with open(subtitle_path, 'w', encoding='utf-8') as f:
        f.write(srt.compose(subtitles))


def create_video_with_audio(video_path, audio_path, output_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"[ERROR] Входное видео не найдено: {video_path}")
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"[ERROR] Аудиофайл не найден: {audio_path}")
    try:
        subprocess.run("ffmpeg -version", shell=True, check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError("[ERROR] ffmpeg не установлен или недоступен")
    cmd = f'ffmpeg -y -i "{video_path}" -i "{audio_path}" -c:v copy -c:a aac -map 0:v:0 -map 1:a:0 "{output_path}"'
    print(cmd)
    try:
        result = subprocess.run(cmd, shell=True, check=True,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(f"[DEBUG] Вывод ffmpeg: {result.stdout}")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Ошибка выполнения ffmpeg: {e.stderr}")
        raise RuntimeError(f"[ERROR] Не удалось создать видео")
    return output_path


def create_video_with_subtitles(video_path, subtitle_path, output_path):
    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"[ERROR] Входное видео не найдено: {video_path}")
    if not os.path.exists(subtitle_path):
        raise FileNotFoundError(
            f"[ERROR] Файл субтитров не найден: {subtitle_path}")

    try:
        subprocess.run(["ffmpeg", "-version"], check=True,
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except (subprocess.CalledProcessError, FileNotFoundError):
        raise RuntimeError("[ERROR] ffmpeg не установлен или недоступен")

    cmd_nvenc = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vf", f"subtitles={subtitle_path}",
        "-c:v", "h264_nvenc",
        "-preset", "p7",
        "-c:a", "copy",
        output_path
    ]
    cmd_x264 = [
        "ffmpeg",
        "-y",
        "-i", video_path,
        "-vf", f"subtitles={subtitle_path}",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-c:a", "copy",
        output_path
    ]

    try:
        result = subprocess.run(
            cmd_nvenc, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        print(f"[DEBUG] Вывод ffmpeg (nvenc): {result.stdout}")
    except subprocess.CalledProcessError as e:
        print(f"[WARN] NVENC недоступен, переключаемся на libx264: {e.stderr}")
        try:
            result = subprocess.run(
                cmd_x264, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            print(f"[DEBUG] Вывод ffmpeg (x264): {result.stdout}")
        except subprocess.CalledProcessError as e2:
            print(f"[ERROR] Ошибка выполнения ffmpeg (x264): {e2.stderr}")
            raise RuntimeError(
                f"[ERROR] Не удалось создать видео с субтитрами")

    return output_path
