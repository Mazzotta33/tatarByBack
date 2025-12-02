from main.config import Settings
import requests
import urllib
import base64
import numpy as np
from yandex_cloud_ml_sdk import YCloudML
from gradio_client import Client
import re
from scipy.signal import butter, lfilter, resample
import json
from pydub import AudioSegment
import io
from scipy.io.wavfile import write


def call_tatar_tts_api(speaker, text):
    try:
        encoded_text = urllib.parse.quote(text)
        params = f"?speaker={speaker}&text={encoded_text}"
        headers = {"accept": "application/json"}
        last_err = None
        for attempt in range(3):
            try:
                response = requests.get(
                    Settings.API_URL + params, headers=headers)
                if response.status_code == 200:
                    data = response.json()
                    if "wav_base64" in data and "sample_rate" in data:
                        base64_audio = data["wav_base64"]
                        sample_rate = data["sample_rate"]
                        try:
                            audio_data = base64.b64decode(base64_audio)
                            audio_np = np.frombuffer(
                                audio_data, dtype=np.int16).astype(np.float32) / 32767
                            return audio_np, sample_rate, None
                        except base64.binascii.Error:
                            return None, None, "Некорректные base64 аудио данные"
                    else:
                        return None, None, f"Отсутствуют ключи 'wav_base64' или 'sample_rate'. Полученные ключи: {list(data.keys())}"
                last_err = f"Код состояния: {response.status_code}"
            except requests.exceptions.RequestException as e:
                last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))
        return None, None, f"Ошибка запроса: {last_err}"
    except requests.exceptions.RequestException as e:
        return None, None, f"Ошибка запроса: {str(e)}"


def call_yandex_tts_api(text, speaker):
    url = "https://tts.api.cloud.yandex.net/speech/v1/tts:synthesize"
    headers = {
        "Authorization": f"Bearer {Settings.IAM_TOKEN}"
    }
    data = {
        "text": text,
        "lang": "ru-RU",
        "voice": speaker,
        "format": "mp3",
        "folderId": Settings.FOLDER_ID
    }

    last_err = None
    for attempt in range(3):
        try:
            response = requests.post(url, headers=headers, data=data)
            break
        except requests.exceptions.RequestException as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))
            response = None
    if response is None:
        print(f"Yandex TTS error: {last_err}")
        return None

    if response.status_code != 200:
        print(f"Yandex TTS error: {response.text}")
        return None

    content_type = response.headers.get("Content-Type")
    if content_type != "audio/mp3":
        print(f"Unexpected content type: {content_type}")
        return None

    mp3_audio = AudioSegment.from_file(
        io.BytesIO(response.content), format="mp3")
    mp3_audio = mp3_audio.set_frame_rate(Settings.SAMPLE_RATE).set_channels(1)

    audio_np = np.array(mp3_audio.get_array_of_samples(),
                        dtype=np.float32) / 32767.0
    return audio_np


def butter_highpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='high', analog=False)
    return b, a


def llm_response(user_text, system_prompt):
    last_err = None
    for attempt in range(3):
        try:
            response = Settings.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_text}

                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))
    print(f"OpenAI chat error: {last_err}")
    return ""


def safe_parse_json(json_str):
    match = re.search(r'\{.*\}', json_str, re.DOTALL)
    if match:
        return json.loads(match.group())
    return None


def highpass_filter(data, cutoff, fs, order=5):
    b, a = butter_highpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y


def merge_timestamps(timestamps, min_pause=0.8):
    merged = []
    current = None
    for ts in timestamps:
        if current is None:
            current = {"start": ts["start"], "end": ts["end"]}
        else:
            pause = ts["start"] - current["end"]
            if pause < min_pause:
                current["end"] = ts["end"]
            else:
                merged.append(current)
                current = {"start": ts["start"], "end": ts["end"]}
    if current:
        merged.append(current)
    return merged


def filter_repetitions(items, max_repetitions=1):
    filtered = []
    last_text = None
    repeat_count = 0
    for item in items:
        text = item['text'].strip()
        if text == last_text:
            repeat_count += 1
            if repeat_count <= max_repetitions:
                filtered.append(item)
        else:
            filtered.append(item)
            last_text = text
            repeat_count = 1
    return filtered


def translate_text(text, lang):

    client = Client("https://v2.api.translate.tatar/")
    last_err = None
    for attempt in range(3):
        try:
            result = client.predict(
                lang=lang,
                text=text,
                api_name="/translate_interface"
            )
            print(result)
            return result
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))
    print(f"translate_text error: {last_err}")
    return ""
