from fastapi import FastAPI, HTTPException, File, UploadFile, Form
from typing import List
from main.config import Settings
from main.schemas import Params, TextSegment
from translate.video_processor import extract_audio, detect_speech_timestamps, \
    merge_segments, generate_tts_segments, concatenate_audio, generate_subtitles, \
    create_video_with_audio, create_video_with_subtitles, transcribe_audio, download_file_from_s3
import tempfile
import os
from botocore.exceptions import NoCredentialsError, ClientError
import base64
import shutil
from pydub import AudioSegment
import torch
import gc
import uuid
import subprocess
import yt_dlp
import aiofiles
from pydantic import HttpUrl
from pytube import YouTube
import asyncio


async def upload_file(file: UploadFile = File(...)):
    try:
        file_content = await file.read()
        final_filename = f'{str(uuid.uuid4())}_{file.filename}'
        last_err = None
        for attempt in range(3):
            try:
                Settings.S3_CLIENT.put_object(
                    Bucket=Settings.S3_BUCKET,
                    Key=final_filename,
                    Body=file_content,
                    ContentType=file.content_type,
                )
                break
            except Exception as e:
                last_err = str(e)
                import time
                time.sleep(1 * (attempt + 1))

        file_url = f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}"
        return {"url": file_url}
    except (NoCredentialsError, ClientError) as e:
        raise HTTPException(status_code=500, detail=f"S3 error: {str(e)}")


async def upload_video_from_url(video_url: str):

    final_filename = f"{uuid.uuid4()}.mp4"
    try:
        ydl_opts = {
            'outtmpl': final_filename,  # 720p MP4
            'merge_output_format': 'mp4',
        }

        print(f"Checking YouTube video availability: {video_url}")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(video_url, download=False)
            if info.get('is_private') or info.get('age_limit'):
                raise HTTPException(
                    status_code=400, detail="YouTube video requires authentication or is restricted")

        print(f"Downloading YouTube video to: {final_filename}")
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([video_url])
        print(f"Video downloaded to: {final_filename}")

        if not os.path.exists(final_filename):
            raise HTTPException(
                status_code=500, detail="Downloaded file not found")

        # Читаем скачанный файл
        async with aiofiles.open(final_filename, 'rb') as f:
            file_content = await f.read()
        print('DONEEEfile_content')

        # Загружаем в S3
        last_err = None
        for attempt in range(3):
            try:
                print(
                    f"Uploading to S3: {final_filename}, attempt {attempt + 1}")
                Settings.S3_CLIENT.put_object(
                    Bucket=Settings.S3_BUCKET,
                    Key=final_filename,
                    Body=file_content,
                    ContentType='video/mp4',
                )
                break
            except Exception as e:
                last_err = str(e)
                print(f"S3 upload error on attempt {attempt + 1}: {last_err}")
                import time
                time.sleep(1 * (attempt + 1))

        # Проверяем, была ли загрузка успешной
        if last_err:
            raise HTTPException(
                status_code=500, detail=f"S3 upload failed after retries: {last_err}")

        file_url = f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}"
        print(f"File uploaded to: {file_url}")
        return {"url": file_url}

    except Exception as e:
        raise HTTPException(
            status_code=403, detail=f"Error: {str(e)}")
    finally:
        # Удаляем временный файл, если он существует
        if os.path.exists(final_filename):
            print(f"Cleaning up: {final_filename}")
            os.remove(final_filename)


async def translate_video_without_text(video_url: str, params: Params = Params()):
    video_path = download_file_from_s3(
        video_url, f'{str(uuid.uuid4())}_video')
    MAIN_DIR = os.path.dirname(video_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)

    MAIN_DIR = MAIN_DIR.replace('\\', '/')
    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404, detail=f"Видео не найдено: {video_path}")

    output_audio = f"{LOCAL_DIR}/original_need.wav"
    segments_dir = f"{LOCAL_DIR}/segments"
    os.makedirs(segments_dir, exist_ok=True)
    output_final = f"{LOCAL_DIR}/translated_{os.path.basename(video_path)}"

    video_duration = extract_audio(video_path, output_audio)
    timestamps = detect_speech_timestamps(output_audio)
    items = await transcribe_audio(output_audio, timestamps, params.translateFrom)

    items = merge_segments(items, min_pause=0.2, min_length=20)
    audio_segments = generate_tts_segments(
        items, params, segments_dir, True, output_audio, params.translateFrom)
    if not audio_segments:
        raise HTTPException(
            status_code=500, detail="Не удалось сгенерировать аудиосегменты")
    audio_path = concatenate_audio(
        audio_segments, items, video_duration, output_audio, params)
    output_path = create_video_with_audio(video_path, audio_path, output_final)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_path, "rb") as f:
        file_content = f.read()

    final_filename = f"translated_{os.path.basename(video_path)}"

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=final_filename,
                Body=file_content,
                ContentType="video/mp4"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}", "subtitles": items}


async def cut_video(video_url: str, start: float, end: float):
    video_path = download_file_from_s3(
        video_url, f'{str(uuid.uuid4())}_video')
    MAIN_DIR = os.path.dirname(video_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)
    MAIN_DIR = MAIN_DIR.replace('\\', '/')

    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404, detail=f"Видео не найдено: {video_path}")

    output_final = f"{LOCAL_DIR}/cut_{os.path.basename(video_path)}"

    cmd = [
        "ffmpeg",
        "-y",
        "-ss", str(start),
        "-to", str(end),
        "-i", video_path,
        "-c:v", "copy",
        "-c:a", "copy",
        output_final
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        raise HTTPException(
            status_code=500, detail=f"ffmpeg error: {e.stderr.decode('utf-8', errors='ignore')}")

    with open(output_final, "rb") as f:
        file_content = f.read()

    final_filename = f"cut_{os.path.basename(video_path)}"

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=final_filename,
                Body=file_content,
                ContentType="video/mp4"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}"}


async def translate_video_with_text(video_url: str, text: List[TextSegment], params: Params = Params()):

    video_path = download_file_from_s3(
        video_url, f'{str(uuid.uuid4())}_video')
    MAIN_DIR = os.path.dirname(video_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)
    MAIN_DIR = MAIN_DIR.replace('\\', '/')

    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404, detail=f"Видео не найдено: {video_path}")

    output_audio = f"{LOCAL_DIR}/original_audio.wav"
    segments_dir = f"{LOCAL_DIR}/segments"
    os.makedirs(segments_dir, exist_ok=True)
    output_final = f"{LOCAL_DIR}/translated_{os.path.basename(video_path)}"

    video_duration = extract_audio(video_path, output_audio)
    items = [
        {"start": seg.start, "end": seg.end, "text": seg.text,
            "text_tat": seg.text_tat, "language": seg.language}
        for seg in text]
    audio_segments = generate_tts_segments(
        items, params, segments_dir, False, output_audio, params.translateFrom)

    if not audio_segments:
        raise HTTPException(
            status_code=500, detail="Не удалось сгенерировать аудиосегменты")

    audio_path = concatenate_audio(
        audio_segments, items, video_duration, output_audio, params)
    output_path = create_video_with_audio(video_path, audio_path, output_final)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_path, "rb") as f:
        file_content = f.read()

    final_filename = f"translated_{os.path.basename(video_path)}"

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=final_filename,
                Body=file_content,
                ContentType="video/mp4"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}", "subtitles": items}


async def subtitles_video_without_text(video_url: str, params: Params = Params()):
    video_path = download_file_from_s3(
        video_url, f'{str(uuid.uuid4())}_video')
    params = Params()
    MAIN_DIR = os.path.dirname(video_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)

    MAIN_DIR = MAIN_DIR.replace('\\', '/')
    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404, detail=f"Видео не найдено: {video_path}")

    output_audio = f"{LOCAL_DIR}/original_audio.wav"
    subtitle_path = f"{LOCAL_DIR}/subtitles.srt"
    output_final = f"{LOCAL_DIR}/subtitled_{os.path.basename(video_path)}"

    extract_audio(video_path, output_audio)

    timestamps = detect_speech_timestamps(output_audio)
    items = await transcribe_audio(output_audio, timestamps, params.translateFrom)
    items = merge_segments(items, min_pause=0.8, min_length=20)
    print(123123)
    generate_subtitles(items, subtitle_path, params.translateFrom)
    output_path = create_video_with_subtitles(
        video_path, subtitle_path, output_final)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_path, "rb") as f:
        file_content = f.read()

    final_filename = f"subtitled_{os.path.basename(video_path)}"

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=final_filename,
                Body=file_content,
                ContentType="video/mp4"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}", "subtitles": items}


async def subtitles_video_with_text(video_url: str, text: List[TextSegment], params: Params = Params()):
    video_path = download_file_from_s3(
        video_url, f'{str(uuid.uuid4())}_video')
    MAIN_DIR = os.path.dirname(video_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)

    if not os.path.exists(video_path):
        raise HTTPException(
            status_code=404, detail=f"Видео не найдено: {video_path}")

    subtitle_path = f"{LOCAL_DIR}/subtitles.srt"
    output_final = f"{LOCAL_DIR}/subtitled_{os.path.basename(video_path)}"

    items = [
        {"start": seg.start, "end": seg.end, "text": seg.text,
            "text_tat": seg.text_tat, "language": seg.language}
        for seg in text]
    generate_subtitles(items, subtitle_path, params.translateFrom)
    output_path = create_video_with_subtitles(
        video_path, subtitle_path, output_final)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_path, "rb") as f:
        file_content = f.read()

    final_filename = f"subtitled_{os.path.basename(video_path)}"

    Settings.S3_CLIENT.put_object(
        Bucket=Settings.S3_BUCKET,
        Key=final_filename,
        Body=file_content,
        ContentType="video/mp4"
    )

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{final_filename}", "subtitles": items}


async def translate_audio_without_text(audio_url: str, params: Params = Params()):
    audio_path = download_file_from_s3(
        audio_url, f'{str(uuid.uuid4())}_audio')
    MAIN_DIR = os.path.dirname(audio_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)

    if not os.path.exists(audio_path):
        raise HTTPException(
            status_code=404, detail=f"Аудиофайл не найден: {audio_path}")

    output_filename = f"translated_{os.path.basename(audio_path)}"
    output_final_path = os.path.join(MAIN_DIR, output_filename)

    output_audio = f"{LOCAL_DIR}/original_audio.wav"
    segments_dir = f"{LOCAL_DIR}/segments"
    os.makedirs(segments_dir, exist_ok=True)

    if not audio_path.lower().endswith('.wav'):
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(Settings.SAMPLE_RATE).set_channels(1)
        audio.export(output_audio, format="wav")
        audio_duration = len(audio) / 1000.0
    else:
        shutil.copy2(audio_path, output_audio)
        audio = AudioSegment.from_wav(output_audio)
        audio_duration = len(audio) / 1000.0

    timestamps = detect_speech_timestamps(output_audio)

    items = await transcribe_audio(output_audio, timestamps, params.translateFrom)

    items = merge_segments(items, min_pause=0.2, min_length=20)

    audio_segments = generate_tts_segments(
        items, params, segments_dir, True, output_audio, params.translateFrom)

    final_audio_path = concatenate_audio(
        audio_segments, items, audio_duration, output_audio, params)

    if not audio_path.lower().endswith('.wav'):
        final_audio = AudioSegment.from_wav(final_audio_path)
        final_audio.export(output_final_path,
                           format=os.path.splitext(audio_path)[1][1:])
    else:
        shutil.copy2(final_audio_path, output_final_path)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_final_path, "rb") as f:
        file_content = f.read()

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=output_filename,
                Body=file_content,
                ContentType="audio/mp3"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{output_filename}", "subtitles": items}


async def translate_audio_with_text(audio_url: str, text: List[TextSegment], params: Params = Params()):
    audio_path = download_file_from_s3(
        audio_url, f'{str(uuid.uuid4())}_video')
    MAIN_DIR = os.path.dirname(audio_path)
    LOCAL_DIR = os.path.basename(MAIN_DIR)

    if not os.path.exists(audio_path):
        raise HTTPException(
            status_code=404, detail=f"Аудиофайл не найден: {audio_path}")

    output_filename = f"translated_{os.path.basename(audio_path)}"
    output_final_path = os.path.join(MAIN_DIR, output_filename)

    output_audio = f"{LOCAL_DIR}/original_audio.wav"
    segments_dir = f"{LOCAL_DIR}/segments"
    os.makedirs(segments_dir, exist_ok=True)

    if not audio_path.lower().endswith('.wav'):
        audio = AudioSegment.from_file(audio_path)
        audio = audio.set_frame_rate(Settings.SAMPLE_RATE).set_channels(1)
        audio.export(output_audio, format="wav")
        audio_duration = len(audio) / 1000.0
    else:
        shutil.copy2(audio_path, output_audio)
        audio = AudioSegment.from_wav(output_audio)
        audio_duration = len(audio) / 1000.0

    items = [
        {"start": seg.start, "end": seg.end, "text": seg.text,
         "text_tat": seg.text_tat, "language": seg.language}
        for seg in text]

    audio_segments = generate_tts_segments(
        items, params, segments_dir, True, output_audio, params.translateFrom)

    final_audio_path = concatenate_audio(
        audio_segments, items, audio_duration, output_audio, params)

    if not audio_path.lower().endswith('.wav'):
        final_audio = AudioSegment.from_wav(final_audio_path)
        final_audio.export(output_final_path,
                           format=os.path.splitext(audio_path)[1][1:])
    else:
        shutil.copy2(final_audio_path, output_final_path)

    torch.cuda.empty_cache()
    gc.collect()

    with open(output_final_path, "rb") as f:
        file_content = f.read()

    last_err = None
    for attempt in range(3):
        try:
            Settings.S3_CLIENT.put_object(
                Bucket=Settings.S3_BUCKET,
                Key=output_filename,
                Body=file_content,
                ContentType="audio/mp3"
            )
            break
        except Exception as e:
            last_err = str(e)
            import time
            time.sleep(1 * (attempt + 1))

    if os.path.exists(MAIN_DIR):
        shutil.rmtree(MAIN_DIR)

    return {"filename": f"{Settings.S3_ENDPOINT}/{Settings.S3_BUCKET}/{output_filename}", "subtitles": items}
