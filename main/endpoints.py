from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from main.config import Settings
from main.schemas import VideoRequestDto, CutVideoRequestDto, AudioRequestDto, UserCreate, Token, RefreshTokenRequest, UserResponse, SubscriptionUpdate, UserLogin
from translate.processors import upload_video_from_url, upload_file, translate_video_without_text, translate_video_with_text, subtitles_video_without_text, translate_audio_without_text, translate_audio_with_text, subtitles_video_with_text, cut_video as cut_video_fn
from botocore.exceptions import NoCredentialsError, ClientError
from pydub import AudioSegment
import torch
from pydantic import HttpUrl
import yt_dlp
import aiofiles
from fastapi import FastAPI, Depends, HTTPException, status, Path, UploadFile, File, Form, Request
from sqlalchemy.ext.asyncio import AsyncSession
import uvicorn
from datetime import datetime, timedelta
from fastapi.security import OAuth2PasswordRequestForm
from auth.dependencies import get_db, get_current_user
from auth.models import User
from auth.auth import authenticate_user, create_access_token, save_refresh_token, get_refresh_token, revoke_refresh_token, \
    create_refresh_token, get_password_hash, get_user_by_email, get_user_by_name
from sqlalchemy.ext.asyncio import AsyncSession
from datetime import datetime, timedelta

app = FastAPI(title="Video Translation Platform")

origins = Settings.ORIGINS

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/upload-from-url")
async def upload_from_url(video_url: str, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return await upload_video_from_url(video_url)


@app.post("/upload")
async def upload(file: UploadFile = File(...), current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    return await upload_file(file)


@app.post("/cut")
async def cut_video(request: CutVideoRequestDto, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    result = await cut_video_fn(request.video_url, request.start, request.end)
    current_user.video_urls.append(result["filename"])
    await db.commit()
    return result


@app.post("/translate")
async def translate_video(request: VideoRequestDto, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    if request.text is None:
        result = await translate_video_without_text(request.video_url, request.params)
    else:
        result = await translate_video_with_text(request.video_url, request.text, request.params)

    current_user.video_urls.append(result["filename"])
    await db.commit()
    return result


@app.post("/make-subs")
async def subtitles_video(request: VideoRequestDto, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    if request.text is None:
        return await subtitles_video_without_text(request.video_url, request.params)
    else:
        return await subtitles_video_with_text(request.video_url, request.text, request.params)


@app.post("/translate_audio")
async def translate_audio(request: AudioRequestDto, current_user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    result = None
    if request.text is None:
        result = await translate_audio_without_text(request.audio_url, request.params)
    else:
        result = await translate_audio_with_text(request.audio_url, request.text, request.params)

    current_user.video_urls.append(result["filename"])
    await db.commit()
    return result


@app.post("/register", response_model=UserResponse)
async def register(user: UserCreate, db: AsyncSession = Depends(get_db)):
    existing_user = await get_user_by_email(db, user.email)
    if existing_user:
        raise HTTPException(
            status_code=400, detail="Username already registered")
    hashed_password = get_password_hash(user.password)
    new_user = User(email=user.email, username=user.username,
                    hashed_password=hashed_password)
    db.add(new_user)
    await db.commit()
    await db.refresh(new_user)
    return new_user


@app.post("/login", response_model=Token)
async def login(user: UserLogin, db: AsyncSession = Depends(get_db)):
    user = await authenticate_user(db, user.email, user.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED, detail="Incorrect credentials")
    access_token = create_access_token(data={"email": user.email}, expires_delta=timedelta(
        minutes=Settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    refresh_token = create_refresh_token()
    try:
        await save_refresh_token(db, user.id, refresh_token, timedelta(days=Settings.REFRESH_TOKEN_EXPIRE_DAYS))
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to save refresh token: {str(e)}")

    response = JSONResponse(content={
        "access_token": access_token,
        "token_type": "bearer"
    })
    response.set_cookie(
        key="refresh_token",
        value=refresh_token,
        httponly=True,
#Убрать при HTTPS secure=True,
        samesite="lax",
        max_age=Settings.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60
    )
    return response


@app.post("/refresh", response_model=Token)
async def refresh(request: Request, db: AsyncSession = Depends(get_db)):
    refresh_token = request.cookies.get("refresh_token")
    if not refresh_token:
        raise HTTPException(status_code=401, detail="No refresh token provided")
    token_record = await get_refresh_token(db, refresh_token)
    if not token_record or token_record.expires_at < datetime.now() or token_record.is_revoked:
        raise HTTPException(status_code=401, detail="Invalid refresh token")
    user = await db.get(User, token_record.user_id)
    await revoke_refresh_token(db, token_record)
    new_access_token = create_access_token({"email": user.email}, timedelta(
        minutes=Settings.ACCESS_TOKEN_EXPIRE_MINUTES))
    new_refresh_token = create_refresh_token()
    await save_refresh_token(db, user.id, new_refresh_token, timedelta(days=Settings.REFRESH_TOKEN_EXPIRE_DAYS))

    response = JSONResponse(content={
        "access_token": new_access_token,
        "token_type": "bearer"
    })
    response.set_cookie(
        key="refresh_token",
        value=new_refresh_token,
        httponly=True,
#Убрать при HTTPS secure=True,
        samesite="lax",
        max_age=Settings.REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60
    )
    return response


@app.post("/logout")
async def logout(request: Request, db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)):
    refresh_token = request.cookies.get("refresh_token")
    if refresh_token:
        token_record = await get_refresh_token(db, refresh_token)
        if token_record and token_record.user_id == current_user.id:
            await revoke_refresh_token(db, token_record)
    response = JSONResponse(content={"detail": "Logged out"})
    response.delete_cookie("refresh_token")
    return response


@app.get("/users/me", response_model=UserResponse)
async def me(current_user: User = Depends(get_current_user)):
    return current_user


@app.post("/users/{user_id}/subscription")
async def update_sub(user_id: int = Path(...), update: SubscriptionUpdate = None, db: AsyncSession = Depends(get_db), current_user: User = Depends(get_current_user)):
    if current_user.id != user_id:
        raise HTTPException(403, "Forbidden")
    user = await db.get(User, user_id)
    user.subscription_level = update.new_level
    await db.commit()
    return {"new_level": user.subscription_level}
