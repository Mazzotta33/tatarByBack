from pydantic import BaseModel, EmailStr
from datetime import datetime
from typing import List, Optional

class Params(BaseModel):
    audioVolume: float = 0.5
    tatarAudioVolume: float = 1.0
    speaker: str = "almaz"
    translateFrom: str = "rus_Latn"
    translateTo: str = "tat_Cyrl"

class TextSegment(BaseModel):
    start: float
    end: float
    text: str
    text_tat: str
    language: str

class VideoRequestDto(BaseModel):
    video_url: str
    text: Optional[List[TextSegment]] = None
    params: Params = Params()

class AudioRequestDto(BaseModel):
    audio_url: str
    text: Optional[List[TextSegment]] = None
    params: Params = Params()

class CutVideoRequestDto(BaseModel):
    video_url: str
    start: float
    end: float

class UserBase(BaseModel):
    email: EmailStr
    username: str


class UserCreate(UserBase):
    password: str


class UserLogin(BaseModel):
    email: EmailStr
    password: str

class UserResponse(UserBase):
    subscription_level: str
    video_urls: List[str] = []
    created_at: datetime

    class Config:
        from_attributes = True  


class Token(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"


class RefreshTokenRequest(BaseModel):
    refresh_token: str


class SubscriptionUpdate(BaseModel):
    new_level: str  