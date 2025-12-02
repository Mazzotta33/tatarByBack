import torch
import os
from dotenv import load_dotenv
import boto3
from pydantic import BaseModel
from openai import OpenAI
from passlib.context import CryptContext
from fastapi.security import OAuth2PasswordBearer

load_dotenv('./.env')


class Settings:
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SAMPLE_RATE = 16000
    IAM_TOKEN = os.getenv("IAM_TOKEN")
    FOLDER_ID = os.getenv("FOLDER_ID")
    DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
    API_URL = os.getenv("TAT_TTS_API_URL")
    S3_BUCKET = os.getenv("S3_BUCKET")
    S3_ENDPOINT = os.getenv("S3_ENDPOINT")
    S3_ACCESS_KEY = os.getenv("S3_ACCESS_KEY")
    S3_SECRET_KEY = os.getenv("S3_SECRET_KEY")
    CORRECT_RUS_TEXT_PROMPT = os.getenv("CORRECT_RUS_TEXT_PROMPT")
    CORRECT_TAT_TEXT_PROMPT = os.getenv("CORRECT_TAT_TEXT_PROMPT")
    client = OpenAI(api_key=os.getenv("OPENAI_TOKEN"))
    COOKIES_FILE = os.getenv("COOKIES_FILE")
    ORIGINS = [origin.strip() for origin in os.getenv("ORIGINS").split(",")]
    SECRET_KEY = os.getenv("SECRET_KEY")
    ALGORITHM = os.getenv("ALGORITHM")
    ACCESS_TOKEN_EXPIRE_MINUTES = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES"))
    REFRESH_TOKEN_EXPIRE_DAYS = int(os.getenv("REFRESH_TOKEN_EXPIRE_DAYS"))
    pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
    oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login")
    DATABASE_URL = os.getenv("DATABASE_URL")

    S3_CLIENT = boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=S3_ACCESS_KEY,
        aws_secret_access_key=S3_SECRET_KEY,
    )
