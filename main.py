import os
import logging
from dotenv import load_dotenv
from functools import lru_cache
from fastapi import FastAPI, HTTPException
from huggingface_hub import InferenceClient
from pydantic import BaseModel
import httpx

# Загружаем переменные из .env
load_dotenv()

# Настройка логгера
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Инициализация FastAPI
app = FastAPI(title="ML Sentiment Service")

# Входная модель запроса
class TextRequest(BaseModel):
    text: str

# Выходная модель ответа
class SentimentResponse(BaseModel):
    label: str
    score: float
    cached: bool

def aggregate_sentiment(data: list, cached: bool = False) -> dict:
    """
    Агрегирует результаты модели:
    - Positive + Very Positive → Positive
    - Negative + Very Negative → Negative
    - Neutral остаётся как есть
    Возвращает метку с максимальным score.
    """
    scores = {"Positive": 0.0, "Negative": 0.0, "Neutral": 0.0}
    for item in data:
        label = item["label"] if isinstance(item, dict) else item.label
        score = item["score"] if isinstance(item, dict) else item.score
        if label in ["Very Positive", "Positive"]:
            scores["Positive"] += score
        elif label in ["Very Negative", "Negative"]:
            scores["Negative"] += score
        elif label == "Neutral":
            scores["Neutral"] += score
    max_label = max(scores, key=scores.get)
    max_score = scores[max_label]
    return {"label": max_label, "score": round(max_score, 2), "cached": cached}

def get_client() -> InferenceClient:
    """
    Создаёт клиента Hugging Face с токеном из .env.
    """
    hf_token = os.getenv("HF_API_KEY")
    if not hf_token:
        raise ValueError("HF_API_KEY не найден в .env")
    return InferenceClient(provider="hf-inference", api_key=hf_token)


# падает с ошибкой 401 Client Error: Unauthorized for url: https://router.huggingface.co/hf-inference/models/tabularisai/multilingual-sentiment-analysis
# https://colab.research.google.com/github/KxSystems/kdbai-samples/blob/main/HuggingFace_search/huggingface_inference.ipynb#scrollTo=4a31f878
# import requests
# # Чтение API-ключа из переменной окружения. Заголовки для авторизации. URL модели Hugging Face
# HF_API_KEY = os.getenv("HF_API_KEY")
# headers = {"Authorization": f"Bearer {HF_API_KEY}"} if HF_API_KEY else {}
# HF_API_URL = "https://router.huggingface.co/hf-inference/models/tabularisai/multilingual-sentiment-analysis"
# # Кешируемый вызов к Hugging Face API
# @lru_cache(maxsize=128)
# def cached_inference(text: str):
#     """
#     Выполняет запрос к Hugging Face API для анализа тональности текста.
#     Результат кешируется по входному тексту.
#     """
#     logger.info(f"Outgoing request to HuggingFace API for text: {text}")
#     try:

#         response = requests.post(
#             HF_API_URL,
#             headers=headers,        
#             json={"inputs": text}
#         )

#         logger.info(f"Model response: {response}")
        
#         response.raise_for_status()

#         data = response.json()
#         return aggregate_sentiment(data, cached=False)

#     except httpx.TimeoutException:
#         logger.error("Timeout error while calling HuggingFace API")
#         raise HTTPException(status_code=504, detail="ML API timeout")

#     except httpx.HTTPError as e:
#         logger.error(f"HTTP error: {e} - Response: {response.text}")
#         raise HTTPException(status_code=502, detail="ML API error")

@lru_cache(maxsize=128)
def inference(text: str) -> dict:
    """
    Запрос к Hugging Face API с кешированием по тексту.
    """
    logger.info(f"Outgoing request to HuggingFace API for text: {text}")
    try:
        client = get_client()
        result = client.text_classification(
            text=text,
            model="tabularisai/multilingual-sentiment-analysis"
        )
        logger.info(f"Model response: {result}")
        return aggregate_sentiment(result, cached=False)
    except httpx.TimeoutException:
        logger.error("Timeout error while calling HuggingFace API")
        raise HTTPException(status_code=504, detail="ML API timeout")
    except httpx.HTTPError as e:
        logger.error(f"HTTP error: {e}")
        raise HTTPException(status_code=502, detail="ML API error")

@app.post("/classify")
async def classify_text(request: TextRequest):
    """
    Эндпоинт для анализа текста.
    Возвращает результат модели и флаг cached.
    """
    logger.info(f"Incoming request for text: {request.text}")
    try:
        # Вызов кешированной функции
        cache_before = inference.cache_info().hits
        answer = inference(request.text)
        cache_after = inference.cache_info().hits
        # Определяем, был ли результат из кэша
        answer["cached"] = cache_after > cache_before
        return answer
    except Exception as e:
        logger.error(f"HTTP error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """
    Эндпоинт для проверки здоровья сервиса.
    Проверяет, что клиент инициализирован.
    """
    try:
        client = get_client()
        logger.info("Health check passed: client initialized")
        return {"status": "ok", "token_loaded": True}
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {"status": "error", "detail": str(e)}