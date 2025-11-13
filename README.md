# ML Sentiment Service
Сервис на FastAPI, который анализирует тональность текста с помощью Hugging Face API. Поддерживает многоязычные запросы, включая русский. Включает кеширование, логгирование и обработку ошибок.

0. Как получить API‑ключ Hugging Face
- Регистрация и вход
    Перейди на сайт [huggingface.co](https://huggingface.co).

    Создай аккаунт (можно через GitHub, Google или e‑mail).

    После регистрации войти в свой профиль.

- Открыть страницу токенов
    Перейти в настройки: https://huggingface.co/settings/tokens.

    Там хранится список всех твоих персональных токенов.

- Создать новый токен
    Нажать кнопку “New token”.

    Ввести название токена (например, fastapi-service).

    Выбрать уровень доступа:

    Read — достаточно для вызова моделей через API (это то, что нужно для сервиса).

    Write — нужен только если нужно загружать модели или изменять репозитории.

    Admin — полный доступ.

    Нажать Create.

- Скопировать токен
    После создания появится строка вида:
```
Код
hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```
Важно: токен показывается только один раз. Нужно скопировать и сохранить его в безопасном месте.

## Локальный запуск
```bash
#Установка зависимостей
pip install -r requirements.txt

#Запуск FastAPI-сервиса
uvicorn main:app --reload
```

##  Пример запроса
```bash
curl -X 'POST' \
  'http://127.0.0.1:8000/classify' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{"text": "какой прекрасный фильм"}'
```

## Пример ответа
```json
{
  "label": "positive",
  "score": 0.97,
  "cached": false
}
```

## Тестирование через Swagger UI
Откроть в браузере:

```
http://127.0.0.1:8000/docs
```
Там можно вручную отправить запрос и посмотреть ответ.


## Использование .env
Нужно создать файл .env в корне проекта:

```.env
HF_API_KEY=hf_xxxxxxxxxxxxxxxxx
```

# Docker
```
bash
# Сборка образа
docker build -t ml-api-service .

# Запуск контейнера с передачей API-ключа
docker run -p 8000:8000 -e HF_API_KEY="hf_xxxxxxxxxxxxxxxxx" ml-api-service
```

# Тесты
В проекте используются pytest для проверки работы API. Основные сценарии покрыты в test_main.py:

    **test_successful_classification** Проверяет успешный ответ от эндпоинта /classify. Подменяется inference, чтобы всегда возвращать фиксированный результат (positive, 0.99).

    **test_api_error** Проверяет обработку ошибок в /classify. Подменяется inference, чтобы выбрасывать Exception("API failure").

    **test_health_ok** Проверяет успешный ответ от эндпоинта /health. Подменяется get_client, чтобы эмулировать корректную инициализацию клиента.

    **test_health_error** Проверяет обработку ошибок в /health. Подменяется get_client, чтобы выбрасывать исключение при отсутствии токена.

    **test_cache_behavior** Проверяет работу кеша lru_cache в /classify. Первый вызов → cached=False, повторный вызов с тем же текстом → cached=True.

# Запуск тестов
``` bash
pytest -v
```

# Пример использования API (Python)
Для отправки запроса к сервису можно использовать библиотеку requests:

```bash
pip install requests
```

``` bash
python classify.py
# Ввести текст для классификации тональности: 
```