import requests

text = input('Ввести текст для классификации тональности: ')
url = "http://127.0.0.1:8000/classify"
payload = {"text": text}
headers = {
    "accept": "application/json",
    "Content-Type": "application/json"
}

response = requests.post(url, json=payload, headers=headers)

print("Status code:", response.status_code)
print("Response:", response.json())
