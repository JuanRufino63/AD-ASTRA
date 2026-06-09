import cv2, requests

img = cv2.imread("teste.jpg")
_, img_encoded = cv2.imencode(".jpg", img)

res = requests.post(
    "https://serverless.roboflow.com/ad-astra-d64rm/3",
    params={"api_key": "lo1in8nGW6D69a4pVz6g"},
    files={"file": img_encoded.tobytes()}
)

print(res.json())