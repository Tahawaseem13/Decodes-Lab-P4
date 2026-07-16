import cv2
import pytesseract
from PIL import Image
import time 

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
start=time.time()
image = cv2.imread("sample.jpeg")
print("Image Loaded Successfully")

if image is None:
    print("Image not found!")
    exit()

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
print("Converted to Grayscale")

blur = cv2.GaussianBlur(gray, (5, 5), 0)
print("Gaussian Blur Applied")

thresh = cv2.adaptiveThreshold(
    blur,
    255,
    cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY,
    11,
    2
)
cv2.imwrite("processed.jpeg", thresh)
print("Adaptive Threshold Applied")

try:
    text = pytesseract.image_to_string(thresh)
except Exception as e:
    print("OCR Error:", e)
    exit()

data = pytesseract.image_to_data(
    thresh,
    output_type=pytesseract.Output.DICT
)

print("\n===== Extracted Text =====\n")
print(text)
print(f"\nTotal Characters: {len(text)}")
print(f"Total Words: {len(text.split())}")

print("\n===== Confidence Scores =====\n")

for i in range(len(data["text"])):
    word = data["text"][i].strip()

    if word != "" and int(data["conf"][i]) > 0:
        print(f"{word} --> {data['conf'][i]}%")
        
with open("output.txt", "w", encoding="utf-8") as file:
    file.write(text)
print("Text saved to output.txt")
print("\nProgram Finished Successfully ")
end = time.time()
print(f"\nExecution Time: {end-start:.2f} seconds")
print("Thank you for using DecodeLabs OCR System")
