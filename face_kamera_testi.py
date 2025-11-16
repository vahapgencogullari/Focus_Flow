from ultralytics import YOLO
import cv2

#modelin olusacağı yol
model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\face_detect_model_v1\weights\best.pt"

# 2. Modeli yükle
model = YOLO(model_yolu)

print("Model yüklendi. Kamera açılıyor...")
print("Kapatmak için açılan pencereye tıklayıp 'q' tuşuna basın.")

# source='0' -> Laptobun kamerasını açar
# show=True -> Sonuçları ekranda canlı olarak gösterir
# conf=0.5  -> Sadece %50'den emin olduğu yüzleri göster
model.predict(source='0', show=True, conf=0.5)

print("Kamera testi bitti.")