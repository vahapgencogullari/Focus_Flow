import cv2
from ultralytics import YOLO

# --- 1. MODELLERİ YÜKLE ---

# YÜZ MODELİ (İlk eğittiğimiz)
face_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\face_detect_model_v1\weights\best.pt"
face_model = YOLO(face_model_yolu)

# GÖZ MODELİ (Yeni eğittiğimiz)
eye_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\eye_detect_model_v1\weights\best.pt"
eye_model = YOLO(eye_model_yolu)

print("Yüz ve Göz modelleri yüklendi. Kamera açılıyor...")
print("Kapatmak için 'q' tuşuna basın.")

# Kamera akışını başlat
cap = cv2.VideoCapture(0) # 0 = Varsayılan webcam

if not cap.isOpened():
    print("HATA: Kamera açılamadı!")
    exit()

while True:
    # 1. Kameradan bir kare (frame) oku
    success, frame = cap.read()
    if not success:
        print("Kare okunamadı, çıkılıyor...")
        break

    # --- 2. YÜZ MODELİNİ ÇALIŞTIR ---
    face_results = face_model.predict(frame, conf=0.5, verbose=False)

    # --- 3. GÖZ MODELİNİ ÇALIŞTIR ---
    eye_results = eye_model.predict(frame, conf=0.1, verbose=False)

    # --- 4. SONUÇLARI ÇİZDİR ---
    
    # Yüzleri çizdir (Hatalı 'colors' parametresi KALDIRILDI)
    annotated_frame = face_results[0].plot() # <-- DÜZELTİLDİ

    # Gözleri çizdir (Aynı kare üzerine)
    # (Hatalı 'colors' parametresi KALDIRILDI)
    annotated_frame = eye_results[0].plot(img=annotated_frame) # <-- DÜZELTİLDİ

    # 5. Sonucu ekranda göster
    cv2.imshow("Birleşik Yüz ve Göz Tespiti", annotated_frame)

    # 'q' tuşuna basılınca döngüden çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Temizlik yap
cap.release()
cv2.destroyAllWindows()
print("Kamera kapatıldı.")