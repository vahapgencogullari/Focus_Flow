import cv2
from ultralytics import YOLO

# --- 1. MODELLERİ YÜKLE ---

# YÜZ MODELİ (Ağır Bavul 1)
# (Kendi bilgisayarındaki tam yolu yazmalısın)
face_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\face_detect_model_v1\weights\best.pt"
face_model = YOLO(face_model_yolu)

# GÖZ MODELİ (Ağır Bavul 2)
# (Kendi bilgisayarındaki tam yolu yazmalısın)
eye_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\eye_detect_model_v1\weights\best.pt"
eye_model = YOLO(eye_model_yolu)

print("Huni Yöntemi (Yüz > Göz) modelleri yüklendi. Kamera açılıyor...")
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

    # --- 2. HUNI ADIMI (YÜZ BULMA) ---
    # Model 1'i TÜM KAREDE (1920x1080 gibi) çalıştır
    face_results = face_model.predict(frame, conf=0.5, verbose=False)

    # Bulunan her yüz için döngü
    for r_face in face_results:
        boxes_face = r_face.boxes
        for box_face in boxes_face:
            
            # --- Yüzün koordinatlarını al ---
            x1_face, y1_face, x2_face, y2_face = box_face.xyxy[0].int().tolist()
            conf_face = box_face.conf[0]

            # Yüz kutusunu (Mavi) çiz
            cv2.rectangle(frame, (x1_face, y1_face), (x2_face, y2_face), (255, 0, 0), 2)
            cv2.putText(frame, f'FACE {conf_face:.2f}', (x1_face, y1_face - 10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # --- 3. HUNI ADIMI (GÖZ BULMA) ---
            # Yüzü kes (Crop) - Model 2'nin arama alanını SINIRLA
            face_crop = frame[y1_face:y2_face, x1_face:x2_face]
            
            # (Güvenlik) Eğer kesilen resim boşsa (hata oluşursa) atla
            if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                continue

            # Model 2'yi SADECE O KÜÇÜK YÜZ CROP'UNDA (200x200 gibi) çalıştır
            eye_results = eye_model.predict(face_crop, conf=0.4, verbose=False)

            # O yüzün içinde bulunan her göz için döngü
            for r_eye in eye_results:
                boxes_eye = r_eye.boxes
                for box_eye in boxes_eye:
                    
                    # --- Gözün *crop içindeki* koordinatlarını al ---
                    x1_eye_crop, y1_eye_crop, x2_eye_crop, y2_eye_crop = box_eye.xyxy[0].int().tolist()
                    conf_eye = box_eye.conf[0]
                    
                    # 🔥 KRİTİK: KOORDİNAT DÖNÜŞÜMÜ
                    # Gözün koordinatlarını, orijinal 'frame' üzerindeki yerine geri taşı
                    final_x1_eye = x1_face + x1_eye_crop
                    final_y1_eye = y1_face + y1_eye_crop
                    final_x2_eye = x1_face + x2_eye_crop
                    final_y2_eye = y1_face + y2_eye_crop
                    
                    # Göz kutusunu (Yeşil) *orijinal frame'e* çiz
                    cv2.rectangle(frame, (final_x1_eye, final_y1_eye), (final_x2_eye, final_y2_eye), (0, 255, 0), 2)
                    cv2.putText(frame, f'EYE {conf_eye:.2f}', (final_x1_eye, final_y1_eye - 5), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 4. Sonucu ekranda göster
    cv2.imshow("Huni Yöntemi (Yüz > Göz)", frame)

    # 'q' tuşuna basılınca döngüden çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Temizlik yap
cap.release()
cv2.destroyAllWindows()
print("Kamera kapatıldı.")