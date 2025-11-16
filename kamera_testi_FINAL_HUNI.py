import cv2
from ultralytics import YOLO



face_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\face_detect_model_v1\weights\best.pt"
face_model = YOLO(face_model_yolu)

eye_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\detect\eye_detect_model_v1\weights\best.pt"
eye_model = YOLO(eye_model_yolu)


cls_model_yolu = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\runs\classify\eyestate_cls_model_v1\weights\best.pt"
model_cls = YOLO(cls_model_yolu)

print("FİNAL Huni Yöntemi (Yüz > Göz > Durum) modelleri yüklendi.")
print("Kapatmak için 'q' tuşuna basın.")

# Kamera akışını başlat
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

  
    face_results = face_model.predict(frame, conf=0.3, verbose=False)

    for r_face in face_results:
        boxes_face = r_face.boxes
        for box_face in boxes_face:
            
            x1_face, y1_face, x2_face, y2_face = box_face.xyxy[0].int().tolist()
            conf_face = box_face.conf[0]

            # Yüz kutusunu (Mavi) çiz
            cv2.rectangle(frame, (x1_face, y1_face), (x2_face, y2_face), (255, 0, 0), 2)
            # (İsteğe bağlı) Yüz skorunu yazdır
            # cv2.putText(frame, f'FACE {conf_face:.2f}', (x1_face, y1_face - 10), 
            #             cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            # GÖZ BULMA
            face_crop = frame[y1_face:y2_face, x1_face:x2_face]#face crop ile ilgili alan
            
            if face_crop.shape[0] == 0 or face_crop.shape[1] == 0:
                continue

            # Model 2'yi SADECE O KÜÇÜK YÜZ CROP'UNDA çalıştır
            eye_results = eye_model.predict(face_crop, conf=0.4, verbose=False)

            for r_eye in eye_results:
                boxes_eye = r_eye.boxes
                for box_eye in boxes_eye:
                    
                    x1_eye_crop, y1_eye_crop, x2_eye_crop, y2_eye_crop = box_eye.xyxy[0].int().tolist()
                    conf_eye = box_eye.conf[0]
                    
                    # Koordinatları orijinal frame'e geri taşı
                    final_x1_eye = x1_face + x1_eye_crop
                    final_y1_eye = y1_face + y1_eye_crop
                    final_x2_eye = x1_face + x2_eye_crop
                    final_y2_eye = y1_face + y2_eye_crop
                    
                    # Göz kutusunu (Yeşil) çiz
                    cv2.rectangle(frame, (final_x1_eye, final_y1_eye), (final_x2_eye, final_y2_eye), (0, 255, 0), 2)

                    # --- 4. HUNI ADIMI (GÖZ DURUMU - FİNAL) ---
                    # Model 2'nin bulduğu GÖZÜ kes (Crop)
                    eye_crop_for_cls = frame[final_y1_eye:final_y2_eye, final_x1_eye:final_x2_eye]

                    if eye_crop_for_cls.shape[0] == 0 or eye_crop_for_cls.shape[1] == 0:
                        continue
                    
                    # Model 3'ü (CLS) SADECE O KÜÇÜCÜK GÖZ CROP'UNDA çalıştır
                    cls_results = model_cls.predict(eye_crop_for_cls, verbose=False)
                    
                    # Sonucu al
                    # (Senin dataset'indeki klasör adlarına göre 'open' veya 'closed' olacak)
                    class_index = cls_results[0].probs.top1
                    class_name = model_cls.names[class_index].upper() # 'OPEN' veya 'CLOSED'
                    conf_cls = cls_results[0].probs.top1conf.item() # Güven skoru (örn: 0.99)
                    
                    # Duruma göre renk belirle
                    text_color = (0, 255, 0) # Yeşil (Açık)
                    if "CLOSE" in class_name:
                        text_color = (0, 0, 255) # Kırmızı (Kapalı)
                        
                    # FİNAL: Gözün üstüne "OPEN" veya "CLOSED" yaz
                    cv2.putText(frame, f'{class_name} ({conf_cls:.2f})', 
                                (final_x1_eye, final_y1_eye - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)


    # 5. Sonucu ekranda göster
    cv2.imshow("FINAL HUNI (Face > Eye > State)", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Temizlik yap
cap.release()
cv2.destroyAllWindows()
print("Kamera kapatıldı.")

