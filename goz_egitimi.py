import os
from ultralytics import YOLO


if __name__ == '__main__':

    

   
    model = YOLO('yolov8n.pt') 

    # --- 2. YAML Dosyasının Yolu ---
   
    
    yaml_path = './data_goz.yaml'  

  #yaml dosyası varmı kontrol 
    if not os.path.exists(yaml_path):
        print(f"HATA: '{yaml_path}' dosyası bulunamadı!")
        print(f"Lütfen 'data_goz.yaml' dosyasının 'goz_egitimi.py' ile aynı klasörde olduğundan emin ol.")
    
    else:
        print(f"'{yaml_path}' dosyası bulundu. GÖZ modeli eğitimi başlıyor...")
        print("GPU (NVIDIA) devrede, hızlı olacak...")
        print("--------------------------------------------------")

        # Eğitim
        try:
            results = model.train(
                data=yaml_path,         # data_goz.yaml yolu
                epochs=50,              
                imgsz=640,              # Resim boyutu
                batch=8,                # VRAM'e göre iyi 
                name='eye_detect_model_v1' #model adı
            )

            print("--------------------------------------------------")
            print("GÖZ EĞİTİMİ başarıyla tamamlandı!")
            print(f"Model ve sonuçlar 'runs/detect/eye_detect_model_v1' klasörüne kaydedildi.")
            print("En iyi göz modelin '.../weights/best.pt' olarak bulabilirsin.")
        
        except Exception as e:
            print(f"EĞİTİM SIRASINDA BİR HATA OLUŞTU: {e}")
            print("Ekran kartı VRAM yetmiyor olabilir (batch=8'i 4'e düşür).")
            print("Ya da 'data_goz.yaml' içindeki dosya yolları ('path:') yanlış olabilir.")