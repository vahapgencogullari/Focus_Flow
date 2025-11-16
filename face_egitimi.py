import os
from ultralytics import YOLO


if __name__ == '__main__':


    model = YOLO('yolov8n.pt') 

    
    yaml_path = './data.yaml'

    # yaml dosyayıs var mı kontrol edelim ki sonra hata almayalım
    
    if not os.path.exists(yaml_path):
        print(f"HATA: '{yaml_path}' dosyası bulunamadı!")
        print(f"Lütfen 'data.yaml' dosyasının 'face_egitimi.py' ile aynı klasörde olduğundan emin ol.")
    
    else:
        print(f"'{yaml_path}' dosyası bulundu. Eğitim başlıyor...")
        print("Eğer NVIDIA ekran kartın varsa (GPU) bu işlem hızlanacak.")
        print("Eğer sadece CPU varsa bu işlem ÇOK uzun sürebilir.")
        print("--------------------------------------------------")

        # Eğitim Aşaması
        try:
            results = model.train(
                data=yaml_path,         # data.yaml dosyamızın yolu
                epochs=50,              
                imgsz=640,              # Resimleri 640x640 boyut
                batch=8,                # Ekran kartına tek seferde 8 resim ver 
                name='face_detect_model_v1' # Kaydedilecek model klasörünün adı
            )

            print("--------------------------------------------------")
            print("Eğitim başarıyla tamamlandı!")
            print(f"Model ve sonuçlar 'runs/detect/face_detect_model_v1' klasörüne kaydedildi.")
            print("En iyi modelin '.../weights/best.pt' olarak bulabilirsin.")
        
        except Exception as e:
            print(f"EĞİTİM SIRASINDA BİR HATA OLUŞTU: {e}")
            print("Ekran kartı VRAM yetmiyor olabilir (batch=8'i 4'e düşür).")
            print("Ya da 'data.yaml' içindeki dosya yolları ('path:') yanlış olabilir.")