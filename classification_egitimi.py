import os
from ultralytics import YOLO 


if __name__ == '__main__':

    
    
    # 'yolov8n-cls.pt' (Classification) modelini yüklüyoruz.
    
    model = YOLO('yolov8n-cls.pt') 

    # Dataset'in Yolu 
    dataset_path = r"C:\Users\genco\OneDrive\Desktop\Can Dostu\Goz_Durumu"

    #  Dataset kontrolü
    if not os.path.exists(dataset_path):
        print(f"HATA: '{dataset_path}' klasörü bulunamadı!")
        print(f"Lütfen 'classification_ayirici.py' script'ini çalıştırdığından emin ol.")
    
    else:
        print(f"'{dataset_path}' klasörü bulundu. GÖZ DURUMU (CLS) modeli eğitimi başlıyor...")
        print("GPU (NVIDIA) devrede, bu da hızlı olacak...")
        print("--------------------------------------------------")

        #  4. EĞİTİMİ BAŞLAT
        try:
            results = model.train(
                data=dataset_path,      # Dataset'imizin yolu (İçinde train/val/test olmalı)
                epochs=25,              
                imgsz=224,              # CLS için 640'a gerek yok, 224 standarttır
                batch=16,               
                name='eyestate_cls_model_v1' 
            )

            print("--------------------------------------------------")
            print("GÖZ DURUMU (CLS) EĞİTİMİ başarıyla tamamlandı!")
            
            print(f"Model 'runs/classify/eyestate_cls_model_v1' klasörüne kaydedildi.")
            print("En iyi modelin '.../weights/best.pt' olarak bulabilirsin.")
        
        except Exception as e:
            print(f"EĞİTİM SIRASINDA BİR HATA OLUŞTU: {e}")