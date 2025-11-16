import os
import shutil
import random
from math import floor


# Bölünecek dataset'in  klasörü
base_data_dir = "Goz_Data" 


split_ratio = 0.5 

#ana closor valid
image_source_dir = os.path.join(base_data_dir, "valid", "images")
label_source_dir = os.path.join(base_data_dir, "valid", "labels")

# test klosörü
image_test_dir = os.path.join(base_data_dir, "test", "images")
label_test_dir = os.path.join(base_data_dir, "test", "labels")



def ayirma_islemini_baslat():
    print(f"'{base_data_dir}/valid' klasöründen 'test' seti ayırma işlemi başlıyor...")

    # 1. Yeni 'test' klasörlerini oluştur (varsa da sorun değil)
    os.makedirs(image_test_dir, exist_ok=True)
    os.makedirs(label_test_dir, exist_ok=True)

    # 2. Kaynak 'valid/images' klasöründeki tüm resim dosyalarını bul
    try:
        all_images = [f for f in os.listdir(image_source_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    except FileNotFoundError:
        print(f"HATA: '{image_source_dir}' klasörü bulunamadı.")
        print("Roboflow'dan gelen 'valid' klasörünün orada olduğundan emin ol.")
        return

    total_images = len(all_images)
    if total_images == 0:
        print(f"HATA: '{image_source_dir}' klasöründe hiç resim dosyası bulunamadı.")
        return

    print(f"Toplam {total_images} adet 'valid' resmi bulundu.")

    # 3. Dosya listesini karıştır
    random.shuffle(all_images)

    # 4. 'test' için taşınacak dosya sayısını hesapla
    test_count = floor(total_images * split_ratio)
    valid_count = total_images - test_count

    print(f"Hesaplanan dağılım: VALID={valid_count} (kalacak), TEST={test_count} (taşınacak)")

    # 5. 'test'e taşınacak dosyaları seç
    test_files = all_images[:test_count]

    # 6. 'test' setini taşı
    print(f"\n{test_count} adet dosya 'test' klasörüne taşınıyor...")
    for img_file in test_files:
        base_name = os.path.splitext(img_file)[0]
        label_file = f"{base_name}.txt"
        
        # Kaynak yolları (valid içinden)
        src_img_path = os.path.join(image_source_dir, img_file)
        src_label_path = os.path.join(label_source_dir, label_file)
        
        # Hedef yolları (test içine)
        dest_img_path = os.path.join(image_test_dir, img_file)
        dest_label_path = os.path.join(label_test_dir, label_file)
        
        # Taşıma işlemi
        if os.path.exists(src_label_path):
            shutil.move(src_img_path, dest_img_path)
            shutil.move(src_label_path, dest_label_path)
        else:
            print(f"  Uyarı: {label_file} bulunamadı, {img_file} atlandı.")

    print("\n--------------------------------")
    print("Ayırma işlemi başarıyla tamamlandı!")
    print(f"valid klasöründe: {valid_count} dosya kaldı")
    print(f"test klasörüne:  {test_count} dosya taşındı")
    print("--------------------------------")

if __name__ == "__main__":
    ayirma_islemini_baslat()