import os
import shutil
import random
from math import floor




base_data_dir = "Custom_Data"


image_source_dir = os.path.join(base_data_dir, "images", "train")
label_source_dir = os.path.join(base_data_dir, "labels", "train")


image_val_dir = os.path.join(base_data_dir, "images", "val")
label_val_dir = os.path.join(base_data_dir, "labels", "val")
image_test_dir = os.path.join(base_data_dir, "images", "test")
label_test_dir = os.path.join(base_data_dir, "labels", "test")


val_split = 0.15  # %15 Validation
test_split = 0.15 # %15 Test
#Kalan %70 'train' klasöründe
#Burada dataseti ayırma işlemini bitirdik


def ayirma_islemini_baslat():
    print("Dataset ayırma işlemi başlıyor...")

    # 1. Yeni 'val' ve 'test' klasörlerini oluştur (varsa da sorun değil)
    os.makedirs(image_val_dir, exist_ok=True)
    os.makedirs(label_val_dir, exist_ok=True)
    os.makedirs(image_test_dir, exist_ok=True)
    os.makedirs(label_test_dir, exist_ok=True)

    # 2.'images/train' klasöründeki tüm resim dosyalarını bul
    try:
        all_images = [f for f in os.listdir(image_source_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    except FileNotFoundError:
        print(f"HATA: '{image_source_dir}' klasörü bulunamadı.")
        print("Bütün resim dosyalarının bu klasörde olduğundan emin ol.")
        return

    total_images = len(all_images)
    if total_images == 0:
        print(f"HATA: '{image_source_dir}' klasöründe hiç resim dosyası bulunamadı.")
        return

    print(f"Toplam {total_images} adet resim bulundu.")

    #dosyayı karıştır
    random.shuffle(all_images)

    
    val_count = floor(total_images * val_split)
    test_count = floor(total_images * test_split)
    train_count = total_images - val_count - test_count

    print(f"Hesaplanan dağılım: TRAIN={train_count}, VAL={val_count}, TEST={test_count}")

    # 5. Dosyaları ayır
    val_files = all_images[:val_count]
    test_files = all_images[val_count : val_count + test_count]
    # Geri kalanlar (all_images[val_count + test_count:]) 'train'de kalacak

    # 6. 'val' setini taşı
    print(f"\n{val_count} adet dosya 'val' klasörüne taşınıyor...")
    for img_file in val_files:
        base_name = os.path.splitext(img_file)[0]
        label_file = f"{base_name}.txt"
        
        # Kaynak yolları
        src_img_path = os.path.join(image_source_dir, img_file)
        src_label_path = os.path.join(label_source_dir, label_file)
        
        # Hedef yolları
        dest_img_path = os.path.join(image_val_dir, img_file)
        dest_label_path = os.path.join(label_val_dir, label_file)
        
        # Taşıma işlemi
        if os.path.exists(src_label_path):
            shutil.move(src_img_path, dest_img_path)
            shutil.move(src_label_path, dest_label_path)
        else:
            print(f"  Uyarı: {label_file} bulunamadı, {img_file} atlandı.")

    # 7. 'test' setini taşı
    print(f"\n{test_count} adet dosya 'test' klasörüne taşınıyor...")
    for img_file in test_files:
        base_name = os.path.splitext(img_file)[0]
        label_file = f"{base_name}.txt"
        
        # Kaynak yolları
        src_img_path = os.path.join(image_source_dir, img_file)
        src_label_path = os.path.join(label_source_dir, label_file)
        
        # Hedef yolları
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
    print(f"images/train: {train_count} dosya kaldı")
    print(f"images/val:   {val_count} dosya taşındı")
    print(f"images/test:  {test_count} dosya taşındı")
    print("--------------------------------")

if __name__ == "__main__":
    
    ayirma_islemini_baslat()