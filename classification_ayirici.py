import os
import shutil
import random



base_dir = "Goz_Durumu"

#Dataları ayarladık
train_split = 0.70  # %70 Train
val_split = 0.15    # %15 Validation
test_split = 0.15   # %15 Test



print(f"'{base_dir}' klasörü  ayrıştırılıyor...")

# Sınıf adlarını ('open', 'closed') otomatik bul
try:
    # 'base_dir' içindeki 'open', 'closed' gibi klasörleri bul
    class_names = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]
    
    # 'train', 'val', 'test' klasörlerini ayıklayalım (eğer script tekrar çalışırsa diye)
    class_names = [d for d in class_names if d not in ['train', 'val', 'test']]
    
    if not class_names:
        print(f"HATA: '{base_dir}' içinde 'open' veya 'closed' gibi alt klasörler bulunamadı.")
        print("Script'i daha önce çalıştırmış olabilirsin. 'Goz_Durumu' klasörünü kontrol et.")
        exit()
except FileNotFoundError:
    print(f"HATA: '{base_dir}' klasörü bulunamadı.")
    print(f"Lütfen '{base_dir}' klasörünün 'CAN DOSTU' içinde olduğundan emin ol.")
    print("Ve içinde 'open' ve 'closed' klasörleri olmalı.")
    exit()

print(f"Bulunan sınıflar: {class_names}")

# Hedef train/val/test klasörlerini oluştur
for split in ['train', 'val', 'test']:
    for class_name in class_names:
        # Örn: Goz_Durumu/train/open
        path = os.path.join(base_dir, split, class_name)
        os.makedirs(path, exist_ok=True)

# Her sınıf için (open, closed) resimleri ayır
for class_name in class_names:
    class_path = os.path.join(base_dir, class_name)
    
    # Sadece .jpg, .png, .jpeg resimleri al
    images = [f for f in os.listdir(class_path) 
              if os.path.isfile(os.path.join(class_path, f)) and f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    random.shuffle(images) # Resimleri karıştır
    
    total_images = len(images)
    if total_images == 0:
        print(f"Uyarı: '{class_name}' klasörü boş.")
        continue

    # Sayıları belirle
    n_train = int(total_images * train_split)
    n_val = int(total_images * val_split)
    # Geri kalan test'e gider
    
    # Resimleri ayır
    train_images = images[:n_train]
    val_images = images[n_train : n_train + n_val]
    test_images = images[n_train + n_val:]
    
    print(f"'{class_name}' sınıfı: {total_images} resim bulundu -> "
          f"Train: {len(train_images)}, Val: {len(val_images)}, Test: {len(test_images)}")

    # Resimleri yeni yerlerine taşı (move)
    for img in train_images:
        shutil.move(os.path.join(class_path, img), os.path.join(base_dir, 'train', class_name, img))
    for img in val_images:
        shutil.move(os.path.join(class_path, img), os.path.join(base_dir, 'val', class_name, img))
    for img in test_images:
        shutil.move(os.path.join(class_path, img), os.path.join(base_dir, 'test', class_name, img))
        
    # Ayırma bittikten sonra boşalan orijinal 'open'/'closed' klasörlerini sil
    try:
        os.rmdir(class_path)
    except OSError as e:
        print(f"Uyarı: '{class_path}' silinemedi, muhtemelen içinde gizli dosyalar var. Elle silebilirsin. {e}")


print("\n---------------------------------")
print("Ayırma işlemi tamamlandı!")
print(f"Tüm resimler '{base_dir}' klasörünün altındaki 'train', 'val', 'test' klasörlerine taşındı.")
print("Artık 'classification_egitimi.py' script'ini çalıştırmaya hazırsın.")