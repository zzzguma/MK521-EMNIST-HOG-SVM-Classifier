import pandas as pd
import numpy as np
import sys
import random
from sklearn.model_selection import LeaveOneOut
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.utils import shuffle
from skimage.feature import hog
from tqdm import tqdm # Import pustaka tqdm untuk progress bar profesional

# --- KONFIGURASI ---
DATA_FILE = 'emnist-letters-train.csv'
TOTAL_SAMPLES_REQUIRED = 13000
SAMPLES_PER_CLASS = 500
NUM_CLASSES = 26 # Huruf A-Z (Label 1-26)

# Fungsi untuk Ekstraksi Fitur HOG (Menggunakan Scikit-image)
def extract_hog_features(image):
    """Mengekstrak fitur HOG menggunakan scikit-image."""
    
    # Reshape menjadi 28x28 (uint8).
    image = image.reshape(28, 28).astype(np.uint8) 

    # --- TUNING PARAMETER HOG ---
    # Parameter ini harus Anda tuning untuk performa terbaik
    hog_features = hog(image, 
                       orientations=9,
                       pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2),
                       transform_sqrt=True,
                       feature_vector=True)
                           
    return hog_features.flatten()


# --- 1. MEMUAT DAN SAMPLING DATA ---
print(f"1. Memuat data dari {DATA_FILE}...")
try:
    df = pd.read_csv(DATA_FILE, header=None) 
except FileNotFoundError:
    print(f"ERROR: File {DATA_FILE} tidak ditemukan. Pastikan file sudah disalin ke folder ini.")
    sys.exit()

labels = df.iloc[:, 0].values
pixels = df.iloc[:, 1:].values 
print(f"   -> Total Sampel Awal: {len(df)}")


# Lakukan Sampling 13,000 sampel dengan distribusi seimbang (500 per kelas)
sampled_indices = []
print(f"2. Melakukan Sampling ({TOTAL_SAMPLES_REQUIRED} sampel total, 500/kelas)...")

for class_id in range(1, NUM_CLASSES + 1): 
    class_indices = np.where(labels == class_id)[0] 
    
    if len(class_indices) >= SAMPLES_PER_CLASS:
        sampled_indices.extend(random.sample(list(class_indices), SAMPLES_PER_CLASS))
    else:
        print(f"   Peringatan: Kelas {class_id} tidak memiliki cukup sampel ({len(class_indices)}).")

X_sampled = pixels[sampled_indices]
y_sampled = labels[sampled_indices]
X_sampled, y_sampled = shuffle(X_sampled, y_sampled, random_state=42)

print(f"   -> Total Sampel Akhir: {len(X_sampled)} (dengan {len(np.unique(y_sampled))} kelas)")


# --- 2. EKSTRAKSI FITUR HOG ---
print("\n3. Mengekstrak Fitur HOG...")
# Catatan: Gunakan tqdm untuk melihat progress ekstraksi fitur (lebih cepat dari LOOCV)
X_hog = np.array([extract_hog_features(img) for img in tqdm(X_sampled, desc="Ekstraksi HOG")])
print(f"   -> Dimensi Data Setelah HOG: {X_hog.shape}")


# --- 3. KLASIFIKASI SVM dan LOOCV ---
print("\n4. Memulai LOOCV dan Pelatihan SVM (Ini akan memakan waktu lama!)...")

loocv = LeaveOneOut() 
model_svm = SVC(kernel='linear', C=1, random_state=42) 

y_true_all = []
y_pred_all = []

# Loop LOOCV (Melatih model 13.000 kali!)
# Gunakan tqdm() di sekitar loocv.split() untuk Progress Bar
for train_index, test_index in tqdm(loocv.split(X_hog), 
                                     total=len(X_hog), 
                                     desc="LOOCV Progress"):
    
    X_train, X_test = X_hog[train_index], X_hog[test_index]
    y_train, y_test = y_sampled[train_index], y_sampled[test_index]
    
    model_svm.fit(X_train, y_train)
    
    y_pred = model_svm.predict(X_test)
    
    y_true_all.extend(y_test)
    y_pred_all.extend(y_pred)
    

# --- 4. EVALUASI DAN TAMPILAN METRIK ---
print("\n\n5. Evaluasi Performa (LOOCV Hasil):")

# Tampilkan Confusion Matrix
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_true_all, y_pred_all))

# Tampilkan Classification Report (Accuracy, Precision, F1-score)
print("\n--- Classification Report (Per Kelas) ---")
print(classification_report(y_true_all, y_pred_all, zero_division=0, 
                            target_names=[str(i) for i in range(1, NUM_CLASSES + 1)]))

# Tampilkan Accuracy Keseluruhan
accuracy = accuracy_score(y_true_all, y_pred_all)
print(f"\nAccuracy Keseluruhan: {accuracy * 100:.2f}%")


print("\n--- PROGRAM SELESAI ---")