import numpy as np
import pandas as pd

# DATASET
dataset = pd.DataFrame({
    "asam": [8, 4, 4, 7, 5, 6],
    "kuat": [4, 5, 6, 7, 6, 5],
    "kelas": ["Baik", "Jelek", "Jelek", "Baik", "Jelek", "Baik"]
})

# PARAMETER
data_uji = np.array([7, 4])
jumlah_tetangga = 3

# HITUNG JARAK (versi berbeda)
jarak_list = []

for i in range(len(dataset)):
    titik = dataset.iloc[i][["asam", "kuat"]].values
    selisih = titik - data_uji
    jarak = np.linalg.norm(selisih)  # alternatif sqrt(sum(...))
    jarak_list.append(jarak)

dataset["jarak"] = jarak_list

# SORTING & AMBIL K TERDEKAT
dataset = dataset.sort_values("jarak")
k_terdekat = dataset.iloc[:jumlah_tetangga]

# VOTING MANUAL (tanpa mode)
vote = {}
for label in k_terdekat["kelas"]:
    vote[label] = vote.get(label, 0) + 1

prediksi = max(vote, key=vote.get)

# OUTPUT
print("=== DATASET + JARAK ===")
print(dataset[["asam", "kuat", "kelas", "jarak"]])

print("\nData uji:", data_uji)
print("Hasil klasifikasi:", prediksi)