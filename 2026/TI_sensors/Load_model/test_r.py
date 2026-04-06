import numpy as np
import tensorflow as tf
import glob
import os
import csv
import re

# -----------------------
# モデルを読み込む
# -----------------------
model = tf.keras.models.load_model("classification_model.h5")
print("Model loaded : classification_model.h5")

# -----------------------
#テストデータパス
# -----------------------
test_path = "C:\\EIT\\251120\\test_data\\*.csv"

file_list = glob.glob(test_path)

# -----------------------
#出力 CSV の作成
# -----------------------
output_csv = "prediction_results.csv"

with open(output_csv, mode="w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["filename", "predicted_label"])   

    # -----------------------
    #ファイルごとに予測
    # -----------------------
    for fname in file_list:
        arr = np.loadtxt(fname, delimiter=",")
        arr = arr.reshape(1, -1)   # (1,24)

        pred = model.predict(arr, verbose=0)
        pred_label = np.argmax(pred)

        #画面に表示
        print(f"file: {os.path.basename(fname)}  →  predict = {pred_label}")

        #CSVに書き込み
        writer.writerow([os.path.basename(fname), pred_label])

print("\n予測結果を prediction_results.csv に保存しました。")
