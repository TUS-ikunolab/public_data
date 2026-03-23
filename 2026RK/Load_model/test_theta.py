import numpy as np
import tensorflow as tf
import glob
import os
import csv

# -----------------------
#モデルを読み込む
# -----------------------
model = tf.keras.models.load_model("classification_model.h5")
print("Model loaded : classification_model.h5")

# -----------------------
#テストデータパス
# -----------------------
test_path = "C:\\EIT\\251120\\test_data_2\\*.csv"
file_list = glob.glob(test_path)

# -----------------------
#出力 CSV の作成
# -----------------------
output_csv = "prediction_results_with_score.csv"

with open(output_csv, mode="w", newline="") as f:
    writer = csv.writer(f)

    # --- ヘッダ作成 ---
    header = ["filename", "predicted_label"]
    # softmax確率の列名 p0〜p47
    header += [f"p{i}" for i in range(48)]
    writer.writerow(header)

    # -----------------------
    #ファイルごとに予測
    # -----------------------
    for fname in file_list:
        arr = np.loadtxt(fname, delimiter=",")
        arr = arr.reshape(1, -1)   

        pred = model.predict(arr, verbose=0)

        #予測ラベル
        pred_label = int(np.argmax(pred))

        #softmax 確率値（48次元）
        pred_scores = pred[0].tolist()  

        #画面表示
        print(f"file: {os.path.basename(fname)}  →  predict = {pred_label}")

        #CSV書き込み（ファイル名, 予測ラベル, p0〜p47）
        writer.writerow([os.path.basename(fname), pred_label] + pred_scores)

print("\n予測結果と softmax スコアを prediction_results_with_score.csv に保存しました。")
