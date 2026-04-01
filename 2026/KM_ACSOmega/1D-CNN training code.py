import cv2
import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import glob
import csv

#------------
# Training dataset
#------------
x_train = [] 
#Voltage difference data
file_list=glob.glob("Voltage difference data\\*.csv")
for i in file_list:
    x_train.append(np.loadtxt(i))
x_train = np.array(x_train)
x_train = x_train.reshape(x_train.shape[0], -1, 1)
print("x_train size:", x_train.shape)

#------------
# Conductivity dataset
#------------
#Conductivity image
file_list2=glob.glob("Conductivity image\\*.png")
y_train = []
for j in file_list2:
    img = cv2.imread(j)
    gray_img = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    gray_img2 = np.array(gray_img).flatten()
    y_train.append(gray_img2/255.0)

y_train = np.array(y_train)
y_train = y_train.reshape(y_train.shape[0], -1, 1)

print("y_train size:", y_train.shape)

#------------
# NN model
#------------
input_shape = x_train.shape[1:]
model = tf.keras.models.Sequential()

model.add(tf.keras.layers.Conv1D(filters=8, kernel_size=21, padding='same',activation='relu'))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same'))

model.add(tf.keras.layers.Conv1D(filters=8, kernel_size=13, padding='same',activation='relu'))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same'))

model.add(tf.keras.layers.Conv1D(filters=16, kernel_size=7, padding='same',activation='relu'))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same'))

model.add(tf.keras.layers.Conv1D(filters=16, kernel_size=5, padding='same',activation='relu'))
model.add(tf.keras.layers.MaxPooling1D(pool_size=2, strides=2, padding='same'))

model.add(tf.keras.layers.Flatten())
model.add(tf.keras.layers.Dense(500,activation='relu'))
model.add(tf.keras.layers.Dropout(0.5))

model.add(tf.keras.layers.Dense(5000,activation='relu'))
model.add(tf.keras.layers.Dropout(0.5))

model.add(tf.keras.layers.Dense(10000,activation='relu'))
model.add(tf.keras.layers.Dropout(0.5))

model.add(tf.keras.layers.Dense(23104,activation='sigmoid'))

model.compile(loss="mse", optimizer="adam", metrics=['mae'])

#------------
# Train
#------------
hist = model.fit(x_train, y_train, batch_size=60, epochs=100, verbose=1)
history = hist.history

loss_num=history["loss"]
metrics_num=history['mae']

with open('loss.csv', mode='w', newline='') as file:    
    writer = csv.writer(file)
    for num in loss_num:
        writer.writerow([num])

with open('metrics.csv', mode='w', newline='') as file:    
    writer = csv.writer(file)
    for num in metrics_num:
        writer.writerow([num])

#------------
# Save ML model
#------------
model.summary()
model.save("ML model.h5")
