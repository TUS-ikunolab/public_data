import cv2
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image
import glob
import os


#---------
#ML model
#---------
model = tf.keras.models.load_model("ML model.h5")

#---------
#input Voltage data
#---------
list = glob.glob('voltage data\\*.csv')

#---------
#Reconstruction
#---------
for i in list:
    x_train = []
    x_train.append(np.loadtxt(i))
    x_train = np.array(x_train)
    x_train = x_train.reshape(x_train.shape[0], -1, 1)

    y_predict = model.predict(x_train)
    y_predict = y_predict.reshape(y_predict.shape[:2])
    y6=y_predict[0]
    y6 = 255.0 * y6.reshape(152,152)

    image = Image.fromarray(y6)
    csvfilename = os.path.splitext(os.path.basename(i))[0]
    OUTPUT = 'reconstructed image.png'
    image.convert("RGB").save(OUTPUT, "PNG")
