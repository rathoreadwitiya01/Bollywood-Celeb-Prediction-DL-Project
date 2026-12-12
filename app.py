import pickle
import os
from keras_vggface import VGGFace
from keras_vggface.utils import preprocess_input
from keras.preprocessing import image
import numpy as np
import cv2 as cv

filename = []
feature_extract = []

model = VGGFace(model='resnet50', include_top=False, pooling='avg', input_shape=(224, 224, 3))

actors = os.listdir('data')

for actor in actors:
    for file in os.listdir(os.path.join('data', actor)):
        filename.append(os.path.join('data', actor, file))

pickle.dump(filename, open('filename.pkl', 'wb'))

def feature_extraction(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_arr = image.img_to_array(img)
    img_dims = np.expand_dims(img_arr, axis=0)
    preprocess = preprocess_input(img_dims, version=2)
    result = model.predict(preprocess).flatten()

    return result

for file in filename:
    feature_extract.append(feature_extraction(file, model))

pickle.dump(feature_extract, open('feature_extraction.pkl', 'wb'))