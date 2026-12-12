import pickle
from keras_vggface import VGGFAce
from mtcnn import MTCNN
from keras.preprocessing import image
import numpy as np
from keras_vggface.utils import preprocess_input
import cv2 as cv
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

model = VGGFAce(model='resnet50', include_top=False, input_shape=(224, 224, 3), pooling='avg')
detector = MTCNN()

img = Image.open('sample/img.png').convert('RGB')
img_arr = np.array(img)
face = detector.detect_faces(img_arr)
x, y, width, height = face[0]['box']
img = face[y + height, x + width]
img_arr = Image.fromarray(img)
img = image.resize((224, 224))
img_arr = np.asarray(img)
img = img_arr.astype('float_32')

img_dims = np.expand_dims(img_arr, axis=0)
preprocess = preprocess_input(img_dims)
result = model.predict(preprocess).flatten()

feature_list = np.array(pickle.load(open('feature_extraction.pkl', 'rb')))
filename = pickle.load(open('filename.pkl', 'rb'))

similarity = []

for feature in feature_list:
    similarity.append(cosine_similarity(result.reshape(1, -1), feature.reshape(1, -1)))

idx = sorted(enumerate(similarity), reverse=True, key=lambda x:x[1])[0][0]