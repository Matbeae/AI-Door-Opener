from insightface.app import FaceAnalysis
import cv2
import numpy as np

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1, det_size=(640, 640))

img = cv2.imread("meFather.jpg")
face = app.get(img)[0]

np.save("me_embedding.npy", face.embedding)