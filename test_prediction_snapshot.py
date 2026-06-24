from insightface.app import FaceAnalysis
import cv2
import numpy as np

app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1, det_size=(640, 640))

def l2(v):
    v = np.asarray(v, dtype=np.float32)
    n = np.linalg.norm(v)
    return v / n if n != 0 else v

db = l2(np.load("me_embedding.npy"))

img = cv2.imread("snapshot4.png")

faces = app.get(img)

print("faces:", len(faces))

for f in faces:
    emb = f.embedding
    sim = np.dot(l2(emb), db)
    print("sim:", sim, "det:", f.det_score)