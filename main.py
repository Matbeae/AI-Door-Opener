import subprocess
import cv2
import numpy as np
import requests
import time
from insightface.app import FaceAnalysis
from numpy.linalg import norm

BASE_URL = "https://myhome.proptech.ru"
ACCESS_TOKEN = "..."
EXTERNAL_CAMERA_ID = ...

FFMPEG_PATH = r"D:\ffmpeg-8.1.1-essentials_build\bin\ffmpeg.exe"

HEADERS = {
    "Authorization": f"Bearer {ACCESS_TOKEN}",
    "Operator": "4",
    "User-Agent": "Xiaomi M2012K11AG | Android 15 | erth | 9.8.0 | | 4 | domofon"
}

# CPU-режим
app = FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=-1, det_size=(640, 640))


def l2_normalize(v):
    v = np.asarray(v, dtype=np.float32)
    n = norm(v)
    if n == 0:
        return v
    return v / n


known_faces = {
    "me": l2_normalize(np.load("me_embedding.npy"))
}


def cosine_sim(a, b):
    a = l2_normalize(a)
    b = l2_normalize(b)
    return float(np.clip(np.dot(a, b), -1.0, 1.0))


def open_door():
    url = f"{BASE_URL}/rest/v1/places/.../accesscontrols/.../actions"
    r = requests.post(url, headers=HEADERS, json={"name": "accessControlOpen"}, timeout=10)
    print("DOOR:", r.status_code, r.text)


def refresh_session():
    url = f"{BASE_URL}/api/mh-camera-personal/mobile/v1/video/refresh-user-session"
    r = requests.put(
        url,
        headers=HEADERS,
        params={"externalCameraId": EXTERNAL_CAMERA_ID},
        timeout=10
    )
    r.raise_for_status()


def get_hls_url():
    url = f"{BASE_URL}/rest/v1/forpost/cameras/{EXTERNAL_CAMERA_ID}/video"
    r = requests.get(
        url,
        headers=HEADERS,
        params={"LightStream": 0, "Format": "HLS"},
        timeout=10
    )
    r.raise_for_status()
    return r.json()["data"]["URL"]


def open_stream_ffmpeg(hls_url):
    cmd = [
        FFMPEG_PATH,
        "-loglevel", "quiet",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-reconnect", "1",
        "-reconnect_streamed", "1",
        "-reconnect_delay_max", "2",
        "-an",
        "-i", hls_url,
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-"
    ]

    pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=10 ** 7)

    width, height = 1280, 720
    frame_size = width * height * 3

    last_open_time = 0
    frame_skip = 0
    match_streak = 0
    last_seen = None

    try:
        while True:
            raw = pipe.stdout.read(frame_size)
            if len(raw) != frame_size:
                print("Stream restart...")
                break

            frame = np.frombuffer(raw, np.uint8).reshape((height, width, 3))

            frame_skip += 1
            if frame_skip % 4 != 0:
                cv2.imshow("Domofon AI", frame)
                if cv2.waitKey(1) == 27:
                    break
                continue

            faces = app.get(frame)

            best_sim = -1.0
            best_name = None

            for face in faces:
                # Если:
                #
                # size=40x50
                # size=60x70
                #
                # то качество слишком плохое для устойчивого распознавания.
                x1, y1, x2, y2 = face.bbox.astype(int)
                w = x2 - x1
                h = y2 - y1

                print(
                    f"FACE score={face.det_score:.2f} "
                    f"size={w}x{h}"
                )
                if face.det_score < 0.71:
                    continue
                emb = face.embedding

                if emb is None or np.any(np.isnan(emb)):
                    continue

                for name, db_emb in known_faces.items():
                    sim = cosine_sim(emb, db_emb)
                    if sim > best_sim:
                        best_sim = sim
                        best_name = name

            if best_name is not None:
                print(f"DEBUG best={best_name} sim={best_sim:.3f}")
                print(f"FACE SEEN at {time.strftime('%H:%M:%S')}")
                if best_sim >= 0.3:
                    match_streak += 1
                    last_seen = time.time()
                    print(f"MATCH {best_name} sim={best_sim:.3f} streak={match_streak}")

                    if match_streak >= 3 and time.time() - last_open_time > 5:
                        open_door()
                        last_open_time = time.time()
                        match_streak = 0
                else:
                    match_streak = 0
            else:
                # если лицо не видно какое-то время — сбрасываем серию
                if last_seen is None or time.time() - last_seen > 2:
                    match_streak = 0

            cv2.imshow("Domofon AI", frame)
            if cv2.waitKey(1) == 27:
                break

    finally:
        pipe.terminate()
        cv2.destroyAllWindows()


def main():
    refresh_session()
    hls_url = get_hls_url()
    print("HLS:", hls_url)
    open_stream_ffmpeg(hls_url)


if __name__ == "__main__":
    main()
