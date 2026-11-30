# -*- coding: utf-8 -*-
"""
Raspberry Pi – GymCoach Camera Node
----------------------------------
- Preview contínuo A CORES  -> MQTT: AAIB/<topic>/preview
- Foto ML (150x150, CINZENTO) -> MQTT: AAIB/<topic>/shot
"""

import cv2
import json
import base64
import numpy as np
import threading as th
import paho.mqtt.client as mqtt
import time
import os
from datetime import datetime

# ======================================================
# CONFIGURAÇÃO
# ======================================================

BROKER = "192.168.1.98"
OUTPUT_DIR = "/home/pi/maria/projeto/imagens"
os.makedirs(OUTPUT_DIR, exist_ok=True)

mqtt_cmd = ""
topic_cmd = ""
topic_preview = ""
topic_shot = ""

img_id = 1


# ======================================================
# AUX
# ======================================================

def nome_ficheiro(idx: int) -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    return os.path.join(OUTPUT_DIR, f"img{idx}_{ts}.jpg")


def enviar_preview(client, frame_bgr):
    ok, buf = cv2.imencode(".jpg", frame_bgr)
    if not ok:
        return
    payload = json.dumps({
        "image": base64.b64encode(buf).decode("utf-8")
    })
    client.publish(topic_preview, payload)


def enviar_shot_ml(client, img_gray_150):
    """
    Envia imagem CINZENTA 150x150 para o PC (ML)
    """
    ok, buf = cv2.imencode(".jpg", img_gray_150)
    if not ok:
        return
    payload = json.dumps({
        "image": base64.b64encode(buf).decode("utf-8")
    })
    client.publish(topic_shot, payload)


# ======================================================
# MQTT THREAD
# ======================================================

def MQTT_TH(client):

    def on_connect(client, userdata, flags, rc):
        print("✅ MQTT ligado:", rc)
        client.subscribe(topic_cmd)

    def on_message(client, userdata, msg):
        global mqtt_cmd
        mqtt_cmd = msg.payload.decode().strip()
        print("📩 CMD:", mqtt_cmd)

    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(BROKER, 1883, 60)
    client.loop_forever()


def MQTT_Connect():
    global topic_cmd, topic_preview, topic_shot

    topic = input("Topic base (ex: PV): ").strip()
    topic_cmd     = f"AAIB/{topic}/cmd"
    topic_preview = f"AAIB/{topic}/preview"
    topic_shot    = f"AAIB/{topic}/shot"

    print("Subscribe cmd:   ", topic_cmd)
    print("Publish preview:", topic_preview)
    print("Publish shot:   ", topic_shot)

    client = mqtt.Client()
    th.Thread(target=MQTT_TH, args=[client], daemon=True).start()
    return client


# ======================================================
# CAMERA
# ======================================================

def WebCam_Connect():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Não foi possível abrir a câmara.")
        exit(1)
    print("📷 Câmara pronta.")
    return cap


# ======================================================
# MAIN
# ======================================================

def main():
    global mqtt_cmd, img_id

    client = MQTT_Connect()
    cam = WebCam_Connect()

    print("\nSistema pronto:")
    print("- Preview A CORES  -> /preview")
    print("- Foto ML (150x150 cinzento) -> /shot\n")

    last_preview = 0.0
    PREVIEW_PERIOD = 0.2  # ~5 FPS

    try:
        while True:
            ret, frame = cam.read()
            if not ret:
                break

            # -------- PREVIEW A CORES --------
            now = time.time()
            if now - last_preview >= PREVIEW_PERIOD:
                enviar_preview(client, frame)
                last_preview = now

            # -------- COMANDO --------
            if mqtt_cmd == "a":
                print("📸 A tirar foto para ML...")

                # garantir frame recente
                for _ in range(3):
                    cam.read()

                ret2, shot = cam.read()
                if not ret2:
                    print("❌ Erro na captura.")
                    mqtt_cmd = ""
                    continue

                # PRÉ-PROCESSAMENTO NO RPI (IGUAL AO TREINO)
                resized = cv2.resize(shot, (150, 150), interpolation=cv2.INTER_AREA)
                gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

                # guardar (debug)
                fname = nome_ficheiro(img_id)
                cv2.imwrite(fname, gray)
                print(f"💾 Guardado: {fname}")

                # enviar para ML
                enviar_shot_ml(client, gray)
                print("📤 Shot ML enviado por MQTT.")

                img_id += 1
                mqtt_cmd = ""

            time.sleep(0.01)

    finally:
        cam.release()
        client.disconnect()
        print("👋 Programa terminado.")


if __name__ == "__main__":
    main()
