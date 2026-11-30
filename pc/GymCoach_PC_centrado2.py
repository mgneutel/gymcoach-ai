# GymCoach_PC.py – GymCoach AI App (Bíceps 4 classes + Squat 2 classes)
# UI: navbar azul centrada, sem duplicados, treino simplificado, /shot escondido

import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx
import threading as th
import paho.mqtt.client as mqtt
import time
import json
import base64
import numpy as np
import cv2
import os
from datetime import datetime

import tensorflow as tf

# ======================================================
# PATHS / CONFIG
# ======================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

OUTPUT_DIR = os.path.join(BASE_DIR, "imagens_pc")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_BICEP_PATH = os.path.join(MODELS_DIR, "bicep_curl_4classes_cnn.keras")
MODEL_SQUAT_PATH = os.path.join(MODELS_DIR, "squat_2classes_cnn.keras")

DEFAULT_BROKER = "192.168.1.98"
DEFAULT_TOPIC_NAME = "PV"

HISTORY_MAX = 10

EXERCISES = {
    "Bíceps curl": {
        "model_path": MODEL_BICEP_PATH,
        "class_names": ["correta", "curta", "demasiado", "sem_curl"],
        "img_size": (150, 150),
        "color_mode": "grayscale",
        "threshold_curl": 0.55,  # regra extra p/ bicep
    },
    "Agachamento": {
        "model_path": MODEL_SQUAT_PATH,
        "class_names": ["bem_feito", "mal_feito"],
        "img_size": (150, 150),
        "color_mode": "grayscale",
        "threshold_curl": None,
    },
}
# ======================================================
# STREAMLIT SETUP
# ======================================================

st.set_page_config(page_title="GymCoach AI", layout="wide")

# =========================
# CSS
# =========================
NAV_BLUE = "#B3E5FC"   # mesmo tom “azul” do cartão GymCoach AI

st.markdown(f"""
<style>

/* ===== REMOVE ESPAÇO BRANCO NO TOPO ===== */
section.main {{
    padding-top: 0rem;
}}

section.main > div:first-child {{
    padding-top: 0rem;
}}

/* ===== BACKGROUND GERAL ===== */
.main {{
    background: linear-gradient(135deg, #A0E7E5 0%, #B4F8C8 50%, #FBE7C6 100%);
    padding: 18px;
}}

h1 {{
    font-size: 3rem !important;
    font-weight: 900 !important;
    color: #1B4965 !important;
}}

h2, h3 {{
    color: #1B4965 !important;
    font-weight: 800 !important;
}}

.card {{
    background-color: rgba(255,255,255,0.78);
    padding: 18px 18px;
    border-radius: 22px;
    margin-bottom: 16px;
    box-shadow: 0px 6px 18px rgba(0,0,0,0.12);
}}

.stButton > button {{
    background-color: #F8C8DC;
    color: #5A3E52;
    border-radius: 18px;
    padding: 10px 22px;
    min-width: 140px;
    font-size: 1.0rem;
    font-weight: 650;
    border: none;
    box-shadow: 0 6px 16px rgba(0,0,0,0.14);
    transition: 0.22s;
}}

.stButton > button:hover {{
    background-color: #F5AECF;
    transform: scale(1.03);
}}

section[data-testid="stSidebar"] {{
    background-color: #1B4965;
}}

section[data-testid="stSidebar"] * {{
    color: white !important;
}}

.feedback-card {{
    padding: 16px 18px;
    border-radius: 18px;
    box-shadow: 0 6px 16px rgba(0,0,0,0.10);
    margin-top: 10px;
    margin-bottom: 6px;
}}

.feedback-title {{
    font-size: 1.15rem;
    font-weight: 900;
    margin-bottom: 6px;
}}

.feedback-text {{
    font-size: 1.0rem;
    margin: 0;
}}

.hist-row {{
    background: rgba(255,255,255,0.72);
    border-radius: 14px;
    padding: 10px 12px;
    box-shadow: 0 4px 10px rgba(0,0,0,0.08);
    margin-bottom: 10px;
}}

/* ===== NAVBAR TOP (real) ===== */
.gym-nav {{
  background: linear-gradient(135deg, #E3F6FF, {NAV_BLUE});
  padding: 18px 22px;
  border-radius: 30px;
  box-shadow: 0 10px 26px rgba(0,0,0,0.14);

  width: min(1000px, 94%);
  margin: 0 auto 24px auto;

  display: flex;
  justify-content: center;
  gap: 120px;

  position: sticky;
  top: 0;
  z-index: 999;
}}

.gym-nav a {{
  background-color: #F8C8DC;
  color: #5A3E52 !important;
  text-decoration: none !important;
  border-radius: 18px;
  padding: 10px 22px;
  min-width: 140px;
  text-align: center;
  font-size: 1.0rem;
  font-weight: 650;
  box-shadow: 0 6px 16px rgba(0,0,0,0.14);
  transition: 0.22s;
  display: inline-block;
}}

.gym-nav a:hover {{
  background-color: #F5AECF;
  transform: scale(1.03);
}}

.gym-nav a.active {{
  outline: 3px solid rgba(27,73,101,0.25);
}}

</style>
""", unsafe_allow_html=True)

# ======================================================
# MODEL CACHE
# ======================================================

@st.cache_resource(show_spinner=False)
def load_model_cached(model_path: str):
    return tf.keras.models.load_model(model_path)

def load_model_if_needed(model_path: str):
    if not os.path.exists(model_path):
        st.error(f"Modelo não encontrado em: {model_path}")
        return None
    try:
        return load_model_cached(model_path)
    except Exception as e:
        st.error(f"Erro ao carregar modelo ({os.path.basename(model_path)}): {e}")
        return None

# ======================================================
# HELPERS
# ======================================================

def go_to(page: str):
    st.session_state["page"] = page

def reset_current_exercise_session():
    st.session_state["RepCounter"] = {"total": 0, "correctas": 0}
    st.session_state["last_feedback"] = None

def reset_all_progress():
    st.session_state["RepCounter"] = {"total": 0, "correctas": 0}
    st.session_state["last_feedback"] = None
    st.session_state["history"] = []

def emoji_por_classe(classe: str) -> str:
    m = {
        "correta": "✅",
        "curta": "🔁",
        "demasiado": "⚠️",
        "sem_curl": "🤔",
        "bem_feito": "✅",
        "mal_feito": "⚠️",
    }
    return m.get(classe, "❓")

def bg_por_classe(classe: str) -> str:
    if classe in ("correta", "bem_feito"):
        return "#E7FFF0"
    if classe in ("curta",):
        return "#FFF7D6"
    if classe in ("demasiado", "mal_feito"):
        return "#FFE7D6"
    if classe in ("sem_curl",):
        return "#F2F2F2"
    return "#F4F4F4"

def interpretar_confianca(prob_percent: float):
    if prob_percent >= 75:
        return "🟢 Alta confiança", "O modelo está bastante seguro desta avaliação."
    elif prob_percent >= 50:
        return "🟡 Confiança média", "O modelo tem alguma dúvida. Pequenos ajustes podem ajudar."
    else:
        return "🔴 Baixa confiança", "O modelo não está seguro. Ajusta a posição da câmara e tenta novamente."

def make_thumbnail_rgb(frame_bgr, size=84):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    thumb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return thumb

def decode_mqtt_image(payload_bytes, imread_flag=cv2.IMREAD_COLOR):
    data = json.loads(payload_bytes.decode())
    img_bytes = base64.b64decode(data["image"])
    np_arr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(np_arr, imread_flag)
    return frame

def evaluate_on_gray150(model, gray150):
    arr = gray150.astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=(0, -1))  # (1,150,150,1)
    preds = model.predict(arr, verbose=0)[0]
    return preds

def avaliar_execucao(exercise_name: str, shot_gray150: np.ndarray):
    cfg = EXERCISES[exercise_name]
    model = load_model_if_needed(cfg["model_path"])
    if model is None:
        return "erro", 0.0, "Modelo não disponível."

    preds = evaluate_on_gray150(model, shot_gray150)
    class_names = cfg["class_names"]
    probs = {cls: float(p) for cls, p in zip(class_names, preds)}

    # Regra extra só para bíceps
    if exercise_name == "Bíceps curl":
        p_correta = probs.get("correta", 0.0)
        p_curta = probs.get("curta", 0.0)
        p_dem = probs.get("demasiado", 0.0)
        p_sem = probs.get("sem_curl", 0.0)

        p_com_curl = p_correta + p_curta + p_dem
        limiar = float(cfg.get("threshold_curl") or 0.0)

        if p_com_curl >= limiar:
            sub_classes = ["correta", "curta", "demasiado"]
            sub_probs = [p_correta, p_curta, p_dem]
            idx = int(np.argmax(sub_probs))
            classe = sub_classes[idx]
            prob = sub_probs[idx]
        else:
            classe = "sem_curl"
            prob = p_sem
    else:
        # Squat: argmax normal
        idx = int(np.argmax(preds))
        classe = class_names[idx]
        prob = float(preds[idx])

    prob_percent = float(prob) * 100.0

    # Mensagens por exercício/classe
    if exercise_name == "Bíceps curl":
        if classe == "correta":
            msg = "O bíceps curl parece bem executado! 💪"
        elif classe == "curta":
            msg = "Tenta aumentar um pouco a amplitude do bíceps curl. 🔁"
        elif classe == "demasiado":
            msg = "Controla o movimento: a amplitude parece excessiva no bíceps curl. ⚠️"
        elif classe == "sem_curl":
            msg = "Não parece haver bíceps curl neste frame. Ajusta posição e tenta novamente. 🤔"
        else:
            msg = "Não foi possível avaliar."
    else:
        if classe == "bem_feito":
            msg = "Agachamento bem executado! ✅ Mantém controlo e postura."
        elif classe == "mal_feito":
            msg = "Agachamento com execução a melhorar. ⚠️ Ajusta postura e amplitude."
        else:
            msg = "Não foi possível avaliar."

    return classe, prob_percent, msg

# ======================================================
# SESSION STATE
# ======================================================

if "page" not in st.session_state:
    st.session_state["page"] = "home"

if "MyData" not in st.session_state:
    st.session_state["MyData"] = {
        "MQTT_connected": False,
        "MQTT_update": False,
        "Broker": DEFAULT_BROKER,
        "TopicName": DEFAULT_TOPIC_NAME,
        "TopicPreview": f"AAIB/{DEFAULT_TOPIC_NAME}/preview",
        "TopicShot": f"AAIB/{DEFAULT_TOPIC_NAME}/shot",
        "LastPreview": None,      # BGR
        "LastPreviewTime": None,
        "LastShotGray": None,     # 150x150 gray
        "LastShotTime": None,
        "SelectedExercise": "Bíceps curl",
    }

if "RepCounter" not in st.session_state:
    st.session_state["RepCounter"] = {"total": 0, "correctas": 0}

if "session_goal" not in st.session_state:
    st.session_state["session_goal"] = 10

if "last_feedback" not in st.session_state:
    st.session_state["last_feedback"] = None  # (classe, prob_percent, msg)

if "history" not in st.session_state:
    st.session_state["history"] = []  # lista de dicts (global, mistura exercícios)

# ======================================================
# MQTT THREAD
# ======================================================

def MQTT_TH(client):
    def on_connect(client, userdata, flags, rc):
        st.session_state["MyData"]["MQTT_connected"] = True
        client.subscribe(st.session_state["MyData"]["TopicPreview"])
        client.subscribe(st.session_state["MyData"]["TopicShot"])

    def on_disconnect(client, userdata, rc):
        st.session_state["MyData"]["MQTT_connected"] = False

    def on_message(client, userdata, msg):
        try:
            if msg.topic.endswith("/preview"):
                frame = decode_mqtt_image(msg.payload, imread_flag=cv2.IMREAD_COLOR)
                st.session_state["MyData"]["LastPreview"] = frame
                st.session_state["MyData"]["LastPreviewTime"] = datetime.now().strftime("%H:%M:%S")
                st.session_state["MyData"]["MQTT_update"] = True

            elif msg.topic.endswith("/shot"):
                # shot é 150x150 CINZENTO vindo do RPI (enviado como jpeg)
                shot_gray = decode_mqtt_image(msg.payload, imread_flag=cv2.IMREAD_GRAYSCALE)
                if shot_gray is not None:
                    st.session_state["MyData"]["LastShotGray"] = shot_gray
                    st.session_state["MyData"]["LastShotTime"] = datetime.now().strftime("%H:%M:%S")
                    st.session_state["MyData"]["MQTT_update"] = True
        except Exception:
            pass

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect
    client.on_message = on_message

    client.connect(st.session_state["MyData"]["Broker"], 1883, 60)
    client.loop_forever()

if "mqttThread" not in st.session_state:
    st.session_state.mqttClient = mqtt.Client()
    t = th.Thread(target=MQTT_TH, args=[st.session_state.mqttClient], daemon=True)
    add_script_run_ctx(t)
    t.start()
    st.session_state.mqttThread = t

# ======================================================
# SIDEBAR
# ======================================================

with st.sidebar:
    st.markdown("## ⚙️ Configuração")

    st.session_state["MyData"]["Broker"] = st.text_input(
        "MQTT Broker",
        st.session_state["MyData"]["Broker"],
        key="sb_broker"
    )

    st.markdown("---")
    st.write("📡 MQTT:")
    if st.session_state["MyData"]["MQTT_connected"]:
        st.success("Ligado ✔️")
    else:
        st.info("A ligar...")

    st.markdown("---")
    st.write("🧠 Modelos:")
    for ex_name, cfg in EXERCISES.items():
        ok = os.path.exists(cfg["model_path"])
        st.caption(f"{'✅' if ok else '⚠️'} {ex_name}: {os.path.basename(cfg['model_path'])}")

    st.markdown("---")
    if st.button("🔄 Reiniciar progresso", key="sb_reset_all"):
        reset_all_progress()
        st.success("Progresso reiniciado!")


# ======================================================
# NAVBAR (topo)
# ======================================================

# Lê ?page= do URL
qp = st.query_params
if "page" in qp:
    st.session_state["page"] = qp["page"]

current_page = st.session_state.get("page", "home")

st.markdown(f"""
<div class="gym-nav">
  <a class="{'active' if current_page=='home' else ''}" href="/?page=home">🏠 Home</a>
  <a class="{'active' if current_page=='treino' else ''}" href="/?page=treino">🏋️ Treino</a>
  <a class="{'active' if current_page=='progresso' else ''}" href="/?page=progresso">📈 Progresso</a>
</div>
""", unsafe_allow_html=True)
# ======================================================
# HOME
# ======================================================

if st.session_state["page"] == "home":
    # imagem
    colL, colC, colR = st.columns([1, 2, 1])
    with colC:
        img_path = os.path.join(BASE_DIR, "home_exercise.png")
        if os.path.exists(img_path):
            st.image(img_path, width=780)

    # cartão
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #E3F6FF, {NAV_BLUE});
                padding: 22px; border-radius: 22px; text-align:center;
                box-shadow:0 10px 26px rgba(0,0,0,0.12); width:min(1000px, 94%); margin: 16px auto;">
        <h1 style="color:#1B4965; margin-bottom: 6px;">GYMCOACH AI</h1>
	<h2 style="color:#1B4965; margin-bottom: 6px;">O teu treinador inteligente em casa 💪</h2>
        <h3 style="font-size:1.5rem; margin:0;">Pronto para elevar o teu treino com AI?</h3>
    </div>
    """, unsafe_allow_html=True)

    # botões (uma vez, centrados)





    st.stop()

# ======================================================
# PROGRESSO
# ======================================================

if st.session_state["page"] == "progresso":
    st.markdown("<h1>📈 Progresso</h1>", unsafe_allow_html=True)

    rep = st.session_state["RepCounter"]
    total, correct = rep["total"], rep["correctas"]
    acc = (correct / total * 100) if total > 0 else 0.0
    goal = int(st.session_state["session_goal"])
    prog = min(total / goal, 1.0) if goal > 0 else 0.0

    st.markdown('<div class="card">', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Repetições (1 avaliação = 1 rep)", total)
    with c2:
        st.metric("Corretas", correct)
    with c3:
        st.metric("Precisão", f"{acc:.1f}%")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🎯 Objetivo (último definido)")
    st.progress(prog)
    st.write(f"**{total}/{goal}** repetições")
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### 🕒 Histórico das últimas {HISTORY_MAX} avaliações")
    hist = st.session_state["history"][-HISTORY_MAX:]
    if not hist:
        st.info("Ainda não há avaliações.")
    else:
        for item in reversed(hist):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.image(item["thumb"], width=84)
            with c2:
                st.markdown(
                    f"<div class='hist-row'>"
                    f"<b>{item['time']}</b> — <b>{item['exercise']}</b> · "
                    f"{emoji_por_classe(item['classe'])} <b>{item['classe']}</b> "
                    f"({item['prob']:.1f}%) · <i>{item['conf_label']}</i>"
                    f"</div>",
                    unsafe_allow_html=True
                )
    st.markdown("</div>", unsafe_allow_html=True)

    st.stop()

# ======================================================
# TREINO
# ======================================================

if st.session_state["page"] == "treino":
    st.markdown("<h1> Sessão de Treino</h1>", unsafe_allow_html=True)

    # voltar (corrigido: 1 clique)
    if st.button("⬅️ Voltar", key="treino_voltar_btn"):
        go_to("home")
        st.rerun()

    st.markdown("---")

    # Título pedido
    st.markdown("## Seleciona o exercício que queres fazer hoje")

with col1:
    ex_list = list(EXERCISES.keys())
    current = st.session_state["MyData"]["SelectedExercise"]
    idx = ex_list.index(current) if current in ex_list else 0
    selected = st.selectbox(
        "Exercício:",
        ex_list,
        index=idx,
        key="sel_exercicio"
    )

with col2:
    st.markdown("<div style='margin-top: 32px;'>", unsafe_allow_html=True)
    st.success(selected)
    st.markdown("</div>", unsafe_allow_html=True)

# se mudou de exercício: reset reps/feedback desta sessão (faz sentido UX)
if selected != st.session_state["MyData"]["SelectedExercise"]:
    st.session_state["MyData"]["SelectedExercise"] = selected
    reset_current_exercise_session()

    # tooltip câmara
    with st.expander("📌 Dicas rápidas para posicionar a câmara"):
        st.markdown("""
- Enquadra o corpo/segmento relevante (no bíceps: ombro–cotovelo–punho; no squat: tronco + pernas).
- Mantém distância estável (~1–2 m) e ângulo consistente.
- Fundo simples e boa iluminação (evitar contraluz).
- Câmara estável e sem cortes.
""")

    st.markdown("---")

    # “Número de Reps a atingir” (novo nome)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🎯 Número de Reps a atingir")

    # slider
    st.session_state["session_goal"] = st.slider(
        "Quantas repetições queres fazer nesta sessão?",
        min_value=5, max_value=50, step=5,
        value=int(st.session_state["session_goal"]),
        key="slider_goal"
    )

    rep = st.session_state["RepCounter"]
    goal = int(st.session_state["session_goal"])
    total = int(rep["total"])
    prog = min(total / goal, 1.0) if goal > 0 else 0.0

    st.progress(prog)
    st.write(f"**{total}/{goal}** repetições (1 avaliação = 1 rep)")
    st.markdown("</div>", unsafe_allow_html=True)

    # Preview (apenas cores)
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 📷 Preview (cores)")

    frame = st.session_state["MyData"]["LastPreview"]
    if frame is not None:
        st.image(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            caption=f"Último preview às {st.session_state['MyData']['LastPreviewTime']}",
            width=None
        )
    else:
        st.warning("Ainda não chegou nenhum preview do Raspberry.")
    st.markdown("</div>", unsafe_allow_html=True)

    # Sessão concluída (quando atinge as reps)
    if goal > 0 and total >= goal:
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.success("✅ Sessão Concluída! Parabéns 🎉")
        b1, b2, b3, b4 = st.columns([1, 1, 1, 1])
        with b2:
            if st.button("🔄 Reiniciar sessão", key="btn_done_reset"):
                reset_current_exercise_session()
                st.rerun()
        with b3:
            if st.button("🏋️ Selecionar outro exercício", key="btn_done_other"):
                reset_current_exercise_session()
                # fica na mesma página (treino), só “limpa” e volta ao topo
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)

        # Mesmo concluída, ainda podemos deixar ver o preview; mas bloqueamos avaliações
        st.info("Sessão concluída: podes reiniciar ou escolher outro exercício.")
        st.stop()

    # Ações
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("### 🎛 Ações")

    colA, colB, colC = st.columns(3)
    with colA:
        if st.button("📸 Tirar foto (delay 5s)", key="btn_take_photo"):
            topic_cmd = f"AAIB/{st.session_state['MyData']['TopicName']}/cmd"
            st.session_state.mqttClient.publish(topic_cmd, "a")
            st.success("Comando enviado! ⏳")

    with colB:
        if st.button("🤖 Avaliar execução", key="btn_eval"):
            shot = st.session_state["MyData"]["LastShotGray"]
            if shot is None:
                st.error("Ainda não chegou o /shot (150x150 cinzento). Clica em “Tirar foto”.")
            else:
                ex_name = st.session_state["MyData"]["SelectedExercise"]
                classe, prob_percent, msg = avaliar_execucao(ex_name, shot)

                # 1 avaliação = 1 rep
                st.session_state["RepCounter"]["total"] += 1
                if classe in ("correta", "bem_feito"):
                    st.session_state["RepCounter"]["correctas"] += 1

                st.session_state["last_feedback"] = (classe, prob_percent, msg)

                conf_label, _ = interpretar_confianca(prob_percent)
                thumb = make_thumbnail_rgb(st.session_state["MyData"]["LastPreview"], size=84) \
                        if st.session_state["MyData"]["LastPreview"] is not None else None

                st.session_state["history"].append({
                    "time": datetime.now().strftime("%H:%M:%S"),
                    "exercise": ex_name,
                    "classe": classe,
                    "prob": prob_percent,
                    "conf_label": conf_label,
                    "thumb": thumb if thumb is not None else np.zeros((84, 84, 3), dtype=np.uint8),
                })
                st.session_state["history"] = st.session_state["history"][-HISTORY_MAX:]

                st.rerun()

    with colC:
        if st.button("🔄 Reiniciar sessão", key="btn_reset_session"):
            reset_current_exercise_session()
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # Feedback (sem tags HTML a aparecer)
    if st.session_state["last_feedback"] is not None:
        classe, prob_percent, msg = st.session_state["last_feedback"]
        bg = bg_por_classe(classe)
        emoji = emoji_por_classe(classe)
        conf_label, conf_msg = interpretar_confianca(prob_percent)

        st.markdown(
            f"""
            <div class="feedback-card" style="background:{bg};">
                <div class="feedback-title">{emoji} {classe.upper()} ({prob_percent:.1f}%)</div>
                <p class="feedback-text"><b>{conf_label}</b></p>
                <p class="feedback-text" style="font-size:0.92rem; opacity:0.85;">{conf_msg}</p>
                <hr style="margin:8px 0; opacity:0.3;">
                <p class="feedback-text">{msg}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # (opcional) histórico pequenino no treino — podes remover se quiseres treino ainda mais “clean”
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown(f"### 🕒 Histórico (últimas {min(HISTORY_MAX, len(st.session_state['history']))})")
    hist = st.session_state["history"][-HISTORY_MAX:]
    if not hist:
        st.info("Ainda não há avaliações nesta app.")
    else:
        for item in reversed(hist):
            c1, c2 = st.columns([1, 4])
            with c1:
                st.image(item["thumb"], width=84)
            with c2:
                st.markdown(
                    f"<div class='hist-row'>"
                    f"<b>{item['time']}</b> — <b>{item['exercise']}</b> · "
                    f"{emoji_por_classe(item['classe'])} <b>{item['classe']}</b> "
                    f"({item['prob']:.1f}%) · <i>{item['conf_label']}</i>"
                    f"</div>",
                    unsafe_allow_html=True
                )
    st.markdown("</div>", unsafe_allow_html=True)

# ======================================================
# REFRESH AUTOMÁTICO (MQTT)
# ======================================================

if st.session_state["MyData"].get("MQTT_update", False):
    st.session_state["MyData"]["MQTT_update"] = False
    st.rerun()