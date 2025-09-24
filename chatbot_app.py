# =======================
# chatbot_app.py
# =======================

import streamlit as st
import torch
import joblib
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# =======================
# 1. Charger modèles sauvegardés
# =======================
clf = joblib.load("svm_model.joblib")

# Forcer CPU pour éviter erreur de device
embedder = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")  # pas besoin de ré-entraîner

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer_gpt = AutoTokenizer.from_pretrained("google/flan-t5-small")
model_gpt = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small").to(device)

# =======================
# 2. Fonctions utiles
# =======================
import re

def clean_text(text):
    text = re.sub(r"\[.*?\]", "", str(text))
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\w+", "", text)
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_input(text):
    return clean_text(text)

def predict_category(text):
    clean = preprocess_input(text)
    emb = embedder.encode([clean], convert_to_numpy=True)
    label = clf.predict(emb)[0]
    return label

# Réponses fixes
fixed_responses = {
    "anxiety": "Je comprends que tu sois anxieux. Prends un moment pour respirer profondément. Si cela devient trop difficile, parle à un proche ou un professionnel.",
    "depression": "Je suis désolé que tu ressentes cela. Si tu te sens en danger ou très mal, contacte immédiatement les services d'urgence locaux ou une ligne d'écoute.",
    "relationship": "Les problèmes relationnels sont difficiles. Essaie de communiquer calmement avec la personne concernée ou demande un soutien extérieur."
}

def generate_response(text, category, use_fixed=True, max_length=80):
    if use_fixed or category not in fixed_responses:
        return fixed_responses.get(category,
            "Merci pour ton message. Essaie de parler à un proche ou consulter un professionnel si nécessaire.")

    prompt = f"Texte: {text}\nCatégorie: {category}\nDonne une réponse brève et empathique:"
    input_ids = tokenizer_gpt.encode(prompt, return_tensors="pt").to(device)
    attention_mask = torch.ones(input_ids.shape, device=device)

    with torch.no_grad():
        outputs = model_gpt.generate(
            input_ids,
            attention_mask=attention_mask,
            max_length=max_length,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            num_return_sequences=1
        )

    generated = tokenizer_gpt.decode(outputs[0], skip_special_tokens=True).strip()
    if len(generated.split()) < 5:
        return fixed_responses.get(category, "Merci pour ton message.")
    return generated

# =======================
# 3. Interface Streamlit
# =======================
st.set_page_config(page_title="Chatbot Santé Mentale", layout="centered")
st.title("💬 Chatbot Santé Mentale")

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_input("Vous:", "")

if st.button("Envoyer") and user_input:
    cat = predict_category(user_input)
    response = generate_response(user_input, cat, use_fixed=True)  # True = réponse fixe fiable

    st.session_state.history.append(("Vous", user_input))
    st.session_state.history.append(("Chatbot", response))

# Afficher l'historique
for speaker, msg in st.session_state.history:
    if speaker == "Vous":
        st.markdown(f"**Vous:** {msg}")
    else:
        st.markdown(f"**Chatbot:** {msg}")
