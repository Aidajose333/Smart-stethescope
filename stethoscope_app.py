import streamlit as st
import pandas as pd
import numpy as np
import librosa
import matplotlib.pyplot as plt
import os

# ===========================
# BASIC CONFIG
# ===========================
st.set_page_config(page_title="Smart Stethoscope", page_icon="🩺", layout="wide")

USER_DB = "users.csv"

# Create user database if missing
if not os.path.exists(USER_DB):
    df = pd.DataFrame(columns=["username", "password", "role", "active"])
    df.to_csv(USER_DB, index=False)

# Helper functions
def load_users():
    return pd.read_csv(USER_DB)

def save_users(df):
    df.to_csv(USER_DB, index=False)

# ===========================
# USER AUTHENTICATION
# ===========================
def register_user(username, password):
    users = load_users()
    if username in users["username"].values:
        st.warning("Username already exists!")
        return
    new = pd.DataFrame([[username, password, "user", False]],
                       columns=["username", "password", "role", "active"])
    users = pd.concat([users, new], ignore_index=True)
    save_users(users)
    st.success("✅ Registered successfully! Wait for admin approval.")

def login_user(username, password):
    users = load_users()
    user = users[(users["username"] == username) & (users["password"] == password)]
    if user.empty:
        st.error("Invalid credentials!")
        return None
    if not bool(user.iloc[0]["active"]):
        st.warning("Your account is pending admin approval.")
        return None
    return user.iloc[0]["role"]

def activate_user(username):
    users = load_users()
    if username in users["username"].values:
        users.loc[users["username"] == username, "active"] = True
        save_users(users)

# ===========================
# HEART SOUND ANALYSIS
# ===========================
def analyze_heart_sound(file):
    y, sr = librosa.load(file, sr=None)
    rms = np.mean(librosa.feature.rms(y=y))
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))

    # Smarter classification rule
    if (rms < 0.03 and centroid < 1500):
        status = "🟢 Normal"
    else:
        status = "🔴 Abnormal"

    # Plot waveform
    fig, ax = plt.subplots(figsize=(8, 2))
    ax.plot(y, color='royalblue')
    ax.set_title("Heart Sound Waveform")
    ax.set_xlabel("Samples")
    ax.set_ylabel("Amplitude")

    return status, rms, zcr, centroid, fig

# ===========================
# APP INTERFACE
# ===========================
st.title("🩺 Smart Stethoscope AI Platform")

menu = ["Login", "Register", "Admin Login", "Remedies"]
choice = st.sidebar.selectbox("Navigation", menu)

if choice == "Register":
    st.subheader("Create a New Account")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")
    if st.button("Register"):
        register_user(u, p)

elif choice == "Login":
    st.subheader("User Login")
    u = st.text_input("Username")
    p = st.text_input("Password", type="password")
    if st.button("Login"):
        role = login_user(u, p)
        if role == "user":
            st.success(f"Welcome {u} 👋")
            uploaded_file = st.file_uploader("Upload heart sound (.wav)", type=["wav"])
            if uploaded_file:
                status, rms, zcr, centroid, fig = analyze_heart_sound(uploaded_file)
                st.pyplot(fig)
                st.subheader("🔍 Analysis Result")
                st.write(f"**Status:** {status}")
                st.write(f"RMS: `{rms:.5f}` | ZCR: `{zcr:.5f}` | Spectral Centroid: `{centroid:.2f}` Hz")

elif choice == "Admin Login":
    st.subheader("Admin Dashboard")
    a_user = st.text_input("Admin Username")
    a_pass = st.text_input("Admin Password", type="password")
    if st.button("Login as Admin"):
        if a_user == "admin" and a_pass == "admin123":
            st.success("Admin Access Granted ✅")
            users = load_users()
            st.dataframe(users)

            pending = users[users["active"] == False]
            if not pending.empty:
                st.write("### Pending Activations")
                for name in pending["username"]:
                    if st.button(f"Activate {name}"):
                        activate_user(name)
                        st.success(f"{name} activated!")
        else:
            st.error("Invalid admin credentials!")

elif choice == "Remedies":
    st.subheader("💊 Remedies & Advice")
    st.write("""
    - 🩺 **Normal Heart:** Maintain a healthy lifestyle, regular exercise, avoid smoking.
    - 🔴 **Murmur/Abnormal:** Consult a cardiologist. Possible conditions include valve issues.
    - 💧 Stay hydrated, manage stress, and monitor your heart regularly.
    """)

