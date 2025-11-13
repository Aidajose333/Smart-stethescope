# stethoscope_dashboard.py
"""
Smart Stethoscope AI — Streamlit app (complete)
Features:
- Splash screen + images
- Public "Quick Sound Check" (upload & classify without login)
- User Register (users start inactive)
- Admin login (activate/deactivate users)
- Activated users can login -> upload sounds, view history
- Abnormal => remedies + warnings shown
- Robust JSON handling and native-type saving
Run:
    python -m streamlit run stethoscope_dashboard.py
"""

import streamlit as st
import json, os, time
from datetime import datetime
import numpy as np
import librosa
import matplotlib.pyplot as plt

# ----------------- Config -----------------
st.set_page_config(page_title="Smart Stethoscope AI", page_icon="🩺", layout="wide")
USERS_FILE = "users.json"
RESULTS_FILE = "results.json"

# ----------------- Utilities -----------------
def load_json(filename, default):
    if not os.path.exists(filename):
        with open(filename, "w") as f:
            json.dump(default, f)
        return default
    try:
        with open(filename, "r") as f:
            return json.load(f)
    except (json.JSONDecodeError, ValueError):
        with open(filename, "w") as f:
            json.dump(default, f)
        return default

def save_json(filename, data):
    # convert numpy types to Python builtins
    def convert(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, dict):
            return {k: convert(v) for k, v in o.items()}
        if isinstance(o, list):
            return [convert(v) for v in o]
        return o
    with open(filename, "w") as f:
        json.dump(convert(data), f, indent=2)

def classify_heart_sound(y):
    """Return (status:str, rms:float, zcr:float)."""
    y = np.asarray(y)
    if y.size == 0:
        return "Normal", 0.0, 0.0
    rms = float(np.mean(librosa.feature.rms(y=y)))
    zcr = float(np.mean(librosa.feature.zero_crossing_rate(y)))
    status = "Normal" if (rms < 0.02 and zcr < 0.1) else "Abnormal"
    return status, rms, zcr

def get_remedies():
    return [
        "Consult a cardiologist for detailed evaluation.",
        "Avoid caffeine, alcohol and smoking until evaluated.",
        "Monitor for chest pain, dizziness, or breathlessness.",
        "Take the recording to your clinician for further tests (ECG, echo)."
    ]

# ----------------- Load / ensure data -----------------
users = load_json(USERS_FILE, {})
results = load_json(RESULTS_FILE, [])

# ensure admin user exists and active
if not any(info.get("role") == "admin" for info in users.values()):
    users["admin"] = {"name": "Administrator", "password": "admin123", "role": "admin", "active": True}
    save_json(USERS_FILE, users)

# ----------------- Session state init -----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = None
if "role" not in st.session_state:
    st.session_state.role = None
# Keep admin logged in across small UI updates after activation actions
if "keep_admin" not in st.session_state:
    st.session_state.keep_admin = False
elif st.session_state.keep_admin:
    st.session_state.logged_in = True
    st.session_state.role = "admin"
    st.session_state.keep_admin = False

# ----------------- Styles / Splash -----------------
st.markdown("""
<style>
body { background-color: #f4f8ff; }
.card { background: white; border-radius:12px; padding:14px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); }
.title { color:#0b4da2; font-weight:700; }
.small { color:#444; }
</style>
""", unsafe_allow_html=True)

if "splash_shown" not in st.session_state:
    st.markdown("<div style='text-align:center;margin-top:20px;'>", unsafe_allow_html=True)
    st.image("https://cdn-icons-png.flaticon.com/512/2920/2920094.png", width=140)
    st.markdown("<h1 class='title'>Smart Stethoscope AI</h1>", unsafe_allow_html=True)
    st.markdown("<p class='small'>AI-assisted heart & lung sound quick-check</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    time.sleep(1.2)
    st.session_state.splash_shown = True

# ----------------- Layout: header -----------------
col_logo, col_title = st.columns([1,5])
with col_logo:
    st.image("https://cdn-icons-png.flaticon.com/512/1063/1063376.png", width=90)
with col_title:
    st.markdown("<h2 class='title'>Smart Stethoscope — Demo</h2>", unsafe_allow_html=True)
    st.markdown("<div class='small'>Quick check (public) • Register & login for personal history • Admin activation required</div>", unsafe_allow_html=True)

# ----------------- Sidebar navigation -----------------
page = st.sidebar.selectbox("Navigate", ["Quick Check", "Register", "Login", "Admin", "Logout"])

# ----------------- QUICK PUBLIC CHECK (no login required) -----------------
if page == "Quick Check":
    st.header("🔎 Quick Sound Check (no login required)")
    st.markdown("Place stethoscope diaphragm on chest and upload the recorded `.wav` here for an instant check.")
    uploaded_public = st.file_uploader("Upload a .wav (heart/lung) — Quick Check", type=["wav"], key="public_upload")
    if uploaded_public is not None:
        try:
            y, sr = librosa.load(uploaded_public, sr=None)
        except Exception as e:
            st.error("Could not read audio file: " + str(e))
        else:
            fig, ax = plt.subplots(figsize=(8,2))
            ax.plot(y, linewidth=0.5)
            ax.set_title("Waveform (Quick Check)")
            st.pyplot(fig)
            status, rms, zcr = classify_heart_sound(y)
            if status == "Normal":
                st.success("🟢 Quick Check: Normal")
            else:
                st.error("🔴 Quick Check: Abnormal — seek medical advice")
                st.markdown("**Suggested remedies / next steps:**")
                for r in get_remedies():
                    st.write("- " + r)
            st.write(f"RMS: `{rms:.5f}` | ZCR: `{zcr:.5f}`")

# ----------------- REGISTER -----------------
elif page == "Register":
    st.header("📝 Register")
    name = st.text_input("Full name", key="reg_name")
    uname = st.text_input("Username", key="reg_uname")
    pwd = st.text_input("Password", type="password", key="reg_pwd")
    if st.button("Create account"):
        if not uname or not pwd:
            st.error("Enter username and password.")
        elif uname in users:
            st.error("Username already exists.")
        else:
            users[uname] = {"name": name, "password": pwd, "role": "user", "active": False}
            save_json(USERS_FILE, users)
            st.success("Registered. Admin will activate your account before you can login.")

# ----------------- LOGIN -----------------
elif page == "Login":
    # If already logged-in user, show user dashboard
    if st.session_state.logged_in and st.session_state.role == "user":
        st.header(f"👋 Welcome, {users[st.session_state.username].get('name', st.session_state.username)}")
        st.markdown("Upload a personal recording (only visible for activated & logged-in users).")
        uploaded = st.file_uploader("Upload your .wav (private)", type=["wav"], key="user_upload")
        if uploaded is not None:
            try:
                y, sr = librosa.load(uploaded, sr=None)
            except Exception as e:
                st.error("Could not read audio: " + str(e))
            else:
                st.audio(uploaded)
                fig, ax = plt.subplots(figsize=(8,2))
                ax.plot(y, linewidth=0.5)
                ax.set_title("Waveform (Your upload)")
                st.pyplot(fig)
                status, rms, zcr = classify_heart_sound(y)
                st.write(f"RMS: `{rms:.5f}` | ZCR: `{zcr:.5f}`")
                if status == "Normal":
                    st.success("🟢 Result: Normal")
                else:
                    st.error("🔴 Result: Abnormal")
                    st.markdown("**Remedies / Next steps:**")
                    for r in get_remedies():
                        st.write("- " + r)
                        # Additional warnings
                    st.warning("If symptoms (chest pain, fainting, severe breathlessness) occur — seek emergency care.")
                # save result (native types)
                rec = {"username": st.session_state.username, "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                       "status": status, "rms": float(rms), "zcr": float(zcr)}
                results.append(rec)
                save_json(RESULTS_FILE, results)
                st.success("Saved to your history.")
        # show personal history
        user_hist = [r for r in results if r["username"] == st.session_state.username]
        st.markdown("### 📜 Your history (latest 10)")
        if user_hist:
            for rec in reversed(user_hist[-10:]):
                badge = "🟢" if rec["status"]=="Normal" else "🔴"
                st.markdown(f"- {rec['time']} — {badge} {rec['status']} (RMS={rec['rms']:.4f})")
        else:
            st.info("No history yet.")
        if st.button("Logout (user)"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.role = None
            st.experimental_rerun()

    else:
        st.header("🔐 User Login")
        user = st.text_input("Username", key="login_user")
        pwd = st.text_input("Password", type="password", key="login_pwd")
        if st.button("Login (user)"):
            if user not in users:
                st.error("User not found. Please register.")
            else:
                if not users[user].get("active", False):
                    st.warning("Account not activated yet. Please wait for admin approval.")
                elif users[user]["password"] != pwd:
                    st.error("Incorrect password.")
                else:
                    st.session_state.logged_in = True
                    st.session_state.username = user
                    st.session_state.role = users[user]["role"]
                    st.success("Logged in successfully.")
                    st.rerun()

# ----------------- ADMIN -----------------
elif page == "Admin":
    # Admin login form if not logged in as admin
    if not (st.session_state.logged_in and st.session_state.role == "admin"):
        st.header("🔐 Admin Login")
        admin_user = st.text_input("Admin username", key="admin_user")
        admin_pass = st.text_input("Admin password", type="password", key="admin_pass")
        if st.button("Login as admin"):
            if admin_user in users and users[admin_user].get("role")=="admin" and users[admin_user]["password"] == admin_pass:
                st.session_state.logged_in = True
                st.session_state.username = admin_user
                st.session_state.role = "admin"
                st.success("Admin logged in.")
                st.rerun()
            else:
                st.error("Invalid admin credentials.")
    else:
        st.header("👩‍⚕️ Admin Dashboard")
        st.markdown("Activate or deactivate user accounts (non-admins).")
        # show users with activate/deactivate buttons; preserve admin session using keep_admin flag + st.stop
        for uname, info in users.items():
            if info.get("role") == "admin":
                continue
            cols = st.columns([3,2,2])
            cols[0].write(f"**{info.get('name', uname)}** ({uname})")
            cols[1].write("🟢 Active" if info.get("active") else "🔴 Inactive")
            if info.get("active"):
                if cols[2].button(f"Deactivate", key=f"deact::{uname}"):
                    users[uname]["active"] = False
                    save_json(USERS_FILE, users)
                    st.session_state.keep_admin = True
                    st.success(f"Deactivated {uname}")
                    st.stop()
            else:
                if cols[2].button(f"Activate", key=f"act::{uname}"):
                    users[uname]["active"] = True
                    save_json(USERS_FILE, users)
                    st.session_state.keep_admin = True
                    st.success(f"Activated {uname}")
                    st.stop()

        st.markdown("---")
        st.subheader("All analysis results (recent)")
        if results:
            st.table(list(reversed(results))[:50])
        else:
            st.info("No results yet.")
        if st.button("Logout (admin)"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.role = None
            st.rerun()

# ----------------- LOGOUT page (alternate) -----------------
elif page == "Logout":
    if st.session_state.logged_in:
        if st.button("Confirm Logout"):
            st.session_state.logged_in = False
            st.session_state.username = None
            st.session_state.role = None
            st.success("Logged out.")
            st.rerun()
    else:
        st.info("You are not logged in.")

# -------------- End --------------
