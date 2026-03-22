import streamlit as st
import pandas as pd
import joblib
import json
import time
import altair as alt

# โหลดโมเดล
@st.cache_resource
def load_model_artifacts():
    try:
        pipeline = joblib.load("model_artifacts/fatigue_pipeline.pkl")
        with open("model_artifacts/feature_names.json", "r", encoding='utf-8') as f:
            feature_names = json.load(f)
        with open("model_artifacts/model_metadata.json", "r", encoding='utf-8') as f:
            metadata = json.load(f)
        return pipeline, feature_names, metadata
    except Exception as e:
        return None, None, None

pipeline, feature_names, metadata = load_model_artifacts()

def predict_fatigue(features_df):
    prediction = pipeline.predict(features_df)[0]
    return max(0.0, min(10.0, prediction))

# ==========================================
# หน้า UI หลัก
# ==========================================
st.set_page_config(page_title="MindMeter: Fatigue Predictor", page_icon="🧠", layout="centered")

st.title("🧠 MindMeter: ระบบประเมินภาวะสมองล้า")
st.markdown("ตอบคำถาม 5 ข้อเกี่ยวกับพฤติกรรมของคุณ เพื่อประเมินความเสี่ยงภาวะหมดไฟ (Burnout)")
st.markdown("---")

# ฟอร์มรับข้อมูล (เหมือนเดิม)
stress_text = st.selectbox("1. ระดับความเครียดของคุณในช่วงนี้เป็นอย่างไร?", [
    "ชิลมาก ไม่มีความเครียดเลย", "เครียดนิดหน่อย รับมือได้สบาย",
    "ค่อนข้างเครียด เริ่มส่งผลกระทบการใช้ชีวิต", "เครียดจัด รู้สึกรับไม่ไหวแล้ว"
])
stress_mapping = {"ชิลมาก ไม่มีความเครียดเลย": 1.0, "เครียดนิดหน่อย รับมือได้สบาย": 4.0, "ค่อนข้างเครียด เริ่มส่งผลกระทบการใช้ชีวิต": 7.0, "เครียดจัด รู้สึกรับไม่ไหวแล้ว": 9.5}
stress_level = stress_mapping[stress_text]

st.markdown("**2. ระยะเวลาจ้องหน้าจอรวมต่อวัน**")
col_scr_h, col_scr_m = st.columns(2)
with col_scr_h: scr_h = st.number_input("ชั่วโมง (หน้าจอ)", min_value=0, max_value=24, value=8)
with col_scr_m: scr_m = st.number_input("นาที (หน้าจอ)", min_value=0, max_value=59, value=0)
daily_screen_time_hours = scr_h + (scr_m / 60.0)

sleep_quality_text = st.selectbox("3. คุณภาพการนอนหลับเมื่อคืนเป็นอย่างไร?", [
    "แย่มาก (หลับๆ ตื่นๆ, ตื่นมาอ่อนเพลีย)", "พอใช้ (มีตื่นกลางดึกบ้าง, ยังพักผ่อนไม่เต็มที่)",
    "ดี (หลับรวดเดียว, ตื่นมาสดชื่น)", "ดีเยี่ยม (หลับสนิทลึก, พลังงานล้นเหลือ)"
])
sleep_mapping = {"แย่มาก (หลับๆ ตื่นๆ, ตื่นมาอ่อนเพลีย)": 2.0, "พอใช้ (มีตื่นกลางดึกบ้าง, ยังพักผ่อนไม่เต็มที่)": 5.0, "ดี (หลับรวดเดียว, ตื่นมาสดชื่น)": 8.0, "ดีเยี่ยม (หลับสนิทลึก, พลังงานล้นเหลือ)": 10.0}
sleep_quality_score = sleep_mapping[sleep_quality_text]

st.markdown("**4. ระยะเวลาการนอนหลับต่อคืน**")
col_slp_h, col_slp_m = st.columns(2)
with col_slp_h: slp_h = st.number_input("ชั่วโมง (นอนหลับ)", min_value=0, max_value=24, value=7)
with col_slp_m: slp_m = st.number_input("นาที (นอนหลับ)", min_value=0, max_value=59, value=0)
sleep_duration_hours = slp_h + (slp_m / 60.0)

phone_usage_before_sleep_minutes = st.number_input("5. เล่นมือถือก่อนนอน (นาที)", min_value=0, max_value=300, value=30)
st.markdown("---")

# ปุ่มกดคำนวณ
if st.button("วิเคราะห์ผลลัพธ์ 🚀", use_container_width=True):
    if pipeline is not None and feature_names is not None:
        input_data = {
            'stress_level': stress_level, 'daily_screen_time_hours': daily_screen_time_hours,
            'sleep_quality_score': sleep_quality_score, 'sleep_duration_hours': sleep_duration_hours,
            'phone_usage_before_sleep_minutes': phone_usage_before_sleep_minutes
        }
        input_df = pd.DataFrame([input_data])

        with st.spinner('กำลังวิเคราะห์ข้อมูล...'):
            score = predict_fatigue(input_df)
            time.sleep(0.5)

        st.markdown(f"<h2 style='text-align: center;'>ระดับความล้าทางจิตใจ: <span style='color: #E74C3C;'>{score:.2f} / 10</span></h2>", unsafe_allow_html=True)

        if score >= 7.5: st.error("🚨 เสี่ยง Burnout สูง: ควรพักหน้าจอและหากิจกรรมผ่อนคลายด่วน!")
        elif score >= 5.0: st.warning("⚠️ มีความล้าสะสม: ลองลดการเล่นมือถือก่อนนอนเพื่อเพิ่มคุณภาพการนอนหลับ")
        else: st.success("✅ ยอดเยี่ยม: สภาพจิตใจสมดุลดีมาก รักษาวินัยแบบนี้ต่อไปครับ")

    else:
        st.error("เกิดข้อผิดพลาดในการโหลดโมเดล โปรดตรวจสอบโฟลเดอร์ model_artifacts")
