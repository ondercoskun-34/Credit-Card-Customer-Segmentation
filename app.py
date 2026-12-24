from pathlib import Path  # Modeli uygulama klasöründe bul
import streamlit as st  # Arayüz
import pandas as pd  # Model giriş tablosu
import joblib  # Kayıtlı modeli aç

st.set_page_config(page_title="CardScope | Customer segments", page_icon="◈", layout="wide")
st.html("""
<style>
.stApp {background:#090f17;color:#f3f7fc;color-scheme:dark}
header[data-testid="stHeader"] {background:transparent}
.stMainBlockContainer {max-width:1160px;padding:30px 34px!important;background:#101b28;border-radius:28px;margin:58px auto 30px;box-shadow:0 24px 70px #00000055}
.brand,.row {display:flex;align-items:center;justify-content:space-between;gap:8px}
.brand {padding-bottom:15px;border-bottom:1px solid #314156;font-size:22px;letter-spacing:-.8px}
.pill {border-radius:30px;padding:9px 16px;background:#23364b;color:white;font:500 13px Arial;letter-spacing:0}
.panel {background:#1b2838;border-radius:15px;padding:22px;color:#f3f7fc}
.panel h2 {font:600 22px Arial;color:#f3f7fc;padding:0;margin:0 0 10px}
.note {font:14px/1.5 Arial;color:#c2cfdf}
.caption {font: bold 11px Arial;letter-spacing:1.5px;text-transform:uppercase}
.big {font:600 32px Arial;margin:12px 0}
.bank {position:relative;isolation:isolate;overflow:hidden;border-radius:15px;background:linear-gradient(115deg,#102b47,#356189);padding:21px;margin-top:29px;box-shadow:0 -11px 0 -3px #c69c60,0 -22px 0 -7px #476580,0 -33px 0 -11px #233c53}
.bank:after {content:"";position:absolute;inset:0;z-index:-1;background:radial-gradient(circle,#ffffff12 48%,transparent 49%) center/100px 145px repeat-x}
.chip {width:38px;height:28px;background:linear-gradient(115deg,#fff0c1,#dcac62);border-radius:7px;margin:22px 0}
.track {background:#35465a;height:12px;border-radius:9px;overflow:hidden;margin:7px 0 16px}
.track div {height:100%;border-radius:9px}
[data-testid="stNumberInput"] label p {color:#e1ebf5!important;font-weight:600}
[data-testid="stNumberInput"] :is(input,button,[data-baseweb="input"],[data-baseweb="base-input"]) {background:#1d2d40!important;color:#f3f7fc!important;-webkit-text-fill-color:#f3f7fc}
.stButton button {background:#1864b5!important;color:white!important;border:0;border-radius:12px;min-height:48px}
.stButton button:hover {background:#2277ce!important}
@media(max-width:760px){.stMainBlockContainer{padding:18px!important;margin-top:42px}.brand{font-size:19px}.pill{font-size:11px}}
</style>
<div class="brand"><b>◈ &nbsp;CardScope</b><span class="pill">Customer segmentation</span></div>
""")

features = ["BALANCE", "PURCHASES", "CREDIT_LIMIT", "PAYMENTS"]  # Eğitim sırası
path = Path(__file__).with_name("model.pkl")  # Modelin yolu
if not path.exists():
    st.error("Place model.pkl next to app.py.")  # Eksik dosyayı bildir
    st.stop()
model = joblib.load(path)  # Yalnız kendi eğittiğin modeli kullan
if model.cluster_centers_.shape != (4, 4) or list(model.feature_names_in_) != features:
    st.error("Expected the four-segment credit card model with the original feature order.")
    st.stop()

# Küme numaraları değişse bile profilleri merkezlerin özelliklerine göre eşleştir
centers = pd.DataFrame(model.cluster_centers_, columns=features)
high = centers.PURCHASES.idxmax()  # En fazla alışveriş yapan grup
debt = centers.drop(high).BALANCE.idxmax()  # Kalanlar arasında en yüksek bakiye
low, mid = centers.drop([high, debt]).sort_values("PURCHASES").index
profiles = {
    low: ("Low spending", "Lower purchases, payments and credit limits.", "#59e1b5"),
    mid: ("Moderate spending", "Mid-range purchases and credit limits.", "#77baff"),
    debt: ("High balance", "High balances and relatively high credit limits.", "#ffc56d"),
    high: ("High spending", "The highest average purchases and payments.", "#ff927b")
}
left, middle, right = st.columns([1, 1.08, 1], gap="medium")  # Üç bölümlü panel
with middle:
    st.html('<div class="panel"><h2>Customer details</h2><div class="note">Enter all four amounts in the same currency.</div></div>')
    values = []  # Müşteri bilgileri
    for name, default in zip(features, [788., 491., 2164., 867.]):
        values.append(st.number_input(name.replace("_", " ").title(), min_value=0., value=default, step=100., key=name))
    analyze = st.button("Analyze customer  →", width="stretch")  # Analizi başlat
balance, purchases, limit, payments = values  # Girilen değerleri ayır
ratio = balance / limit * 100 if limit else None  # Sıfır limite karşı kontrol
usage = f"{ratio:.1f}%" if limit else "N/A"
with left:
    st.html(f"""
    <div class="panel"><div class="row"><b>Balance</b><span class="caption">Overview</span></div>
    <div class="big">{balance:,.2f}</div>
    <div class="row note"><span>Balance / limit</span><b>{usage}</b></div>
    <div class="track"><div style="width:{min(100,ratio or 0)}%;background:#61baff"></div></div>
    <div class="row note"><span>Credit limit</span><b>{limit:,.2f}</b></div></div>
    <div class="bank"><div class="row"><b>CardScope</b><span class="caption">Credit</span></div>
    <div class="chip"></div><div style="letter-spacing:3px">••••  ••••  ••••  2026</div>
    <div class="row" style="margin-top:24px"><span class="caption">Purchases</span>
    <span style="font:600 24px Arial">{purchases:,.2f}</span></div></div>""")

with right:
    if analyze or st.session_state.get("analyzed", False):
        st.session_state.analyzed = True  # İlk analizden sonra girişler değiştikçe sonucu güncelle
        data = pd.DataFrame([values], columns=features)  # Ölçeklendirmeden modele gönder
        cluster = int(model.predict(data)[0])  # Müşterinin kümesini bul
        title, description, color = profiles[cluster]  # Küme profilini getir
        label = f"Cluster {cluster} · K-Means"
    else:
        label, title = "K-Means · 4 clusters", "Customer segment"
        description, color = "Select Analyze customer to find the closest segment.", "#879db7"
    st.html(f"""<div class="panel" style="background:linear-gradient(120deg,{color}35,#192637);border:1px solid {color}95;border-left:5px solid {color}">
    <div class="caption" style="margin-bottom:16px;color:{color}">{label}</div><h2 style="color:{color}">{title}</h2>
    <div class="note" style="color:#e1eaf5">{description}</div></div>""")
    bars = ""  # Girilen tutarları ortak ölçekte karşılaştır
    for name, value, shade in zip(features, values, ["#8ea8c6","#e2b575","#58aafa","#4fc5b0"]):
        bars += f"""<div class="row note"><span>{name.replace('_',' ').title()}</span>
        <b>{value:,.2f}</b></div><div class="track"><div style="background:{shade};width:{100*value/(max(values) or 1)}%"></div></div>"""
    st.html(f'<div class="panel"><h2>Amount comparison</h2>{bars}</div>')


# Sayfa imzası
st.html("""
<footer style="display:block;position:static;text-align:center;border-top:1px solid #314156;padding:19px 0 0;margin-top:12px;color:#abbdd0;font:14px Arial">
Data Scientist <span style="color:#ccab71;padding:0 7px">·</span> <strong style="color:#f4f7fa">Önder Coşkun</strong>
</footer>
""")
