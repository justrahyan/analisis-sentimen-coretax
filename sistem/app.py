from flask import Flask, render_template, request
import pandas as pd
import json
from joblib import load

app = Flask(__name__)

# ================================
# LOAD MODEL & VECTORIZER
# ================================
VECTORIZER_ASPEK = load("Model/tfidf_aspek_fix.pkl")
VECTORIZER_SENTIMEN = load("Model/tfidf_sentiment.pkl")

MODEL_ASPEK = load("Model/aspek_TFIDF_XGBoost.pkl")
MODEL_SENTIMEN = load("Model/sentiment_TFIDF_XGBoost.pkl")

LABEL_ASPEK = load("Model/label_aspek.pkl")
LABEL_SENTIMEN = load("Model/label_sentiment.pkl")

# ================================
# LOAD DATASET UNTUK DASHBOARD
# ================================
df = pd.read_csv("absa_final_output.csv")

df['sentiment'] = df['sentiment'].astype(str).str.lower()
df['aspect'] = df['aspect'].astype(str)

# ================================
# 1. DASHBOARD
# ================================
@app.route("/")
@app.route("/dashboard")
def dashboard():

    total_tweets = len(df)
    total_pos = (df['sentiment'] == "positive").sum()
    total_neg = (df['sentiment'] == "negative").sum()
    total_neutral = (df['sentiment'] == "neutral").sum()

    sentiment_distribution = df['sentiment'].value_counts().to_dict()
    top_sentiment = df[['username', 'text_asli', 'sentiment']].head(10).to_dict(orient="records")

    return render_template(
        "dashboard.html",
        total_tweets=total_tweets,
        total_pos=total_pos,
        total_neg=total_neg,
        total_neutral=total_neutral,
        sentiment_data=json.dumps(sentiment_distribution),
        sentiment_table=top_sentiment
    )


# ================================
# 2. ANALISIS ASPEK
# ================================
@app.route("/analisis_aspek")
def analisis_aspek():

    aspek_total = df['aspect'].value_counts().to_dict()

    sentiment_aspek = (
        df.groupby(["aspect", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    ).set_index("aspect").to_dict(orient="index")

    return render_template(
        "analisis_aspek.html",
        aspek_total=json.dumps(aspek_total),
        sentiment_aspek=json.dumps(sentiment_aspek)
    )


# ================================
# 3. INPUT DATA + PREDIKSI
# ================================
@app.route("/input_data", methods=["GET", "POST"])
def input_data():

    error = None
    table = None
    aspek_total = None
    sentiment_aspek = None

    if request.method == "POST":

        # Validasi file upload
        if "file" not in request.files:
            error = "File tidak ditemukan!"
            return render_template("input_data.html", error=error, table=table)

        file = request.files["file"]

        if file.filename == "":
            error = "Tidak ada file yang dipilih!"
            return render_template("input_data.html", error=error, table=table)

        # --- DETEKSI EKSTENSI (CSV / XLSX) ---
        filename = file.filename.lower()
        if "." not in filename:
            error = "Format file tidak diketahui. Gunakan CSV atau Excel (.xlsx/.xls)."
            return render_template("input_data.html", error=error, table=table)

        ext = filename.rsplit(".", 1)[1]

        # --- BACA FILE ---
        try:
            if ext == "csv":
                try:
                    # coba baca CSV normal
                    df_upload = pd.read_csv(file)
                except Exception:
                    # fallback: anggap tiap baris = 1 kolom review
                    file.stream.seek(0)
                    df_upload = pd.read_csv(file, sep=";", engine="python")
            elif ext in ("xlsx", "xls"):
                df_upload = pd.read_excel(file)
            else:
                error = "Format file tidak valid. Hanya mendukung CSV atau Excel (.xlsx/.xls)!"
                return render_template("input_data.html", error=error, table=table)
        except Exception:
            error = "Gagal membaca file. Pastikan format CSV/Excel benar."
            return render_template("input_data.html", error=error, table=table)

        # Pastikan ada kolom review
        if "review" not in df_upload.columns:
            error = "File harus memiliki kolom 'review'"
            return render_template("input_data.html", error=error, table=table)

        # Bersihkan data
        df_upload["review"] = df_upload["review"].astype(str).fillna("")
        df_upload = df_upload[df_upload["review"].str.strip() != ""]

        if df_upload.empty:
            error = "Semua baris kosong!"
            return render_template("input_data.html", error=error, table=table)

        # =====================
        #   PREDIKSI MODEL
        # =====================
        hasil_aspek = []
        hasil_sentimen = []

        for txt in df_upload["review"]:
            v_aspek = VECTORIZER_ASPEK.transform([txt])
            v_sent = VECTORIZER_SENTIMEN.transform([txt])

            pred_aspek = MODEL_ASPEK.predict(v_aspek)[0]
            pred_sent = MODEL_SENTIMEN.predict(v_sent)[0]

            aspek_label = LABEL_ASPEK.inverse_transform([pred_aspek])[0]
            sent_label = LABEL_SENTIMEN.inverse_transform([pred_sent])[0]

            hasil_aspek.append(aspek_label)
            hasil_sentimen.append(sent_label)

        df_upload["Predicted_Aspect"] = hasil_aspek
        df_upload["Predicted_Sentiment"] = hasil_sentimen

        # Convert ke table HTML
        table = df_upload.to_dict(orient="records")

        # =====================
        #   DATA UNTUK CHART
        # =====================
        aspek_total = df_upload["Predicted_Aspect"].value_counts().to_dict()

        sentiment_aspek = (
            df_upload.groupby(["Predicted_Aspect", "Predicted_Sentiment"])
            .size()
            .unstack(fill_value=0)
            .reset_index()
        ).set_index("Predicted_Aspect").to_dict(orient="index")

        # Kirim ke template
        return render_template(
            "input_data.html",
            error=error,
            table=table,
            aspek_total=json.dumps(aspek_total),
            sentiment_aspek=json.dumps(sentiment_aspek),
        )

    # GET
    return render_template("input_data.html", error=error, table=table)


# ================================
# RUN SERVER
# ================================
if __name__ == "__main__":
    app.run(debug=True)