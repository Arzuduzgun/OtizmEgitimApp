from flask import Flask, request, jsonify
import joblib
import pandas as pd
import numpy as np

app = Flask(__name__)

# Model ve kodlayıcıları yükle
try:
    model = joblib.load("multi_model.pkl")
    encoders = joblib.load("encoders.pkl")
    mlb = joblib.load("mlb.pkl")
    print("✅ Model ve kodlayıcılar başarıyla yüklendi.")
except Exception as e:
    print(f"❌ Model yükleme hatası: {e}")

# Android'den gelen veri eşleştirmesi
android_to_model_mapping = {
    "dil": {
        "Hiç konuşmuyor": "hiç konuşmuyor",
        "Tek kelime kullanıyor": "tek kelime",
        "İki kelimelik cümleler kuruyor": "iki kelime",
        "Akıcı konuşuyor": "akıcı"
    },
    "iletisim": {
        "Göz teması kurmuyor": "göz teması kurmuyor",
        "Az göz teması kuruyor": "az kuruyor", 
        "Karşılıklı oyun oynuyor": "az kuruyor",  # En yakın eşleşme
        "Aktif sosyal iletişim kuruyor": "aktif"
    },
    "motor": {
        "Çok zayıf (makas kullanamıyor)": "çok zayıf",
        "Orta düzey (kalem tutabiliyor)": "orta",
        "İyi düzey (yazı yazabiliyor, kesebiliyor)": "iyi"
    },
    "hassasiyet": {
        "Işık hassasiyeti": "ışık",
        "Ses hassasiyeti": "ses", 
        "Dokunma hassasiyeti": "dokunma",
        "Yok": "ses"  # Default değer
    },
    "ilgi": {
        "Hayvanlar": "hayvanlar",
        "Sayılar": "sayılar",
        "Müzik": "müzik",
        "Taşıtlar": "taşıtlar",
        "Puzzle / Yapboz": "puzzle",
        "Resim / Boyama": "resim",
        "Kitaplar / Okuma": "kitap"
    }
}

@app.route('/oneri', methods=['POST'])
def get_oneri():
    try:
        # Android'den gelen veriyi al
        data = request.json
        print(f"📱 Gelen veri: {data}")
        
        # Veri eşleştirmesi yap
        mapped_data = {}
        for key, value in data.items():
            if key in android_to_model_mapping and value in android_to_model_mapping[key]:
                mapped_data[key] = android_to_model_mapping[key][value]
            else:
                print(f"⚠️ Eşleşmeyen veri: {key} = {value}")
                return jsonify({"error": f"Geçersiz veri: {key} = {value}"}), 400
        
        print(f"🔄 Eşleştirilen veri: {mapped_data}")
        
        # Veriyi encode et
        encoded_data = []
        feature_order = ["dil", "iletisim", "motor", "hassasiyet", "ilgi"]
        
        for feature in feature_order:
            if feature in mapped_data:
                try:
                    encoded_value = encoders[feature].transform([mapped_data[feature]])[0]
                    encoded_data.append(encoded_value)
                except ValueError as e:
                    print(f"❌ Encoding hatası {feature}: {e}")
                    return jsonify({"error": f"Bilinmeyen değer: {feature} = {mapped_data[feature]}"}), 400
            else:
                return jsonify({"error": f"Eksik veri: {feature}"}), 400
        
        # DataFrame oluştur
        input_df = pd.DataFrame([encoded_data], columns=feature_order)
        print(f"📊 Input DataFrame: {input_df}")
        
        # Tahmin yap
        prediction = model.predict(input_df)
        print(f"🔮 Ham tahmin: {prediction}")
        
        # Sonuçları decode et
        oneriler = mlb.inverse_transform(prediction)[0]
        print(f"✨ Öneriler: {list(oneriler)}")
        
        if len(oneriler) == 0:
            oneriler = ["Genel gelişim etkinlikleri", "Oyun terapisi", "Basit el-göz koordinasyonu"]
        
        return jsonify({
            "oneriler": list(oneriler),
            "durum": "basarili"
        })
        
    except Exception as e:
        print(f"❌ Genel hata: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": f"Sunucu hatası: {str(e)}"}), 500

@app.route('/test', methods=['GET'])
def test():
    return jsonify({
        "mesaj": "API çalışıyor!",
        "model_durumu": "Yüklendi" if 'model' in globals() else "Yüklenmedi"
    })

@app.route('/categories', methods=['GET'])
def get_categories():
    """Android uygulaması için kategorileri döndür"""
    return jsonify({
        "dil_kategorileri": list(android_to_model_mapping["dil"].keys()),
        "iletisim_kategorileri": list(android_to_model_mapping["iletisim"].keys()),
        "motor_kategorileri": list(android_to_model_mapping["motor"].keys()),
        "hassasiyet_kategorileri": list(android_to_model_mapping["hassasiyet"].keys()),
        "ilgi_kategorileri": list(android_to_model_mapping["ilgi"].keys())
    })

if __name__ == '__main__':
    print("🚀 Flask API başlatılıyor...")
    app.run(host='0.0.0.0', port=5000, debug=True)