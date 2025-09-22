from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load model
model = load_model('model.h5')

# Home page (upload form)
@app.route('/')
def index():
    return render_template('index.html')

# Endpoint untuk prediksi
@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    if not file:
        return "No file uploaded", 400

    # Simpan file sementara
    filepath = os.path.join('static', file.filename)
    file.save(filepath)

    # Preprocess sesuai model
    img = image.load_img(filepath, target_size=(512, 512))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    preds = model.predict(img_array)
    labels = ['biological', 'glass', 'metal','paper','plastic']
    predicted_index = np.argmax(preds, axis=1)[0]
    predicted_label = labels[predicted_index]

    return render_template('index.html', prediction=predicted_label, img_path=filepath)


if __name__ == '__main__':
    app.run(debug=True)
