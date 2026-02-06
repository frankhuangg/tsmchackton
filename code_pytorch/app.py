from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
import os
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
# --- 這裡 import 你的模型 ---
# 假設你的檔案叫 my_model.py，函式叫 predict_vector
try:
    from predict import predict_vector
    print("✅ 成功載入 predict.py")
except ImportError as e:
    print("⚠️ 找不到 my_model.py，將使用模擬數據" + str(e))
    # 如果沒找到檔案，用假的函式頂替，避免報錯
    import random
    def predict_vector(img):
        return random.uniform(-1,1), random.uniform(-1,1), random.uniform(-1,1)

app = Flask(__name__)
CORS(app) # 允許跨域請求

# 1. 首頁：直接回傳你的 Three.js HTML
@app.route('/')
def index():
    return send_file('index.html')

# 2. 預測 API：接收前端圖片，回傳向量
@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    
    file = request.files['image']
    
    try:
        # 呼叫你的模型
        x, y, z, bx, by, bz= predict_vector(file)
        
        # 回傳 JSON 給前端
        return jsonify({
            'x': float(-x),
            'y': float(-y),
            'z': float(-z),
            'baseline_x': float(-bx),
            'baseline_y': float(-by),
            'baseline_z': float(-bz)
        })
    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    print("🚀 伺服器啟動中...")
    print("請打開瀏覽器輸入: http://127.0.0.1:5000")
    app.run(debug=True, port=5000)