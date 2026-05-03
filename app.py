import os, json, math
from datetime import datetime

import numpy as np
from PIL import Image, ImageOps
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, flash

# ---------------------- CONFIG ----------------------
MODEL_PATH   = os.environ.get("TPLANT_MODEL", "model_fp16.tflite")
LABEL_PATH   = os.environ.get("TPLANT_LABELS", "labels.json")
UPLOAD_DIR   = os.environ.get("TPLANT_UPLOADS", "static/uploads")
DATA_DIR     = os.environ.get("TPLANT_DATA", "data")
STATS_PATH   = os.path.join(DATA_DIR, "stats.json")
IMG_SIZE     = int(os.environ.get("TPLANT_IMG_SIZE", "224"))
TOPK         = int(os.environ.get("TPLANT_TOPK", "3"))

# Center crop fraction (0<frac<=1), e.g., 0.9 keeps 90% central square
CENTER_CROP_FRAC = float(os.environ.get("TPLANT_CENTER_CROP_FRAC", "0.9"))

PROVINCES = [
    "กรุงเทพมหานคร","กระบี่","กาญจนบุรี","กาฬสินธุ์","กำแพงเพชร","ขอนแก่น","จันทบุรี","ฉะเชิงเทรา",
    "ชลบุรี","ชัยนาท","ชัยภูมิ","ชุมพร","เชียงราย","เชียงใหม่","ตรัง","ตราด","ตาก","นครนายก",
    "นครปฐม","นครพนม","นครราชสีมา","นครศรีธรรมราช","นครสวรรค์","นนทบุรี","นราธิวาส","น่าน",
    "บุรีรัมย์","ปทุมธานี","ประจวบคีรีขันธ์","ปราจีนบุรี","ปัตตานี","พระนครศรีอยุธยา","พะเยา","พังงา",
    "พัทลุง","พิจิตร","พิษณุโลก","เพชรบุรี","เพชรบูรณ์","แพร่","ภูเก็ต","มหาสารคาม","มุกดาหาร",
    "แม่ฮ่องสอน","ยะลา","ยโสธร","ร้อยเอ็ด","ระนอง","ระยอง","ราชบุรี","ลพบุรี","ลำปาง","ลำพูน",
    "ศรีสะเกษ","สกลนคร","สงขลา","สตูล","สมุทรปราการ","สมุทรสงคราม","สมุทรสาคร","สระแก้ว",
    "สระบุรี","สิงห์บุรี","สุโขทัย","สุพรรณบุรี","สุราษฎร์ธานี","สุรินทร์","หนองคาย","หนองบัวลำภู",
    "อ่างทอง","อำนาจเจริญ","อุดรธานี","อุตรดิตถ์","อุทัยธานี","อุบลราชธานี","บึงกาฬ"
]

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("TPLANT_SECRET", "thaiplant-secret")  # สำหรับ flash message

# ---------------------- LOAD MODEL ----------------------
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {MODEL_PATH}")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
_input  = interpreter.get_input_details()[0]
_output = interpreter.get_output_details()[0]

input_index  = _input["index"]
output_index = _output["index"]
input_dtype  = _input["dtype"]   # np.float32 หรือ np.uint8
output_dtype = _output["dtype"]  # np.float32 หรือ np.uint8

# ---------------------- LOAD LABELS ----------------------
if not os.path.exists(LABEL_PATH):
    raise FileNotFoundError(f"ไม่พบไฟล์ labels.json: {LABEL_PATH}")

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    raw_labels = json.load(f)

# ปรับ labels ให้เป็น list เรียงตาม index 0..N-1 เสมอ
if isinstance(raw_labels, dict):
    keyed = {int(k): str(v) for k, v in raw_labels.items()}
    num_classes = max(keyed.keys()) + 1
    labels = [keyed[i] if i in keyed else f"Class_{i}" for i in range(num_classes)]
else:
    labels = [str(x) for x in raw_labels]
    num_classes = len(labels)

# ---------------------- UTILS ----------------------
def softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=-1, keepdims=True)

def load_stats():
    if not os.path.exists(STATS_PATH):
        return {"total": 0, "by_class": {}, "by_province": {}, "recent": []}
    with open(STATS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)

def save_stats(stats):
    with open(STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

def record_prediction(province: str, pred_label: str, confidence: float, filename: str):
    stats = load_stats()
    stats["total"] = int(stats.get("total", 0)) + 1

    bc = stats.get("by_class", {})
    bc[pred_label] = int(bc.get(pred_label, 0)) + 1
    stats["by_class"] = bc

    bp = stats.get("by_province", {})
    bp[province] = int(bp.get(province, 0)) + 1
    stats["by_province"] = bp

    rec = stats.get("recent", [])
    rec.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "province": province,
        "pred_class": pred_label,
        "confidence": f"{confidence*100:.2f}%",
        "filename": os.path.basename(filename)
    })
    stats["recent"] = rec[-50:]

    save_stats(stats)

def center_crop(img: Image.Image, frac: float = CENTER_CROP_FRAC) -> Image.Image:
    """ครอปสี่เหลี่ยมกลางภาพเพื่อโฟกัสใบ ลดฉากหลังรบกวน"""
    if not (0 < frac <= 1.0):
        return img
    w, h = img.size
    s = int(min(w, h) * frac)
    left = (w - s) // 2
    top  = (h - s) // 2
    return img.crop((left, top, left + s, top + s))

def tflite_dequantize(tensor: np.ndarray, details: dict) -> np.ndarray:
    """ถอดควอนไทซ์ y (uint8) -> float32 ด้วย scale/zero point จากเอาต์พุตของ TFLite"""
    q = details.get('quantization_parameters', details.get('quantization', None))
    # รูปแบบใหม่อยู่ใน 'quantization_parameters', เก่าอยู่ใน 'quantization'
    if isinstance(q, dict) and 'scales' in q and 'zero_points' in q and len(q['scales']) > 0:
        scale = float(q['scales'][0])
        zero  = int(q['zero_points'][0])
    elif isinstance(q, tuple) and len(q) == 2:
        scale, zero = float(q[0]), int(q[1])
    else:
        # ไม่มีเมตาดาตา ให้แปลงเป็น float และ normalize ตาม sum เป็น fallback
        t = tensor.astype(np.float32)
        s = t.sum()
        return t / s if s > 0 else t
    return scale * (tensor.astype(np.float32) - zero)

def preprocess_image(img_path: str, size: int = IMG_SIZE, expect_dtype=np.float32):
    """
    สำคัญ: โมเดลเทรนด้วย preprocess_input ในกราฟแล้ว
    - ถ้า expect_dtype == np.float32 → ป้อน float32 ช่วง 0..255 (ไม่หาร 255)
    - ถ้า expect_dtype == np.uint8   → ป้อน uint8 ดิบ 0..255
    """
    img = Image.open(img_path).convert("RGB")
    # ปรับแกนหมุนจาก EXIF (กันรูปกลับหัว/เอียง)
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass

    # ตัดกลาง (ลดพื้นหลัง) แล้วค่อย resize
    img = center_crop(img, CENTER_CROP_FRAC)
    img = img.resize((size, size))

    arr = np.array(img)
    if expect_dtype == np.uint8:
        arr = arr.astype(np.uint8)
        arr = np.expand_dims(arr, 0)  # [1, H, W, 3]
    else:
        arr = arr.astype(np.float32)  # *** ไม่หาร 255 ***
        arr = np.expand_dims(arr, 0)
    return arr

def predict_topk(img_path: str, k: int = TOPK):
    x = preprocess_image(
        img_path,
        size=IMG_SIZE,
        expect_dtype=(np.uint8 if input_dtype == np.uint8 else np.float32)
    )
    interpreter.set_tensor(input_index, x)
    interpreter.invoke()
    y = interpreter.get_tensor(output_index)  # shape: (1, num_classes) หรือ (num_classes,)

    # ยุบให้เป็น 1D
    y = np.squeeze(y)
    if y.ndim != 1:
        y = y.reshape(-1)

    # แยกสองกรณีตาม dtype เอาต์พุต
    if output_dtype == np.uint8:
        # INT8 path: ต้องถอดควอนไทซ์ก่อน แล้วค่อย softmax เพื่อความชัวร์
        y_f = tflite_dequantize(y, _output)
        probs = softmax(y_f[np.newaxis, :])[0]
    else:
        # FLOAT path: โดยมากเป็น softmax อยู่แล้ว; ถ้า sum ~1 ให้ใช้ตรง ๆ
        y = y.astype(np.float32)
        s = float(np.sum(y))
        if 0.999 <= s <= 1.001 and np.all(y >= 0.0) and np.all(y <= 1.0):
            probs = y
        else:
            probs = softmax(y[np.newaxis, :])[0]

    k = int(max(1, min(k, len(probs))))
    idx = probs.argsort()[-k:][::-1]
    results = []
    for i, ix in enumerate(idx, 1):
        label = labels[ix] if 0 <= ix < num_classes else f"Class_{int(ix)}"
        conf  = float(probs[ix])
        results.append({"rank": i, "index": int(ix), "label": label, "confidence": conf})
    return results

# ---------------------- ROUTES ----------------------
@app.route("/health")
def health():
    return {
        "status": "ok",
        "model_path": MODEL_PATH,
        "input_dtype": str(input_dtype),
        "output_dtype": str(output_dtype),
        "num_classes": num_classes,
        "img_size": IMG_SIZE
    }, 200

@app.route("/")
def home():
    io_str = f"in:{'UINT8' if input_dtype==np.uint8 else 'FLOAT32'} / out:{'UINT8' if output_dtype==np.uint8 else 'FLOAT32'}"
    model_type = f"TFLite ({io_str}) · {num_classes} classes · {IMG_SIZE}x{IMG_SIZE}"
    return render_template("index.html",
                           provinces=PROVINCES,
                           model_type=model_type)

@app.route("/predict", methods=["POST"])
def route_predict():
    if "image" not in request.files:
        flash("ไม่พบไฟล์ภาพ")
        return redirect(url_for("home"))

    file = request.files["image"]
    if file.filename == "":
        flash("ยังไม่ได้เลือกไฟล์")
        return redirect(url_for("home"))

    province = request.form.get("province", "ไม่ระบุจังหวัด")
    safe_name = file.filename.replace("/", "_").replace("\\", "_")
    fname = datetime.now().strftime("%Y%m%d_%H%M%S_") + safe_name
    fpath = os.path.join(UPLOAD_DIR, fname)
    file.save(fpath)

    try:
        topk = predict_topk(fpath, TOPK)
    except Exception as e:
        flash(f"เกิดข้อผิดพลาดระหว่างทำนาย: {e}")
        return redirect(url_for("home"))

    if topk:
        record_prediction(province, topk[0]["label"], topk[0]["confidence"], fpath)

    results = [{
        "rank": r["rank"],
        "index": r["index"],
        "label": r["label"],
        "confidence": f"{r['confidence']*100:.2f}%"
    } for r in topk]

    return render_template("result.html",
                           image_path=fpath.replace("\\", "/"),
                           results=results,
                           province=province)

@app.route("/dashboard")
def dashboard():
    stats = load_stats()

    by_class = stats.get("by_class", {})
    cls_sorted = sorted(by_class.items(), key=lambda x: x[1], reverse=True)
    cls_labels = [c for c, _ in cls_sorted[:20]]
    cls_values = [v for _, v in cls_sorted[:20]]

    by_prov = stats.get("by_province", {})
    prov_sorted = sorted(by_prov.items(), key=lambda x: x[1], reverse=True)
    prov_labels = [p for p, _ in prov_sorted[:20]]
    prov_values = [v for _, v in prov_sorted[:20]]

    return render_template("dashboard.html",
                           stats=stats,
                           cls_labels=cls_labels, cls_values=cls_values,
                           prov_labels=prov_labels, prov_values=prov_values)

if __name__ == "__main__":
    # แนะนำ: set TPLANT_CENTER_CROP_FRAC=1.0 หากไม่อยากครอป
    app.run(host="0.0.0.0", port=5000, debug=True)
