import base64
import binascii
import io
from pathlib import Path

import cv2
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "model_sepatu_selected_v3.pkl"
EXPECTED_FEATURE_COUNT = 37

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["TEMPLATES_AUTO_RELOAD"] = True

_model_bundle = None


def _channel_statistics(values):
    values = values.astype(np.float64).ravel()
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "skew": float(np.nan_to_num(skew(values, bias=False))),
    }


def extract_features_from_rgb(rgb_arr):
    """Extract the 37 model features from an RGB image and return them by name."""
    if rgb_arr is None or rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError("Gambar harus berupa array RGB dengan tiga kanal.")

    resized = cv2.resize(rgb_arr, (256, 256), interpolation=cv2.INTER_AREA)
    features = {}

    for channel, name in enumerate(("R", "G", "B")):
        stats = _channel_statistics(resized[:, :, channel])
        features.update({
            name + "_mean": stats["mean"],
            name + "_std": stats["std"],
            name + "_skew": stats["skew"],
        })

    hsv = cv2.cvtColor(resized, cv2.COLOR_RGB2HSV)
    for channel, name in enumerate(("H", "S", "V")):
        stats = _channel_statistics(hsv[:, :, channel])
        features.update({
            name + "_mean": stats["mean"],
            name + "_std": stats["std"],
            name + "_skew": stats["skew"],
        })

    gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)
    glcm = graycomatrix(
        gray,
        distances=[1, 4],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=256,
        symmetric=True,
        normed=True,
    )
    for distance_index, distance_name in enumerate(("d1", "d4")):
        for prop in (
            "contrast",
            "dissimilarity",
            "homogeneity",
            "ASM",
            "energy",
            "correlation",
        ):
            values = graycoprops(glcm, prop)[distance_index]
            features[prop + "_" + distance_name] = float(np.mean(values))

        entropies = []
        for angle_index in range(4):
            probabilities = glcm[:, :, distance_index, angle_index]
            nonzero = probabilities[probabilities > 0]
            entropies.append(-np.sum(nonzero * np.log2(nonzero)))
        features["entropy_" + distance_name] = float(np.mean(entropies))

    edges = cv2.Canny(gray, 80, 180)
    edge_mask = edges > 0
    edge_count = int(np.count_nonzero(edge_mask))
    center_count = int(np.count_nonzero(edge_mask[48:208, 48:208]))
    features["edge_density_total"] = float(np.mean(edge_mask))
    features["edge_center_ratio"] = float(center_count / (edge_count + 1e-6))

    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude, orientation = cv2.cartToPolar(
        grad_x, grad_y, angleInDegrees=True
    )
    magnitude_threshold = np.percentile(magnitude, 75)
    selected = magnitude > magnitude_threshold
    angles = orientation[selected] % 180
    histogram, _ = np.histogram(
        angles, bins=8, range=(0, 180), density=True
    )
    histogram = histogram[histogram > 0]
    orientation_entropy = -np.sum(histogram * np.log2(histogram))

    features["edge_orientation_entropy"] = float(orientation_entropy)
    features["gradient_mag_mean"] = float(np.mean(magnitude))
    features["gradient_mag_std"] = float(np.std(magnitude))

    if len(features) != EXPECTED_FEATURE_COUNT:
        raise RuntimeError(
            "Jumlah fitur hasil ekstraksi tidak sesuai: "
            f"{len(features)} (seharusnya {EXPECTED_FEATURE_COUNT})."
        )
    return features


def _get_model_bundle():
    global _model_bundle
    if _model_bundle is None:
        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"File model tidak ditemukan: {MODEL_PATH}"
            )
        bundle = joblib.load(MODEL_PATH)
        required_keys = {"model", "label_encoder", "all_feature_columns"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
            raise ValueError(
                "Bundle model harus memuat 'model', 'label_encoder', "
                "dan 'all_feature_columns'."
            )
        columns = bundle["all_feature_columns"]
        if len(columns) != EXPECTED_FEATURE_COUNT:
            raise ValueError(
                f"Model harus memiliki {EXPECTED_FEATURE_COUNT} kolom fitur."
            )
        _model_bundle = bundle
    return _model_bundle


def _decode_image_data_uri(data_uri):
    if not isinstance(data_uri, str) or not data_uri.startswith("data:image/"):
        raise ValueError("Field image harus berisi data URI gambar.")
    try:
        header, encoded = data_uri.split(",", 1)
        if ";base64" not in header:
            raise ValueError("Format gambar harus menggunakan base64.")
        image_bytes = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Data gambar base64 tidak valid.") from exc

    try:
        with Image.open(io.BytesIO(image_bytes)) as pil_image:
            rgb_image = ImageOps.exif_transpose(pil_image).convert("RGB")
            return np.asarray(rgb_image, dtype=np.uint8)
    except (OSError, ValueError) as exc:
        raise ValueError("Data tidak dapat dibaca sebagai gambar.") from exc


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or "image" not in payload:
        return jsonify(status="error", error="Payload JSON harus memiliki field 'image'."), 400

    try:
        rgb_image = _decode_image_data_uri(payload["image"])
        features = extract_features_from_rgb(rgb_image)
    except ValueError as exc:
        return jsonify(status="error", error=str(exc)), 400

    try:
        bundle = _get_model_bundle()
        columns = bundle["all_feature_columns"]
        missing = [column for column in columns if column not in features]
        if missing:
            raise ValueError(
                "Kolom fitur model tidak cocok dengan ekstraktor: "
                + ", ".join(missing)
            )
        feature_row = np.asarray(
            [[features[column] for column in columns]], dtype=np.float64
        )
        model = bundle["model"]
        probabilities = model.predict_proba(feature_row)[0]
        encoded_classes = np.asarray(model.classes_, dtype=int)
        decoded_classes = bundle["label_encoder"].inverse_transform(encoded_classes)
        class_probabilities = {
            str(label): float(probability)
            for label, probability in zip(decoded_classes, probabilities)
        }
        if "berantakan" not in class_probabilities or "rapi" not in class_probabilities:
            raise ValueError(
                "Model harus menghasilkan kelas 'berantakan' dan 'rapi'."
            )
    except FileNotFoundError as exc:
        return jsonify(status="error", error=str(exc)), 503

    return jsonify(
        status="success",
        prob_berantakan=class_probabilities["berantakan"],
        prob_rapi=class_probabilities["rapi"],
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
