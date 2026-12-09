# MG-MTNet – Beyin tümörü sınıflandırma ve bölütleme (Streamlit demosu)
import io
import numpy as np
import cv2
import h5py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import streamlit as st
from huggingface_hub import hf_hub_download

st.set_page_config(page_title='Beyin Tümörü – MG-MTNet', layout='wide')
torch.set_num_threads(2)

CLASS_NAMES = ['Menenjiyom', 'Glioma', 'Hipofiz']
IMG = 256
MODEL_REPO = 'suad22/beyin-tumoru-mgmtnet'


# ---------- 1) Önişleme: eğitimdekiyle birebir aynı ----------
def on_isle(image):
    image = image.astype(np.float32)
    lo, hi = np.percentile(image, [0.5, 99.5])
    image = np.clip(image, lo, hi)
    image = (image - lo) / (hi - lo + 1e-8)
    return cv2.resize(image, (IMG, IMG), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def dosya_oku(yuklenen):
    veri = yuklenen.getvalue()
    if yuklenen.name.lower().endswith('.mat'):
        with h5py.File(io.BytesIO(veri), 'r') as f:
            return np.array(f['cjdata']['image']).T.astype(np.float32)
    img = cv2.imdecode(np.frombuffer(veri, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError('Dosya okunamadı. Lütfen .mat, .png ya da .jpg yükleyin.')
    return img.astype(np.float32)
