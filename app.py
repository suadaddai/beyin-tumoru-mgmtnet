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







# ---------- 2) Model mimarisi: eğitimdekiyle birebir aynı ----------
class ResNet34Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        r = torchvision.models.resnet34(weights=None)   # ağırlıklar best.pt'den gelecek
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = (x.repeat(1, 3, 1, 1) - self.mean) / self.std
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        return [s0, s1, s2, s3, s4]


class DecBlock(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=False)
        return self.conv(torch.cat([x, skip], 1))


class UNetDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.d4 = DecBlock(512, 256, 256); self.d3 = DecBlock(256, 128, 128)
        self.d2 = DecBlock(128, 64, 64);   self.d1 = DecBlock(64, 64, 32)
        self.head = nn.Conv2d(32, 1, 1)

    def forward(self, feats, out_size):
        s0, s1, s2, s3, s4 = feats
        x = self.d4(s4, s3); x = self.d3(x, s2); x = self.d2(x, s1); x = self.d1(x, s0)
        return F.interpolate(self.head(x), size=out_size, mode='bilinear', align_corners=False)


def masked_pool(feat, w):
    return (feat * w).sum((2, 3)) / (w.sum((2, 3)) + 1e-6)


class MGMTNet(nn.Module):
    def __init__(self, dropout=0.5, ring_kernel=5):
        super().__init__()
        self.enc = ResNet34Encoder(); self.dec = UNetDecoder()
        self.ring_kernel = ring_kernel
        self.head = nn.Sequential(nn.Linear(512 * 3 + 256 * 2, 512), nn.ReLU(inplace=True),
                                  nn.Dropout(dropout), nn.Linear(512, 3))

    def region_feats(self, feat, prob):
        p = F.interpolate(prob, size=feat.shape[-2:], mode='bilinear', align_corners=False)
        dil = F.max_pool2d(p, self.ring_kernel, stride=1, padding=self.ring_kernel // 2)
        ring = (dil - p).clamp(min=0)
        return masked_pool(feat, p), masked_pool(feat, ring)

    def forward(self, x):
        feats = self.enc(x)
        seg = self.dec(feats, x.shape[-2:])
        prob = torch.sigmoid(seg)                        # tahmin edilen maske
        z = [F.adaptive_avg_pool2d(feats[4], 1).flatten(1)]
        for lvl in [4, 3]:
            inside, ring = self.region_feats(feats[lvl], prob)
            z += [inside, ring]
        return {'cls': self.head(torch.cat(z, 1)), 'seg': seg}










# ---------- 3) Modeli indir ve yükle (yalnızca ilk açılışta) ----------
@st.cache_resource
def model_yukle():
    yol = hf_hub_download(repo_id=MODEL_REPO, filename='best.pt')
    sd = torch.load(yol, map_location='cpu')
    model = MGMTNet()
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    model.eval()
    return model


@torch.no_grad()
def tahmin_et(model, x):
    out = model(torch.from_numpy(x)[None, None])
    prob = torch.softmax(out['cls'], 1)[0].numpy()
    mask = (torch.sigmoid(out['seg'])[0, 0].numpy() > 0.5).astype(np.uint8)
    return prob, mask


def bindirme(x, mask):
    gorsel = np.stack([x] * 3, -1)
    gorsel[mask == 1] = 0.6 * gorsel[mask == 1] + 0.4 * np.array([1.0, 0.0, 0.0])
    gorsel = (np.clip(gorsel, 0, 1) * 255).astype(np.uint8)
    kontur, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(gorsel, kontur, -1, (255, 0, 0), 1)
    return gorsel



# ---------- 4) Arayüz ----------
import os
import glob

st.title('Beyin Tümörü Sınıflandırma ve Bölütleme – MG-MTNet')
st.markdown(
    'T1 ağırlıklı kontrastlı MRI kesitinden **tümör türünü** (menenjiyom, glioma, hipofiz) sınıflandırır ve '
    '**tümör bölgesini** bölütler. Model: MG-MTNet (maske kılavuzlu çok görevli ağ), Figshare beyin tümörü '
    'veri seti (Cheng ve ark.) ile hasta bazlı bölünmede eğitilmiştir.')
st.warning('Araştırma prototipidir, klinik tanı amacıyla kullanılamaz.')

with st.spinner('Model yükleniyor (ilk açılışta birkaç saniye sürebilir)...'):
    model = model_yukle()

yuklenen = st.file_uploader('MRI kesiti yükleyin (.mat, .png veya .jpg)', type=['mat', 'png', 'jpg', 'jpeg'])
ornekler = sorted(glob.glob('ornekler/*.png'))
secim = st.selectbox('...ya da test kümesinden bir örnek seçin',
                     ['(seçilmedi)'] + [os.path.basename(p) for p in ornekler])

ham = None
if yuklenen is not None:
    try:
        ham = dosya_oku(yuklenen)
    except Exception as e:
        st.error(f'Dosya okunamadı: {e}')
        st.stop()
elif secim != '(seçilmedi)':
    ham = cv2.imread(os.path.join('ornekler', secim), cv2.IMREAD_GRAYSCALE).astype(np.float32)

if ham is not None:
    x = on_isle(ham)
    prob, mask = tahmin_et(model, x)
    tahmin = int(prob.argmax())

    sol, sag = st.columns(2)
    with sol:
        st.image(x, caption='Önişlenmiş giriş (256×256)', clamp=True, width=380)
    with sag:
        st.image(bindirme(x, mask), caption='Bölütleme (kırmızı: tahmini tümör)', width=380)

    st.subheader(f'Tahmin: {CLASS_NAMES[tahmin]} (%{100 * prob[tahmin]:.1f})')
    for i, ad in enumerate(CLASS_NAMES):
        st.progress(float(prob[i]), text=f'{ad}: %{100 * prob[i]:.1f}')
    st.write(f'Tahmini tümör alanı: görüntünün %{100 * mask.mean():.2f}’i')
    if mask.sum() == 0:
        st.info('Model bu kesitte tümör bölgesi bulamadı.')
