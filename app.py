# MG-MTNet + SegCBM – Beyin tümörü sınıflandırma, bölütleme ve kavram tabanlı açıklama (Streamlit demosu)
import io
import os
import glob
import json

import numpy as np
import pandas as pd
import cv2
import h5py
import traceback
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import altair as alt
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.linear_model import LogisticRegression
from huggingface_hub import hf_hub_download

st.set_page_config(page_title='Beyin Tümörü – MG-MTNet ve SegCBM', layout='wide')
torch.set_num_threads(2)

CLASS_NAMES = ['Menenjiyom', 'Glioma', 'Hipofiz']
IMG = 256
MODEL_REPO = 'suad22/beyin-tumoru-mgmtnet'

# Tema renkleri
CYAN, INDIGO, MAVI = '#19cee6', '#3119e6', '#1968e6'
METIN, SOLUK, CIZGI, ZEMIN2 = '#1b2240', '#5b6478', '#e3e8f4', '#f4f7fd'


# =====================================================================
# 1) Önişleme: eğitimdekiyle birebir aynı
# =====================================================================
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


# =====================================================================
# 2) Model mimarisi: eğitimdekiyle birebir aynı
# =====================================================================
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


# =====================================================================
# 3) SegCBM: kavram formülleri (defterdeki hücre 27 ve 27b ile BİREBİR aynı)
# =====================================================================
# --- SEGCBM_BASLA ---
KAVRAMLAR = ['kenar', 'merkez', 'keskinlik', 'heterojenlik', 'nekroz', 'kontrast', 'kompaktlik', 'cevre']
EPS, RING_W, NEKROZ_T = 1e-6, 8, 0.05
_GY, _GX = np.mgrid[0:IMG, 0:IMG].astype(np.float32)
_RING_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_W + 1, 2 * RING_W + 1))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


def kafa_maskesi(x, esik=0.08):
    b = (x.astype(np.float32) > esik).astype(np.uint8)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, _K7)
    n, lab, st_, _ = cv2.connectedComponentsWithStats(b, 8)
    if n > 1:
        b = (lab == 1 + np.argmax(st_[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    f = np.pad(b, 1)
    h = np.zeros((f.shape[0] + 2, f.shape[1] + 2), np.uint8)
    cv2.floodFill(f, h, (0, 0), 1)
    return b | (1 - f[1:-1, 1:-1])


def grad_buyuklugu(a):
    gy, gx = np.gradient(a)
    return np.sqrt(gx ** 2 + gy ** 2)


def kavramlar(x, p, B):
    x = x.astype(np.float32); p = p.astype(np.float32)
    B = np.maximum(B, (p > 0.5).astype(np.uint8))
    A = p.sum()
    if A < 1:
        return np.full(len(KAVRAMLAR), np.nan, np.float32)
    rB = np.sqrt(B.sum() / np.pi)
    dist = cv2.distanceTransform(B, cv2.DIST_L2, 5)
    sec = p >= 0.5
    if not sec.any():
        sec = p >= p.max()
    kenar = 1 - dist[sec].min() / rB
    cy, cx = _GY[B > 0].mean(), _GX[B > 0].mean()
    merkez = (p * np.sqrt((_GY - cy) ** 2 + (_GX - cx) ** 2)).sum() / A / rB
    gp, gx_ = grad_buyuklugu(p), grad_buyuklugu(x)
    cevre_uz = gp.sum()
    keskinlik = (gp * gx_).sum() / (cevre_uz + EPS)
    mu = (p * x).sum() / A
    heterojenlik = np.sqrt((p * (x - mu) ** 2).sum() / A)
    tau = np.median(x[B > 0])
    nekroz = (p / (1 + np.exp(-(tau - x) / NEKROZ_T))).sum() / A
    R = np.clip(cv2.dilate(p, _RING_K) - p, 0, 1) * B
    muR = (R * x).sum() / (R.sum() + EPS)
    kontrast = mu / (muR + EPS)
    kompaktlik = 4 * np.pi * A / (cevre_uz ** 2 + EPS)
    cevre = muR / (x[B > 0].mean() + EPS)
    return np.array([kenar, merkez, keskinlik, heterojenlik, nekroz, kontrast, kompaktlik, cevre], np.float32)


def ham_katki(ana, c):
    # Toplamsal model (StandardScaler → SplineTransformer → LR): logit_k = sabit_k + Σ_j katkı_kj
    sc, sp, lr = ana[0], ana[1], ana[2]
    Bz = sp.transform(sc.transform(c[None]))[0]
    nb = Bz.shape[0] // len(c)
    return np.array([[lr.coef_[k, j * nb:(j + 1) * nb] @ Bz[j * nb:(j + 1) * nb] for j in range(len(c))]
                     for k in range(3)])


def segcbm_calistir(x, maske, paket):
    B = kafa_maskesi(x)
    c = kavramlar(x, maske, B)
    if np.isnan(c).any():
        return dict(B=B, c=c, prob=None, K=None)
    ana = paket['ana']
    prob = ana.predict_proba(c[None])[0]
    K = ham_katki(ana, c) - paket['katki_ref']     # tipik eğitim kesitine göre ortalanmış katkılar (3 × 8)
    return dict(B=B, c=c, prob=prob, K=K)
# --- SEGCBM_BITIR ---


KAVRAM_AD = {'kenar': 'Kenar yakınlığı', 'merkez': 'Merkeze uzaklık', 'keskinlik': 'Sınır keskinliği',
             'heterojenlik': 'İç heterojenlik', 'nekroz': 'Nekroz (karanlık çekirdek)', 'kontrast': 'Kontrast oranı',
             'kompaktlik': 'Kompaktlık', 'cevre': 'Çevre parlaklığı'}
KAVRAM_ACIKLAMA = {
    'kenar': 'Tümörün kafa sınırına en yakın noktası; yüksek değer = kenara yakın (menenjiyom duradan çıkar).',
    'merkez': 'Tümörün kafa merkezine ortalama uzaklığı; düşük değer = orta hatta (hipofiz tümörü sellada).',
    'keskinlik': 'Maske sınırındaki görüntü gradyanı; yüksek değer = keskin sınır (glioma infiltratiftir).',
    'heterojenlik': 'Tümör içindeki parlaklığın standart sapması.',
    'nekroz': 'Tümörün beyin medyanından karanlık kısmının oranı (gliomada nekrotik çekirdek).',
    'kontrast': 'Tümör içi parlaklığın çevre halkasına oranı (kontrast tutulumu).',
    'kompaktlik': '4π·alan / çevre²; daireye yakınlık (modelin maskesinden güvenilirliği düşük).',
    'cevre': 'Tümör çevresindeki halkanın kafa ortalamasına göre parlaklığı (ödem vekili).'}


# =====================================================================
# 4) Yükleme (yalnızca ilk açılışta)
# =====================================================================
@st.cache_resource
def model_yukle():
    yol = hf_hub_download(repo_id=MODEL_REPO, filename='best.pt')
    sd = torch.load(yol, map_location='cpu')
    model = MGMTNet()
    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in sd.items()})
    model.eval()
    return model


@st.cache_resource
def segcbm_yukle():
    # Pickle (joblib) kullanmıyoruz: kütüphane sürümleri farklı olunca açılmıyor.
    # Bunun yerine defterdeki SegCBM sınıflandırıcısı, aynı eğitim verisi ve aynı ayarlarla burada yeniden eğitilir
    # (lbfgs deterministiktir; birim testi aynı olasılıkları verdiğini doğrular).
    try:
        z = np.load(hf_hub_download(repo_id=MODEL_REPO, filename='segcbm_egitim_verisi.npz'))
        C_tr, y_tr = z['C'], z['y']
        with open(hf_hub_download(repo_id=MODEL_REPO, filename='segcbm_ayar.json'), encoding='utf-8') as f:
            ayar = json.load(f)
        ana = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3),
                            LogisticRegression(C=0.5, class_weight='balanced', max_iter=5000)).fit(C_tr, y_tr)
        Bz = ana[1].transform(ana[0].transform(C_tr)); nb = Bz.shape[1] // C_tr.shape[1]
        ref = np.array([[(Bz[:, j * nb:(j + 1) * nb] @ ana[2].coef_[k, j * nb:(j + 1) * nb]).mean()
                         for j in range(C_tr.shape[1])] for k in range(3)])
        return {'ana': ana, 'katki_ref': ref, 'n_egitim': len(y_tr)}, ayar, None
    except Exception:
        return None, None, traceback.format_exc(limit=3)


@torch.no_grad()
def tahmin_et(model, x):
    out = model(torch.from_numpy(x)[None, None])
    prob = torch.softmax(out['cls'], 1)[0].numpy()
    mask = (torch.sigmoid(out['seg'])[0, 0].numpy() > 0.5).astype(np.uint8)
    return prob, mask


# =====================================================================
# 5) Görselleştirme yardımcıları
# =====================================================================
def hex_rgb(h):
    h = h.lstrip('#')
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float32) / 255


def bindirme(x, mask):
    g = np.stack([x] * 3, -1)
    g[mask == 1] = 0.55 * g[mask == 1] + 0.45 * hex_rgb(CYAN)
    g = (np.clip(g, 0, 1) * 255).astype(np.uint8)
    k, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(g, k, -1, tuple(int(v * 255) for v in hex_rgb(INDIGO)), 1)
    return g


def segcbm_gorseli(x, mask, B):
    g = (np.stack([np.clip(x, 0, 1)] * 3, -1) * 255).astype(np.uint8)
    R = (np.clip(cv2.dilate(mask.astype(np.float32), _RING_K) - mask, 0, 1) * B > 0).astype(np.uint8)
    for m, renk, kal in [(B, MAVI, 1), (R, CYAN, 1), (mask, INDIGO, 2)]:
        k, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(g, k, -1, tuple(int(v * 255) for v in hex_rgb(renk)), kal)
    return g


def genis(fn, nesne, **kw):
    # Streamlit sürümleri arasında genişlik parametresi değişti; ikisini de dene
    try:
        return fn(nesne, width='stretch', **kw)
    except TypeError:
        return fn(nesne, use_container_width=True, **kw)


def kart(baslik, deger, alt_metin='', renk=MAVI):
    st.markdown(f"<div class='kart' style='border-top:3px solid {renk}'><div class='kart-baslik'>{baslik}</div>"
                f"<div class='kart-deger'>{deger}</div><div class='dipnot'>{alt_metin}</div></div>",
                unsafe_allow_html=True)


def olasilik_cubuklari(prob, renk):
    h = ''
    for i, ad in enumerate(CLASS_NAMES):
        h += (f"<div class='satir'><span>{ad}</span><span>%{100 * prob[i]:.1f}</span></div>"
              f"<div class='cubuk-dis'><div class='cubuk-ic' style='width:{100 * prob[i]:.1f}%;background:{renk}'></div></div>")
    st.markdown(h, unsafe_allow_html=True)


# =====================================================================
# 6) Stil (akademik, beyaz zemin)
# =====================================================================
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600;700&family=Source+Serif+4:wght@600;700&display=swap');
html, body, [class*="css"], .stMarkdown {{ font-family: 'Source Sans 3', sans-serif; color: {METIN}; }}
h1, h2, h3, h4 {{ font-family: 'Source Serif 4', Georgia, serif !important; color: {METIN}; }}
.block-container {{ padding-top: 1.6rem; max-width: 1200px; }}
.baslik {{ background: linear-gradient(100deg, {INDIGO} 0%, {MAVI} 55%, {CYAN} 100%); color: #fff;
          padding: 1.5rem 1.9rem; border-radius: 12px; margin-bottom: 1.1rem; }}
.baslik h1 {{ color: #fff !important; margin: 0; font-size: 1.85rem; line-height: 1.25; }}
.baslik p {{ margin: .45rem 0 0 0; opacity: .93; font-size: 1.02rem; }}
.kart {{ border: 1px solid {CIZGI}; border-radius: 10px; padding: .9rem 1.1rem; background: #fff; height: 100%; }}
.kart-baslik {{ font-size: .76rem; text-transform: uppercase; letter-spacing: .07em; color: {SOLUK}; font-weight: 600; }}
.kart-deger {{ font-family: 'Source Serif 4', Georgia, serif; font-size: 1.55rem; color: {METIN}; margin-top: .15rem; }}
.dipnot {{ color: {SOLUK}; font-size: .86rem; }}
.satir {{ display: flex; justify-content: space-between; font-size: .93rem; margin-top: .45rem; }}
.cubuk-dis {{ background: #eaf0fb; border-radius: 6px; height: 9px; margin-top: .2rem; }}
.cubuk-ic {{ height: 9px; border-radius: 6px; }}
.kutu {{ border-left: 4px solid {MAVI}; background: {ZEMIN2}; padding: .8rem 1rem; border-radius: 6px; margin: .6rem 0; }}
.kutu.uyari {{ border-left-color: {INDIGO}; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .4rem; border-bottom: 1px solid {CIZGI}; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; font-size: 1rem; padding: .5rem 1rem; }}
.stTabs [aria-selected="true"] {{ color: {INDIGO} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {INDIGO}; }}
section[data-testid="stSidebar"] {{ background: {ZEMIN2}; border-right: 1px solid {CIZGI}; }}
table.akademik {{ border-collapse: collapse; width: 100%; font-size: .93rem; }}
table.akademik th {{ border-bottom: 2px solid {METIN}; text-align: left; padding: .35rem .5rem; }}
table.akademik td {{ border-bottom: 1px solid {CIZGI}; padding: .35rem .5rem; }}
table.akademik tr:last-child td {{ border-bottom: 2px solid {METIN}; }}
</style>""", unsafe_allow_html=True)


# =====================================================================
# 7) Başlık ve kenar çubuğu
# =====================================================================
st.markdown("<div class='baslik'><h1>Beyin Tümörü Sınıflandırma, Bölütleme ve Kavram Tabanlı Açıklama</h1>"
            "<p>MG-MTNet (maske kılavuzlu çok görevli ağ) ve SegCBM (segmentasyona dayalı kavram darboğazı modeli) · "
            "T1 ağırlıklı kontrastlı MRI kesitleri</p></div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### Giriş')
    yuklenen = st.file_uploader('MRI kesiti yükleyin (.mat, .png, .jpg)', type=['mat', 'png', 'jpg', 'jpeg'])
    ornekler = sorted(glob.glob('ornekler/*.png'))
    secim = st.selectbox('...ya da test kümesinden bir örnek seçin',
                         ['(seçilmedi)'] + [os.path.basename(p) for p in ornekler])
    st.markdown('---')
    st.markdown("<div class='dipnot'><b>Araştırma prototipidir.</b> Klinik tanı amacıyla kullanılamaz. "
                "Model yalnızca T1 kontrastlı MRI'da üç tümör türü üzerinde eğitilmiştir; tümörsüz görüntü "
                "görmemiştir.</div>", unsafe_allow_html=True)

with st.spinner('Modeller yükleniyor (ilk açılışta birkaç saniye sürebilir)...'):
    model = model_yukle()
    paket, ayar, segcbm_hata = segcbm_yukle()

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
    S = segcbm_calistir(x, mask, paket) if paket is not None else None

tab_tani, tab_seg, tab_cbm, tab_model = st.tabs(['Tanı', 'Segmentasyon', 'SegCBM açıklaması', 'Model hakkında'])


def giris_bekleniyor():
    st.info('Başlamak için soldaki panelden bir MRI kesiti yükleyin ya da test kümesinden bir örnek seçin.')


# =====================================================================
# 8) Sekme: Tanı
# =====================================================================
with tab_tani:
    if ham is None:
        giris_bekleniyor()
    else:
        c1, c2, c3 = st.columns([1.05, 1, 1])
        with c1:
            st.image(x, caption='Önişlenmiş giriş (256×256)', clamp=True, width=330)
        with c2:
            kart('MG-MTNet (ana model)', CLASS_NAMES[tahmin], f'Olasılık %{100 * prob[tahmin]:.1f}', MAVI)
            olasilik_cubuklari(prob, MAVI)
        with c3:
            if S is not None and S['prob'] is not None:
                ct = int(S['prob'].argmax())
                kart('SegCBM (açıklanabilir model)', CLASS_NAMES[ct], f'Olasılık %{100 * S["prob"][ct]:.1f}', INDIGO)
                olasilik_cubuklari(S['prob'], INDIGO)
            elif S is not None:
                kart('SegCBM (açıklanabilir model)', 'Karar yok', 'Maske boş olduğu için kavram hesaplanamadı', INDIGO)
            else:
                kart('SegCBM (açıklanabilir model)', 'Yüklenemedi', 'Dosyalar Hugging Face deposunda bulunamadı', INDIGO)

        st.markdown('#### İki modelin uyumu')
        uy = (ayar or {}).get('uyum_istatistikleri', {})
        ic = uy.get('Figshare iç ÇD', {}); br = uy.get('BraTS', {})
        d_u, d_f = ic.get('kk_dogruluk_uyumlu', 0.973), ic.get('kk_dogruluk_uyumsuz', 0.807)
        if S is not None and S['prob'] is not None:
            if int(S['prob'].argmax()) == tahmin:
                st.markdown(f"<div class='kutu'><b>İki model aynı tanıyı veriyor.</b> İç çapraz doğrulamada bu "
                            f"durumda ana modelin doğruluğu <b>%{100 * d_u:.1f}</b> idi.</div>", unsafe_allow_html=True)
            else:
                st.markdown(f"<div class='kutu uyari'><b>Dikkat: İki model farklı tanı veriyor.</b> İç çapraz "
                            f"doğrulamada böyle vakalarda ana modelin doğruluğu %{100 * d_u:.1f}'den "
                            f"<b>%{100 * d_f:.1f}</b>'e düştü; farklı merkezden gelen BraTS verisinde "
                            f"<b>%{100 * br.get('kk doğruluk (uyumsuz)', 0.141):.1f}</b>'e kadar indi. "
                            f"Bu vakanın uzman tarafından incelenmesi önerilir.</div>", unsafe_allow_html=True)
        st.markdown("<div class='dipnot'>Ana model daha doğrudur (iç ÇD makro F1 0,950); SegCBM ise kararını yalnızca "
                    "maskeden hesaplanan 8 ölçülebilir kavrama dayandırır ve dağılım kaymasına daha dayanıklıdır "
                    "(BraTS glioma duyarlılığı 0,43'e karşı 0,72).</div>", unsafe_allow_html=True)


# =====================================================================
# 9) Sekme: Segmentasyon
# =====================================================================
with tab_seg:
    if ham is None:
        giris_bekleniyor()
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(x, caption='Önişlenmiş giriş', clamp=True, width=320)
        with c2:
            st.image(bindirme(x, mask), caption='Tahmin edilen tümör bölgesi', width=320)
        with c3:
            if S is not None:
                st.image(segcbm_gorseli(x, mask, S['B']), width=320,
                         caption='SegCBM bölgeleri: mavi = kafa sınırı, camgöbeği = çevre halkası, mor = tümör')
        alan = 100 * mask.mean()
        m1, m2, m3 = st.columns(3)
        with m1:
            kart('Tümör alanı', f'%{alan:.2f}', 'görüntünün yüzdesi')
        with m2:
            if mask.sum() > 0:
                yy, xx = np.nonzero(mask)
                kart('Tümör merkezi', f'({int(xx.mean())}, {int(yy.mean())})', 'piksel (x, y), 256×256')
            else:
                kart('Tümör merkezi', '—', 'tümör bulunamadı')
        with m3:
            kart('Bölütleme başarımı (ÇD)', 'Dice 0,788', '233 hasta, 5 kat × 3 tohum')
        if mask.sum() == 0:
            st.info('Model bu kesitte tümör bölgesi bulamadı.')


# =====================================================================
# 10) Sekme: SegCBM açıklaması
# =====================================================================
with tab_cbm:
    st.markdown("<div class='kutu'><b>SegCBM nasıl karar verir?</b> MG-MTNet'in çizdiği maskeden 8 radyolojik "
                "vekil kavram <i>öğrenilen parametre olmadan</i> formüllerle hesaplanır. Sınıflandırıcı görüntüyü "
                "görmez; yalnızca bu 8 sayıyı görür. Bu nedenle her kararın nedeni aşağıdaki katkılardan "
                "okunabilir.</div>", unsafe_allow_html=True)
    if paket is None:
        st.warning(f'SegCBM dosyaları yüklenemedi: {segcbm_hata}')
    elif ham is None:
        giris_bekleniyor()
    elif S['prob'] is None:
        st.info('Model bu kesitte tümör çizmediği için kavramlar hesaplanamadı (SegCBM "karar yok" der).')
    else:
        ct = int(S['prob'].argmax())
        sinif = st.radio('Hangi sınıf için açıklama gösterilsin?', CLASS_NAMES, index=ct, horizontal=True)
        k = CLASS_NAMES.index(sinif)
        diger = [i for i in range(3) if i != k]
        rel = S['K'][k] - S['K'][diger].mean(0)        # bu sınıfı diğerlerine göre ne kadar destekliyor
        df = pd.DataFrame({'kavram': [KAVRAM_AD[a] for a in KAVRAMLAR], 'katki': rel})
        grafik = alt.Chart(df).mark_bar(cornerRadiusEnd=3, size=18).encode(
            x=alt.X('katki:Q', title=f'{sinif} lehine katkı (logit; tipik kesite göre)'),
            y=alt.Y('kavram:N', sort='-x', title=None),
            color=alt.condition(alt.datum.katki > 0, alt.value(MAVI), alt.value(CYAN)),
            tooltip=[alt.Tooltip('kavram:N', title='Kavram'), alt.Tooltip('katki:Q', title='Katkı', format='.2f')]
        ).properties(height=300)
        c1, c2 = st.columns([1.35, 1])
        with c1:
            st.markdown(f'##### Kavramların "{sinif}" kararına katkısı')
            genis(st.altair_chart, grafik)
            st.markdown("<div class='dipnot'>Mavi: bu sınıfı destekliyor · Camgöbeği: bu sınıfa karşı. "
                        "Katkılar toplamsal modelden tam olarak ayrıştırılır.</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('##### SegCBM tahmini')
            olasilik_cubuklari(S['prob'], INDIGO)
            st.image(segcbm_gorseli(x, mask, S['B']), width=300, caption='Kavramların hesaplandığı bölgeler')

        st.markdown(f'##### Kavram değerleri ve "{sinif}" için tipik aralık')
        yuz = ayar.get('yuzdelikler_10_50_90', {}).get(sinif, {})
        satirlar = ''
        for j, a in enumerate(KAVRAMLAR):
            p10, p50, p90 = yuz.get(a, [np.nan] * 3)
            v = S['c'][j]
            durum = 'tipik' if p10 <= v <= p90 else ('düşük' if v < p10 else 'yüksek')
            renk = METIN if durum == 'tipik' else INDIGO
            satirlar += (f"<tr><td><b>{KAVRAM_AD[a]}</b><br><span class='dipnot'>{KAVRAM_ACIKLAMA[a]}</span></td>"
                         f"<td>{v:.3f}</td><td>{p10:.3f} – {p90:.3f}</td>"
                         f"<td style='color:{renk};font-weight:600'>{durum}</td></tr>")
        st.markdown("<table class='akademik'><tr><th>Kavram</th><th>Değer</th><th>Tipik aralık (%10–%90)</th>"
                    f"<th>Durum</th></tr>{satirlar}</table>", unsafe_allow_html=True)
        st.markdown("<div class='dipnot' style='margin-top:.5rem'>Tipik aralık, eğitim kümesinde bu sınıfa ait "
                    "kesitlerin uzman maskelerinden hesaplanmıştır.</div>", unsafe_allow_html=True)


# =====================================================================
# 11) Sekme: Model hakkında
# =====================================================================
with tab_model:
    st.markdown('### Veri ve yöntem')
    st.markdown(
        '- **Veri:** Figshare beyin tümörü veri seti (Cheng ve ark.): 233 hasta, 3.064 T1 kontrastlı kesit '
        '(708 menenjiyom, 1.426 glioma, 930 hipofiz). Önişleme: %0,5–%99,5 yüzdelik kırpma, 0–1 ölçekleme, 256×256.\n'
        '- **MG-MTNet:** ResNet34 kodlayıcı + U-Net çözücü. Sınıflandırma başlığı, tahmin edilen maskenin içinden ve '
        'çevresindeki halkadan iki ölçekte havuzlanan özellikleri kullanır.\n'
        '- **SegCBM:** MG-MTNet\'in maskesinden 8 kavram parametresiz formüllerle hesaplanır; sınıflandırıcı '
        '(spline + lojistik regresyon) yalnızca bu kavramları görür. Kavram listesi ve 12 radyolojik hipotez, '
        'sonuçlar görülmeden önce tarih damgasıyla kaydedilmiştir.\n'
        '- **Değerlendirme:** Hasta düzeyinde tabakalı 5 katlı çapraz doğrulama (ÇD) × 3 tohum, hasta düzeyinde '
        'bootstrap %95 güven aralıkları; dış doğrulama yeniden eğitim olmadan.')

    st.markdown('### Başlıca sonuçlar')
    st.markdown("""<table class='akademik'>
<tr><th>Değerlendirme</th><th>Metrik</th><th>MG-MTNet</th><th>SegCBM</th></tr>
<tr><td>İç 5 katlı ÇD (233 hasta)</td><td>Makro F1</td><td>0,950</td><td>0,882</td></tr>
<tr><td>İç 5 katlı ÇD</td><td>Dice (bölütleme)</td><td>0,788</td><td>— (aynı maske)</td></tr>
<tr><td>Kilitli test (35 hasta, tek kullanım)</td><td>Makro F1</td><td>0,973</td><td>0,901</td></tr>
<tr><td>BRISC 2025 (142 görüntü, kopyalar çıkarıldı)</td><td>Doğruluk</td><td>0,784</td><td>0,788</td></tr>
<tr><td>BraTS (484 glioma hastası)</td><td>Glioma duyarlılığı</td><td>0,433</td><td><b>0,721</b></td></tr>
<tr><td>Tümör silme testi</td><td>Tümöre bağımlılık ρ</td><td>0,34</td><td>0,64</td></tr>
</table>""", unsafe_allow_html=True)
    st.markdown("<div class='dipnot' style='margin-top:.4rem'>Dış veri sonuçları 15 ÇD modelinin ortalamasıdır; "
                "BraTS'ta SegCBM 15 koşunun 15'inde daha iyi (işaret testi p = 0,0001).</div>",
                unsafe_allow_html=True)

    st.markdown('### Önemli bulgular')
    st.markdown(
        '- **Maske kılavuzu doğruluğu artırmıyor:** Kazanç çok görevli öğrenmeden geliyor; halka ve çok ölçek '
        'bileşenlerinin anlamlı katkısı yok.\n'
        '- **BRISC 2025\'teki tümörlü görüntülerin %94,6\'sı Figshare kopyası;** dış test yalnızca kopya olmayan '
        'görüntülerle yapıldı.\n'
        '- **Kara kutu model tümörü silince de %79 doğru:** Kararın önemli kısmı tümör dışındaki bağlamdan geliyor.\n'
        '- **SegCBM hataların %62\'si klinik belirsizlik:** Maske düzeltilse de değişmiyor (örneğin sella çevresi '
        'menenjiyomları hipofize benziyor).')

    st.markdown('### Sınırlılıklar')
    st.markdown(
        '- Tek merkezli eğitim verisi; yalnızca T1 kontrastlı, 2B kesitler.\n'
        '- Kavramlar radyolojik **vekillerdir**; radyolog tarafından doğrulanmamıştır. Kompaktlık modelin '
        'maskesinden güvenilir hesaplanamıyor.\n'
        '- Model tümörsüz görüntü görmediği için her görüntüde tümör arar.')

    with st.expander('Doğrulama: web kodu defterdeki sonuçları birebir üretiyor mu? (birim testi)'):
        st.markdown("<div class='dipnot'>Defterden dışa aktarılan 20 test kesitinde kafa maskesi, 8 kavram ve "
                    "SegCBM olasılıkları yeniden hesaplanır.</div>", unsafe_allow_html=True)
        if st.button('Testi çalıştır'):
            try:
                tv = np.load(hf_hub_download(repo_id=MODEL_REPO, filename='segcbm_test_vektorleri.npz'))
                n = len(tv['x']); ok_k = ok_c = ok_p = 0; fark_c = 0.0
                for i in range(n):
                    xi = tv['x'][i].astype(np.float32)
                    ok_k += int((kafa_maskesi(xi) == tv['kafa'][i]).all())
                    ci = kavramlar(xi, tv['m'][i], tv['kafa'][i])
                    fark_c = max(fark_c, float(np.abs(ci - tv['kavram'][i]).max()))
                    ok_c += int(np.allclose(ci, tv['kavram'][i], atol=1e-4))
                    ok_p += int(np.allclose(paket['ana'].predict_proba(ci[None])[0], tv['olasilik'][i], atol=1e-4))
                (st.success if ok_k == ok_c == ok_p == n else st.error)(
                    f'Kafa maskesi {ok_k}/{n} · kavramlar {ok_c}/{n} (en büyük fark {fark_c:.1e}) · '
                    f'SegCBM olasılıkları {ok_p}/{n}')
            except Exception as e:
                st.error(f'Test çalıştırılamadı: {e}')

    st.markdown("<div class='dipnot' style='margin-top:1rem'>Kaynak veri: Cheng J. Brain tumor dataset, figshare, "
                "doi:10.6084/m9.figshare.1512427. Araştırma prototipidir; klinik kullanım için değildir.</div>",
                unsafe_allow_html=True)
