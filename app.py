# Beyin tümörü – 10 model: sınıflandırma, bölütleme, SegCBM açıklaması ve güven denetimi (Streamlit demosu, sürüm 3)
import io
import os
import glob

import numpy as np
import pandas as pd
import cv2
import h5py
import torch
import torchvision
import altair as alt
import streamlit as st
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, SplineTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from huggingface_hub import hf_hub_download

st.set_page_config(page_title='Beyin Tümörü – 10 Model', layout='wide')
torch.set_num_threads(2)

CLASS_NAMES = ['Menenjiyom', 'Glioma', 'Hipofiz']
IMG = 256
MODEL_REPO = 'suad22/beyin-tumoru-mgmtnet'
KLASOR = 'web_v3'                     # Hugging Face deposundaki yeni dosyalar

CYAN, INDIGO, MAVI = '#19cee6', '#3119e6', '#1968e6'
METIN, SOLUK, CIZGI, ZEMIN2 = '#1b2240', '#5b6478', '#e3e8f4', '#f4f7fd'

# 10 model. tur: cls = yalnızca sınıflandırma, seg = yalnızca bölütleme, multi = ikisi birden,
# cbm = SegCBM (k = 0), cbm2 = SegCBM v2 (k = 8), guven = MG-MTNet + SegCBM v2 güven denetimi
MODELLER = [
    dict(ad='Temel CNN', tur='cls', ag='cnn', aciklama='ResNet34 kodlayıcı + sınıflandırma başı (ImageNet ön eğitimli).'),
    dict(ad='ConvNeXt-Tiny', tur='cls', ag='convnext', aciklama='Farklı mimari ailesinden güçlü temel model (ImageNet ön eğitimli).'),
    dict(ad='U-Net', tur='seg', ag='unet', aciklama='Yalnızca bölütleme: ResNet34 kodlayıcı + U-Net çözücü.'),
    dict(ad='Düz çok görevli', tur='multi', ag='flat', aciklama='Bölütleme ve sınıflandırma birlikte; maske kılavuzu yok.'),
    dict(ad='MG-MTNet', tur='multi', ag='mg', aciklama='Ana model: maske içi ve halka havuzlama, iki ölçek (s4, s3).'),
    dict(ad='MG-MTNet − halka', tur='multi', ag='mg_noring', aciklama='Ablasyon: tümör çevresi (halka) havuzlaması çıkarıldı.'),
    dict(ad='MG-MTNet − çok ölçek', tur='multi', ag='mg_noms', aciklama='Ablasyon: yalnızca s4 ölçeği.'),
    dict(ad='SegCBM', tur='cbm', ag='mg', aciklama='MG-MTNet maskesinden ölçülen 8 kavram → toplamsal sınıflandırıcı.'),
    dict(ad='SegCBM v2 (kavram + doku)', tur='cbm2', ag='mg', aciklama='8 kavram + tümöre kilitli doku kanalı (k = 8).'),
    dict(ad='MG-MTNet + SegCBM v2 güven denetimi', tur='guven', ag='mg', aciklama='İki model uyuşuyor mu ve kavramlar eğitim dağılımında mı?'),
]
AD = [m['ad'] for m in MODELLER]


# =====================================================================
# 1) Önişleme ve dosya okuma: eğitimdekiyle aynı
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
# 2) SegCBM kavramları (defterdeki hücre 27b / v2 ile aynı)
# =====================================================================
KAVRAMLAR = ['kenar', 'merkez', 'keskinlik', 'heterojenlik', 'nekroz', 'kontrast', 'kompaktlik', 'cevre']
EPS, RING_W, NEKROZ_T = 1e-6, 8, 0.05
_GY, _GX = np.mgrid[0:IMG, 0:IMG].astype(np.float32)
_RING_K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING_W + 1, 2 * RING_W + 1))
_K7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
_K_DOKU = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))     # maske ~7 piksel genişletilir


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




# =====================================================================
# 3) SegCBM v2 doku kanalı (defterdeki hücre 40 ile aynı)
# =====================================================================
def doku_kesit(x, m):
    d = cv2.dilate(m.astype(np.uint8), _K_DOKU)
    ys, xs = np.nonzero(d)
    if len(ys) == 0:
        return None
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    py, px = int(0.1 * (y1 - y0)) + 1, int(0.1 * (x1 - x0)) + 1
    y0, y1, x0, x1 = max(0, y0 - py), min(IMG, y1 + py), max(0, x0 - px), min(IMG, x1 + px)
    kes = (x.astype(np.float32) * d)[y0:y1, x0:x1]
    return cv2.resize(kes, (224, 224), interpolation=cv2.INTER_LINEAR)


def v2_kur(kd, D=8):
    kav = make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3))
    parcalar = [('kavram', kav, list(range(D)))]
    if kd > 0:
        parcalar.append(('doku', make_pipeline(PCA(n_components=kd, random_state=0), StandardScaler()),
                         list(range(D, D + 512))))
    return make_pipeline(ColumnTransformer(parcalar),
                         LogisticRegression(C=0.5, class_weight='balanced', max_iter=5000))


def katki_matrisi(clf, Xs):
    # Toplamsal model: logit_k = sabit_k + Σ_j kavram katkısı_kj (+ doku katkısı_k). Çıktı: (n, 3, 8 [+1])
    Z = clf[0].transform(Xs); W = clf[-1].coef_
    nb = clf[0].named_transformers_['kavram'][-1].n_features_out_ // len(KAVRAMLAR)
    K = [np.einsum('nb,kb->nk', Z[:, j * nb:(j + 1) * nb], W[:, j * nb:(j + 1) * nb]) for j in range(len(KAVRAMLAR))]
    if Z.shape[1] > nb * len(KAVRAMLAR):
        K.append(Z[:, nb * len(KAVRAMLAR):] @ W[:, nb * len(KAVRAMLAR):].T)
    return np.stack(K, -1)


def maha(c, mu, Si):
    d = c - mu
    return float(np.sqrt(max(d @ Si @ d, 0)))


# =====================================================================
# 4) Yükleme (dosyalar Hugging Face'ten bir kez indirilir)
# =====================================================================
def hf(dosya):
    return hf_hub_download(repo_id=MODEL_REPO, filename=f'{KLASOR}/{dosya}')


@st.cache_resource(max_entries=3, show_spinner=False)
def ag_yukle(ad):
    return torch.jit.load(hf(f'{ad}.pt'), map_location='cpu').eval()


@st.cache_resource(show_spinner=False)
def doku_agi():
    r = torchvision.models.resnet34(weights=torchvision.models.ResNet34_Weights.IMAGENET1K_V1)
    r.fc = torch.nn.Identity()
    return r.eval()


@st.cache_resource(show_spinner=False)
def segcbm_paketi():
    z = np.load(hf('segcbm_v2_egitim_verisi.npz'))
    egt = np.hstack([z['C'], z['F']]); y = z['y']; kd = int(z['k'])
    clf = {0: v2_kur(0).fit(egt, y), kd: v2_kur(kd).fit(egt, y)}
    ref = {k: katki_matrisi(c, egt).mean(0) for k, c in clf.items()}     # tipik eğitim kesitinin katkısı
    yuzde = {CLASS_NAMES[s]: np.percentile(z['C'][y == s], [10, 50, 90], axis=0) for s in range(3)}
    return dict(clf=clf, ref=ref, kd=kd, mu=z['mu'], Si=z['Si'], esik=float(z['esik'][0]), yuzde=yuzde, n=len(y))


@st.cache_data(show_spinner=False)
def tablo(dosya):
    return pd.read_csv(hf(dosya))


# =====================================================================
# 5) Tahmin
# =====================================================================
@torch.no_grad()
def ag_calistir(ad, x):
    out = ag_yukle(ad)(torch.from_numpy(x)[None, None])
    prob = torch.softmax(out['cls'], 1)[0].numpy() if 'cls' in out else None
    mask = (torch.sigmoid(out['seg'])[0, 0].numpy() > 0.5).astype(np.uint8) if 'seg' in out else None
    return prob, mask


@torch.no_grad()
def doku_ozellik(x, mask):
    kes = doku_kesit(x, mask)
    if kes is None:
        return None
    t = torch.from_numpy(kes)[None, None].repeat(1, 3, 1, 1)
    t = (t - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return doku_agi()(t)[0].numpy()


def calistir(m, x, P):
    """Seçilen modeli çalıştırır. Dönen sözlük: prob, mask, (SegCBM için) c, K, B, (güven için) uyum, alarm, uzaklik."""
    prob, mask = ag_calistir(m['ag'], x)
    S = dict(prob=prob, mask=mask, mg_prob=prob)
    if m['tur'] in ('cbm', 'cbm2', 'guven'):
        kd = 0 if m['tur'] == 'cbm' else P['kd']
        B = kafa_maskesi(x); c = kavramlar(x, mask, B)
        S.update(B=B, c=c, kd=kd, K=None, prob=None)
        f = doku_ozellik(x, mask) if kd > 0 else np.zeros(512, np.float32)
        if not np.isnan(c).any() and f is not None:
            satir = np.hstack([c, f])[None]
            S['prob'] = P['clf'][kd].predict_proba(satir)[0]
            S['K'] = katki_matrisi(P['clf'][kd], satir)[0] - P['ref'][kd]
        if m['tur'] == 'guven':
            S['uzaklik'] = maha(c, P['mu'], P['Si']) if not np.isnan(c).any() else np.nan
            S['alarm'] = bool(np.isnan(S['uzaklik']) or S['uzaklik'] > P['esik'])
            S['uyum'] = S['prob'] is not None and int(S['prob'].argmax()) == int(S['mg_prob'].argmax())
    return S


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




KAVRAM_AD = {'kenar': 'Kenar yakınlığı', 'merkez': 'Merkeze uzaklık', 'keskinlik': 'Sınır keskinliği',
             'heterojenlik': 'İç heterojenlik', 'nekroz': 'Nekroz (karanlık çekirdek)', 'kontrast': 'Kontrast oranı',
             'kompaktlik': 'Kompaktlık', 'cevre': 'Çevre parlaklığı'}
KAVRAM_ACIKLAMA = {
    'kenar': 'Tümörün kafa sınırına en yakın noktası; yüksek değer = kenara yakın.',
    'merkez': 'Tümörün kafa merkezine ortalama uzaklığı; düşük değer = orta hatta.',
    'keskinlik': 'Maske sınırındaki görüntü gradyanı; yüksek değer = keskin sınır.',
    'heterojenlik': 'Tümör içindeki parlaklığın standart sapması.',
    'nekroz': 'Tümörün beyin medyanından karanlık kısmının oranı.',
    'kontrast': 'Tümör içi parlaklığın çevre halkasına oranı.',
    'kompaktlik': '4π·alan / çevre²; daireye yakınlık (modelin maskesinden güvenilirliği düşük).',
    'cevre': 'Tümör çevresindeki halkanın kafa ortalamasına göre parlaklığı.'}


# =====================================================================
# 7) Başlık ve kenar çubuğu
# =====================================================================
st.markdown("<div class='baslik'><h1>Beyin Tümörü Sınıflandırma, Bölütleme ve Kavram Tabanlı Açıklama</h1>"
            "<p>10 model: kara kutu modeller, ablasyonlar, SegCBM, SegCBM v2 ve güven denetimi · "
            "T1 ağırlıklı kontrastlı MRI kesitleri</p></div>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### Giriş')
    yuklenen = st.file_uploader('MRI kesiti yükleyin (.mat, .png, .jpg)', type=['mat', 'png', 'jpg', 'jpeg'])
    ornekler = sorted(glob.glob('ornekler/*.png'))
    secim = st.selectbox('...ya da test kümesinden bir örnek seçin',
                         ['(seçilmedi)'] + [os.path.basename(p) for p in ornekler])
    st.markdown('### Model')
    model_adi = st.selectbox('Kullanılacak model', AD, index=AD.index('MG-MTNet'))
    M = MODELLER[AD.index(model_adi)]
    st.markdown(f"<div class='dipnot'>{M['aciklama']}</div>", unsafe_allow_html=True)
    st.markdown('---')
    st.markdown("<div class='dipnot'><b>Araştırma prototipidir.</b> Klinik tanı amacıyla kullanılamaz. "
                "Modeller yalnızca T1 kontrastlı MRI'da üç tümör türü üzerinde eğitilmiştir; tümörsüz görüntü "
                "görmemiştir. Bütün modeller özgün hasta bazlı bölmede eğitilmiş son modellerdir (tohum 0).</div>",
                unsafe_allow_html=True)

ham = None
if yuklenen is not None:
    try:
        ham = dosya_oku(yuklenen)
    except Exception as e:
        st.error(f'Dosya okunamadı: {e}')
        st.stop()
elif secim != '(seçilmedi)':
    ham = cv2.imread(os.path.join('ornekler', secim), cv2.IMREAD_GRAYSCALE).astype(np.float32)

P, hata = None, None
try:
    with st.spinner('Modeller hazırlanıyor (ilk açılışta biraz sürebilir)...'):
        P = segcbm_paketi()
        if ham is not None:
            x = on_isle(ham)
            S = calistir(M, x, P)
except Exception as e:
    hata = e

if hata is not None:
    st.error(f'Model dosyaları yüklenemedi: {hata}')
    st.stop()

tab_tani, tab_seg, tab_cbm, tab_tum, tab_model = st.tabs(
    ['Tanı', 'Segmentasyon', 'Kavram açıklaması', 'Tüm modeller', 'Model hakkında'])


def giris_bekleniyor():
    st.info('Başlamak için soldaki panelden bir MRI kesiti yükleyin ya da test kümesinden bir örnek seçin.')


def gorulen_maske(S):
    return S['mask'] if S.get('mask') is not None else None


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
        if M['tur'] == 'seg':
            with c2:
                kart(M['ad'], 'Sınıflandırma yok', 'Bu model yalnızca bölütleme yapar; sonuç Segmentasyon sekmesinde.', MAVI)
        elif M['tur'] in ('cls', 'multi'):
            t = int(S['prob'].argmax())
            with c2:
                kart(M['ad'], CLASS_NAMES[t], f'Olasılık %{100 * S["prob"][t]:.1f}', MAVI)
                olasilik_cubuklari(S['prob'], MAVI)
        else:
            with c2:
                t = int(S['mg_prob'].argmax())
                kart('MG-MTNet (maskeyi üreten model)', CLASS_NAMES[t], f'Olasılık %{100 * S["mg_prob"][t]:.1f}', MAVI)
                olasilik_cubuklari(S['mg_prob'], MAVI)
            with c3:
                ad = 'SegCBM' if S['kd'] == 0 else 'SegCBM v2'
                if S['prob'] is not None:
                    ct = int(S['prob'].argmax())
                    kart(ad, CLASS_NAMES[ct], f'Olasılık %{100 * S["prob"][ct]:.1f}', INDIGO)
                    olasilik_cubuklari(S['prob'], INDIGO)
                else:
                    kart(ad, 'Karar yok', 'Maske boş olduğu için kavram hesaplanamadı', INDIGO)
            if M['tur'] == 'guven':
                st.markdown('#### Güven denetimi')
                neden = []
                if not S['uyum']:
                    neden.append('SegCBM v2 ile MG-MTNet farklı tanı veriyor')
                if S['alarm']:
                    neden.append(f"kavramlar eğitim dağılımından uzak (Mahalanobis {S['uzaklik']:.2f} > eşik {P['esik']:.2f})")
                if not neden:
                    st.markdown(f"<div class='kutu'><b>Güvenli karar: {CLASS_NAMES[int(S['mg_prob'].argmax())]}.</b> "
                                f"İki model aynı tanıyı veriyor ve kavramlar eğitim dağılımı içinde "
                                f"(Mahalanobis {S['uzaklik']:.2f} ≤ eşik {P['esik']:.2f}).</div>", unsafe_allow_html=True)
                else:
                    st.markdown("<div class='kutu uyari'><b>Uyarı: bu karar güvenli sayılmaz.</b> Neden: "
                                + '; '.join(neden) + '. Vakanın uzman tarafından incelenmesi önerilir.</div>',
                                unsafe_allow_html=True)
                st.markdown("<div class='dipnot'>Eşik, iç doğrulama kesitlerindeki uzaklıkların 95. yüzdeliğidir. "
                            "Denetimin iç ve dış verideki başarısı Model hakkında sekmesindedir; BraTS menenjiyom "
                            "verisinde işe yaramadığı da orada raporlanmıştır.</div>", unsafe_allow_html=True)


# =====================================================================
# 9) Sekme: Segmentasyon
# =====================================================================
with tab_seg:
    if ham is None:
        giris_bekleniyor()
    elif gorulen_maske(S) is None:
        st.info(f"{M['ad']} yalnızca sınıflandırma yapar; tümör maskesi üretmez. Bölütleme için U-Net, düz çok görevli "
                "model ya da MG-MTNet seçin.")
    else:
        mask = S['mask']
        kaynak = M['ad'] if M['tur'] in ('seg', 'multi') else 'MG-MTNet'
        c1, c2, c3 = st.columns(3)
        with c1:
            st.image(x, caption='Önişlenmiş giriş', clamp=True, width=320)
        with c2:
            st.image(bindirme(x, mask), caption=f'Tahmin edilen tümör bölgesi ({kaynak})', width=320)
        with c3:
            if 'B' in S:
                st.image(segcbm_gorseli(x, mask, S['B']), width=320,
                         caption='SegCBM bölgeleri: mavi = kafa sınırı, camgöbeği = çevre halkası, mor = tümör')
        m1, m2 = st.columns(2)
        with m1:
            kart('Tümör alanı', f'%{100 * mask.mean():.2f}', 'görüntünün yüzdesi')
        with m2:
            if mask.sum() > 0:
                yy, xx = np.nonzero(mask)
                kart('Tümör merkezi', f'({int(xx.mean())}, {int(yy.mean())})', 'piksel (x, y), 256×256')
            else:
                kart('Tümör merkezi', '—', 'tümör bulunamadı')
        if mask.sum() == 0:
            st.info('Model bu kesitte tümör bölgesi bulamadı.')


# =====================================================================
# 10) Sekme: Kavram açıklaması (SegCBM, SegCBM v2, güven denetimi)
# =====================================================================
with tab_cbm:
    st.markdown("<div class='kutu'><b>SegCBM nasıl karar verir?</b> MG-MTNet'in çizdiği maskeden 8 kavram "
                "<i>öğrenilen parametre olmadan</i> formüllerle hesaplanır. SegCBM'in sınıflandırıcısı yalnızca bu 8 "
                "sayıyı görür; SegCBM v2 buna tümöre kilitli kesitten çıkarılan 8 boyutlu bir doku özelliği ekler. "
                "Model toplamsal olduğu için her kavramın karara katkısı ayrı ayrı okunabilir.</div>",
                unsafe_allow_html=True)
    if ham is None:
        giris_bekleniyor()
    elif M['tur'] not in ('cbm', 'cbm2', 'guven'):
        st.info(f"{M['ad']} bir kara kutu modeldir; kararının kavram düzeyinde açıklaması yoktur. "
                "Açıklama için soldan SegCBM, SegCBM v2 ya da güven denetimini seçin.")
    elif S['prob'] is None:
        st.info('Model bu kesitte tümör çizmediği için kavramlar hesaplanamadı (SegCBM "karar yok" der).')
    else:
        ct = int(S['prob'].argmax())
        sinif = st.radio('Hangi sınıf için açıklama gösterilsin?', CLASS_NAMES, index=ct, horizontal=True)
        k = CLASS_NAMES.index(sinif); diger = [i for i in range(3) if i != k]
        rel = S['K'][k] - S['K'][diger].mean(0)            # bu sınıfı diğerlerine göre ne kadar destekliyor
        adlar = [KAVRAM_AD[a] for a in KAVRAMLAR] + (['Doku (8 boyut)'] if len(rel) > len(KAVRAMLAR) else [])
        df = pd.DataFrame({'kavram': adlar, 'katki': rel})
        grafik = alt.Chart(df).mark_bar(cornerRadiusEnd=3, size=18).encode(
            x=alt.X('katki:Q', title=f'{sinif} lehine katkı (logit; tipik kesite göre)'),
            y=alt.Y('kavram:N', sort='-x', title=None),
            color=alt.condition(alt.datum.katki > 0, alt.value(MAVI), alt.value(CYAN)),
            tooltip=[alt.Tooltip('kavram:N', title='Kavram'), alt.Tooltip('katki:Q', title='Katkı', format='.2f')]
        ).properties(height=320)
        c1, c2 = st.columns([1.35, 1])
        with c1:
            st.markdown(f'##### "{sinif}" kararına katkılar ({"SegCBM" if S["kd"] == 0 else "SegCBM v2"})')
            genis(st.altair_chart, grafik)
            st.markdown("<div class='dipnot'>Mavi: bu sınıfı destekliyor · Camgöbeği: bu sınıfa karşı. "
                        "Katkılar toplamsal modelden tam olarak ayrıştırılır.</div>", unsafe_allow_html=True)
        with c2:
            st.markdown('##### Tahmin')
            olasilik_cubuklari(S['prob'], INDIGO)
            st.image(segcbm_gorseli(x, S['mask'], S['B']), width=300, caption='Kavramların hesaplandığı bölgeler')
        st.markdown(f'##### Kavram değerleri ve "{sinif}" için tipik aralık')
        p10, _, p90 = P['yuzde'][sinif]
        satirlar = ''
        for j, a in enumerate(KAVRAMLAR):
            v = S['c'][j]
            durum = 'tipik' if p10[j] <= v <= p90[j] else ('düşük' if v < p10[j] else 'yüksek')
            renk = METIN if durum == 'tipik' else INDIGO
            satirlar += (f"<tr><td><b>{KAVRAM_AD[a]}</b><br><span class='dipnot'>{KAVRAM_ACIKLAMA[a]}</span></td>"
                         f"<td>{v:.3f}</td><td>{p10[j]:.3f} – {p90[j]:.3f}</td>"
                         f"<td style='color:{renk};font-weight:600'>{durum}</td></tr>")
        st.markdown("<table class='akademik'><tr><th>Kavram</th><th>Değer</th><th>Tipik aralık (%10–%90)</th>"
                    f"<th>Durum</th></tr>{satirlar}</table>", unsafe_allow_html=True)
        st.markdown(f"<div class='dipnot' style='margin-top:.5rem'>Tipik aralık, eğitim kümesinde ({P['n']} kesit) bu "
                    "sınıfa ait kesitlerin uzman maskelerinden hesaplanmıştır.</div>", unsafe_allow_html=True)


# =====================================================================
# 11) Sekme: Tüm modeller (aynı kesitte 10 modelin karşılaştırması)
# =====================================================================
with tab_tum:
    if ham is None:
        giris_bekleniyor()
    else:
        st.markdown("<div class='dipnot'>Bu kesit 10 modelin hepsinde çalıştırılır. İlk çalıştırmada model dosyaları "
                    "indirildiği için birkaç dakika sürebilir.</div>", unsafe_allow_html=True)
        if st.button('10 modeli bu kesitte çalıştır'):
            satir = []
            ilerleme = st.progress(0.0)
            for i, m in enumerate(MODELLER):
                try:
                    R = calistir(m, x, P)
                    if R['prob'] is None:
                        tani, olas = ('—' if m['tur'] == 'seg' else 'Karar yok'), np.nan
                    else:
                        tani, olas = CLASS_NAMES[int(R['prob'].argmax())], float(R['prob'].max())
                    if m['tur'] == 'guven' and R['prob'] is not None:
                        tani = f"{CLASS_NAMES[int(R['mg_prob'].argmax())]} ({'güvenli' if R['uyum'] and not R['alarm'] else 'uyarı'})"
                        olas = float(R['mg_prob'].max())
                    alan = 100 * R['mask'].mean() if R.get('mask') is not None else np.nan
                    satir.append({'Model': m['ad'], 'Tanı': tani, 'Olasılık': olas, 'Tümör alanı (%)': alan})
                except Exception as e:
                    satir.append({'Model': m['ad'], 'Tanı': f'hata: {e}', 'Olasılık': np.nan, 'Tümör alanı (%)': np.nan})
                ilerleme.progress((i + 1) / len(MODELLER))
            genis(st.dataframe, pd.DataFrame(satir).round(3), hide_index=True)


# =====================================================================
# 12) Sekme: Model hakkında (sayılar defterin kaydettiği tablolardan okunur)
# =====================================================================
def tablo_goster(baslik, dosya, aciklama=''):
    st.markdown(f'##### {baslik}')
    try:
        genis(st.dataframe, tablo(dosya), hide_index=True)
    except Exception as e:
        st.warning(f'{dosya} okunamadı: {e}')
    if aciklama:
        st.markdown(f"<div class='dipnot'>{aciklama}</div>", unsafe_allow_html=True)


with tab_model:
    st.markdown('### Veri ve yöntem')
    st.markdown(
        '- **Veri:** Figshare beyin tümörü veri seti (Cheng): 233 hasta, 3064 T1 kontrastlı kesit '
        '(708 menenjiyom, 1426 glioma, 930 hipofiz). Önişleme: %0,5–%99,5 yüzdelik kırpma, 0–1 ölçekleme, 256×256.\n'
        '- **Değerlendirme:** Hasta bazında katmanlı 5 katlı çapraz doğrulama (ÇD) × 3 tohum. Dış testler yeniden '
        'eğitim yapılmadan: BRISC (kopyasız alt küme), BraTS glioma ve önceden kayıtlı BraTS menenjiyom testi.\n'
        '- **Bu sayfadaki modeller:** Özgün hasta bazlı bölmede eğitilmiş son modeller (tohum 0).')
    tablo_goster('İç ÇD: sınıflandırma ve bölütleme (233 hasta, 3 tohum)', 'cv_ana.csv')
    tablo_goster('İç ÇD: ConvNeXt-Tiny ve karşılaştırma', 'convnext_cd.csv')
    tablo_goster('BraTS menenjiyom + BraTS glioma bağımsız testi (önceden kayıtlı, tek seferlik)', 'men_iki_sinif.csv',
                 'Dengeli doğruluk = (glioma duyarlılığı + menenjiyom duyarlılığı) / 2; "hipofiz" tahmini hata sayılır.')
    tablo_goster('SegCBM v2: doku kanalının boyutu (k)', 'v2_k_taramasi.csv', 'k = 8, önceden kaydedilen kurala göre seçildi.')
    tablo_goster('Güven denetimi: iç ve dış veri', 'guven_denetimi.csv')
    tablo_goster('Kalibrasyon (iç ÇD)', 'kalibrasyon.csv')

    st.markdown('### Önemli bulgular')
    st.markdown(
        '- **Maske kılavuzu doğruluğu artırmıyor:** Kazanç çok görevli öğrenmeden geliyor.\n'
        '- **BRISC\'teki tümörlü görüntülerin %94,6\'sı Figshare kopyası;** dış test yalnızca kopyasız görüntülerle yapıldı.\n'
        '- **Kısayol öğrenme:** Tümör silindiğinde de modeller %79–81 doğru; kararın önemli kısmı tümör dışındaki bağlamdan geliyor.\n'
        '- **SegCBM\'in BraTS gliomalarındaki kazancı büyük ölçüde bir yer değiştirme:** Bağımsız menenjiyom testinde '
        'SegCBM MG-MTNet\'ten anlamlı olarak daha iyi değildi ve menenjiyomları daha sık glioma sandı. Bu yüzden '
        'SegCBM\'in dağılım kaymasına dayanıklı olduğu iddiasını geri çektik; asıl katkısı kararın gerekçesini '
        'görünür kılması ve iyi kalibre olması.')
    st.markdown('### Sınırlılıklar')
    st.markdown(
        '- Tek veri setinde eğitim; yalnızca T1 kontrastlı, 2B kesitler.\n'
        '- Kavramlar radyolojik **vekillerdir**; radyolog tarafından doğrulanmamıştır.\n'
        '- Modeller tümörsüz görüntü görmediği için her görüntüde tümör arar.')

    with st.expander('Doğrulama: web\'deki SegCBM sınıflandırıcıları defterdekiyle aynı mı? (birim testi)'):
        st.markdown("<div class='dipnot'>Defterde aynı veri ve ayarlarla hesaplanan 50 kontrol olasılığı burada "
                    "yeniden hesaplanır.</div>", unsafe_allow_html=True)
        if st.button('Testi çalıştır'):
            try:
                kz = np.load(hf('segcbm_v2_kontrol.npz'))
                for kd in [0, P['kd']]:
                    fark = float(np.abs(P['clf'][kd].predict_proba(kz['X']) - kz[f'p{kd}']).max())
                    (st.success if fark < 1e-4 else st.error)(f'k = {kd}: en büyük olasılık farkı {fark:.1e}')
            except Exception as e:
                st.error(f'Test çalıştırılamadı: {e}')

    st.markdown("<div class='dipnot' style='margin-top:1rem'>Kaynak veri: Cheng J. Brain tumor dataset, figshare, "
                "doi:10.6084/m9.figshare.1512427. Araştırma prototipidir; klinik kullanım için değildir.</div>",
                unsafe_allow_html=True)
