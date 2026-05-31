import json, re, string
from pathlib import Path
import numpy as np
import joblib
from underthesea import word_tokenize as _wt
import plotly.express as px
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
META = json.loads((MODELS / 'hybrid_meta.json').read_text(encoding='utf-8'))
LABEL_NAMES = {int(k): v for k, v in META['label_names'].items()}
NUM_CLASSES = len(LABEL_NAMES)
COMPONENTS = META['components']
WEIGHTS = np.array(META['weights'])

# preprocess
_PUNCT = string.punctuation + '“”‘’–—…•·«»\u200b'
_URL_RE = re.compile(r'http\S+|www\.\S+')
_DIGIT_RE = re.compile(r'\d+')
_SPACE_RE = re.compile(r'\s+')
_EMOJI_RE = re.compile('[\U0001F300-\U0001F9FF\U0001FA00-\U0001FAFF\u2600-\u27BF]+')
_VN_STOP = set(['và','là','của','có','được','trong','cho','khi','thì','đã','đang','sẽ','cũng','này','đó','kia','để','như','với','mà','một','các','những','rất','quá','lắm'])

def preprocess(text: str) -> str:
    t = str(text).lower()
    t = _URL_RE.sub(' ', t); t = _EMOJI_RE.sub(' ', t); t = _DIGIT_RE.sub(' ', t)
    t = t.translate(str.maketrans('', '', _PUNCT))
    t = _SPACE_RE.sub(' ', t).strip()
    t = _wt(t, format='text')
    return ' '.join(w for w in t.split() if w not in _VN_STOP)

# Load SVM pipeline
# Load available pipelines (SVM, Logistic, Naive Bayes if present)
MODELS_MAP = {}
for p in MODELS.glob('*.pkl'):
    key = p.stem
    try:
        MODELS_MAP[key] = joblib.load(p)
    except Exception:
        continue

# Convenience references for SVM (if present)
svm_pipe = MODELS_MAP.get('svm_pipeline') or MODELS_MAP.get('SVM_TF-IDF') or MODELS_MAP.get('SVM_TF_IDF')
_svm_vec = None
_svm_coefs = None
_svm_features = np.array([])
if svm_pipe is not None:
    _svm_vec = svm_pipe.named_steps.get('tfidf', svm_pipe.named_steps.get('vec'))
    _svm_clf = svm_pipe.named_steps.get('clf')
    if _svm_clf is not None:
        if hasattr(_svm_clf, 'calibrated_classifiers_'):
            _svm_coefs = np.mean([cc.estimator.coef_ for cc in _svm_clf.calibrated_classifiers_], axis=0)
        else:
            _svm_coefs = getattr(_svm_clf, 'coef_', None)
    try:
        _svm_features = np.array(_svm_vec.get_feature_names_out()) if _svm_vec is not None else np.array([])
    except Exception:
        _svm_features = np.array([])

# explain
def explain_svm(text_clean: str, target_class: int, top_k: int = 5):
    X = _svm_vec.transform([text_clean])
    nz = X.nonzero()[1]
    if len(nz) == 0:
        return [], []
    coefs = _svm_coefs[target_class]
    contrib = [(_svm_features[i], float(coefs[i] * X[0, i])) for i in nz]
    pos = sorted([c for c in contrib if c[1] > 0], key=lambda x: -x[1])[:top_k]
    neg = sorted([c for c in contrib if c[1] < 0], key=lambda x: x[1])[:top_k]
    return pos, neg

def highlight_sentence(text_clean: str, target_class: int) -> str:
    X = _svm_vec.transform([text_clean])
    nz = X.nonzero()[1]
    contrib_map = {_svm_features[i]: float(_svm_coefs[target_class, i] * X[0, i]) for i in nz}
    max_abs = max((abs(v) for v in contrib_map.values()), default=1.0) or 1.0
    spans = []
    for w in text_clean.split():
        c = contrib_map.get(w, 0.0)
        if c > 0:
            spans.append(f'<span style="background:rgba(46,204,113,0.35);padding:2px 5px;margin:2px;border-radius:4px" title="+{c:.3f}">{w}</span>')
        elif c < 0:
            spans.append(f'<span style="background:rgba(231,76,60,0.35);padding:2px 5px;margin:2px;border-radius:4px" title="{c:.3f}">{w}</span>')
        else:
            spans.append(f'<span style="padding:2px 5px;margin:2px">{w}</span>')
    return ('<div style="line-height:2.2;font-size:16px">' + ' '.join(spans) + '</div>')

# analyze (SVM-only or hybrid if others exist)
def analyze(text: str):
    if not text or not text.strip():
        return ('Vui lòng nhập câu.', {}, {}, '', None)
    clean = preprocess(text)
    probs_list = []
    # gather per-model probabilities (for comparison)
    per_model_probs = {}
    for disp_name in ORDERED_MODEL_NAMES:
        pipe = SELECTED_PIPELINES.get(disp_name)
        if pipe is None:
            continue
        try:
            if hasattr(pipe, 'predict_proba'):
                per_model_probs[disp_name] = pipe.predict_proba([clean])[0]
        except Exception:
            continue

    # fallback: if no per-model probs, try svm_pipe
    if not per_model_probs and svm_pipe is not None:
        try:
            per_model_probs['svm_pipeline'] = svm_pipe.predict_proba([clean])[0]
        except Exception:
            pass

    probs_list = list(per_model_probs.values())
    if len(probs_list) == 0:
        return ('No models available to predict.', {}, {}, '', None, None)

    stacked = np.stack(probs_list, axis=0)
    final = (stacked * WEIGHTS[:len(probs_list), None]).sum(axis=0)
    final = final / final.sum()
    label = int(final.argmax())
    final_dict = {LABEL_NAMES[i]: float(final[i]) for i in range(NUM_CLASSES)}
    per_comp = {n: {LABEL_NAMES[i]: round(float(p[i]), 4) for i in range(NUM_CLASSES)} for n, p in zip(COMPONENTS, probs_list)}
    label_text = f'{LABEL_NAMES[label]} ({final[label]*100:.1f}%)'
    pos, neg = explain_svm(clean, label, top_k=5)
    explain_html = f'<p><b>Câu đã tiền xử lý:</b> <code>{clean}</code></p>' + highlight_sentence(clean, label)
    import pandas as _pd
    rows = []
    for w, s in pos:
        rows.append([w, f'+{s:.3f}', 'Ủng hộ'])
    for w, s in neg:
        rows.append([w, f'{s:.3f}', 'Phản đối'])
    if not rows:
        rows = [['(không có token đủ mạnh)', '0.000', '-']]
    top_df = _pd.DataFrame(rows, columns=['Token', 'Đóng góp', 'Hướng'])
    return label_text, final_dict, per_comp, explain_html, top_df, per_model_probs

def make_probability_comparison_figure(per_model_probs: dict):
    # per_model_probs: {model_key: array(probabilities)}
    if not per_model_probs:
        return None
    df = pd.DataFrame(per_model_probs)
    # rows are classes indexed 0..; map to label names
    df['label'] = [LABEL_NAMES.get(i, str(i)) for i in range(df.shape[0])]
    df = df.reset_index(drop=True).melt(id_vars=['label'], var_name='model', value_name='prob')
    fig = px.bar(df, x='label', y='prob', color='model', barmode='group', title='Per-model predicted probabilities')
    return fig

def make_performance_figures(df_results: pd.DataFrame):
    figs = {}
    if df_results is None:
        return figs
    df = df_results.copy()
    # Normalize model names --> base (e.g., 'SVM', 'Logistic Regression', 'Naive Bayes')
    df['base_model'] = df['model'].str.replace('\\(.*\\)', '', regex=True).str.strip()
    # Best dev f1 per base model
    try:
        best_dev = df.groupby('base_model')['f1_dev'].max().dropna().reset_index()
        figs['dev_f1'] = px.bar(best_dev, x='base_model', y='f1_dev', title='Best dev F1 per model')
    except Exception:
        figs['dev_f1'] = None
    # Test accuracy rows
    try:
        test_acc = df.dropna(subset=['accuracy'])[['base_model', 'accuracy']].drop_duplicates()
        if not test_acc.empty:
            figs['test_acc'] = px.bar(test_acc, x='base_model', y='accuracy', title='Test accuracy per model')
        else:
            figs['test_acc'] = None
    except Exception:
        figs['test_acc'] = None
    # Hyperparameter curves (f1_dev vs C) for variants with numeric C
    try:
        df_hp = df.copy()
        df_hp['C_num'] = pd.to_numeric(df_hp['C'], errors='coerce')
        if df_hp['C_num'].notna().any():
            figs['hp'] = px.line(df_hp.dropna(subset=['C_num']), x='C_num', y='f1_dev', color='model', markers=True, title='F1_dev vs C (hyperparam)')
            figs['hp'].update_xaxes(type='log')
        else:
            figs['hp'] = None
    except Exception:
        figs['hp'] = None
    return figs

# Gradio UI
import gradio as gr
import pandas as pd
import socket
import os
EXAMPLES = [
    'Sản phẩm rất tốt, giao hàng nhanh',
    'Hàng kém chất lượng, không như mô tả',
    'Bài giảng buồn ngủ, nội dung lặp lại nhiều',
]
# Load ML baseline results (prefer extended CSV)
RESULTS = ROOT / 'results'
df_results = None
for fname in ('ml_baseline_extended.csv', 'ml_baseline.csv'):
    fp = RESULTS / fname
    if fp.exists():
        try:
            df_results = pd.read_csv(fp)
            break
        except Exception:
            df_results = None
            break

# Derive ordered model names from results (if available) and match to pipelines
ORDERED_MODEL_NAMES = []
SELECTED_PIPELINES = {}
if df_results is not None:
    ORDERED_MODEL_NAMES = list(dict.fromkeys(df_results['model'].astype(str).tolist()))

def _norm(s: str) -> str:
    return re.sub(r'[^0-9a-z]', '', s.lower())

if ORDERED_MODEL_NAMES:
    norm_to_key = { _norm(k): k for k in MODELS_MAP.keys() }
    for disp in ORDERED_MODEL_NAMES:
        n = _norm(disp)
        if n in norm_to_key:
            SELECTED_PIPELINES[disp] = MODELS_MAP[norm_to_key[n]]
            continue
        found = None
        for k in MODELS_MAP.keys():
            if _norm(k) in n or n in _norm(k):
                found = k; break
        if found:
            SELECTED_PIPELINES[disp] = MODELS_MAP[found]
        else:
            if 'svm' in n and ('svm_pipeline' in MODELS_MAP):
                SELECTED_PIPELINES[disp] = MODELS_MAP['svm_pipeline']

if not ORDERED_MODEL_NAMES:
    ORDERED_MODEL_NAMES = list(MODELS_MAP.keys())
    for k in ORDERED_MODEL_NAMES:
        SELECTED_PIPELINES[k] = MODELS_MAP.get(k)

with gr.Blocks(title='Vietnamese Sentiment — Models Comparison') as demo:
    gr.Markdown('# Phân tích cảm xúc — Models Comparison (ML Baseline)')
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Textbox(label='Nhập một câu tiếng Việt', lines=3, placeholder='Ví dụ: Sản phẩm rất tốt, giao hàng nhanh')
            btn = gr.Button('Phân tích', variant='primary')
            out_label = gr.Textbox(label='Kết quả cuối', interactive=False)
            out_final = gr.Label(label='Xác suất (SVM)', num_top_classes=3)
        with gr.Column(scale=1):
            out_html = gr.HTML(label='Highlight từ')
            out_top = gr.Dataframe(headers=['Token','Đóng góp','Hướng'], label='Top từ', interactive=False)
            out_per = gr.JSON(label='Xác suất theo component')
            out_comp = gr.Plot(label='Per-model probability comparison')
    # Results panel + performance charts
    with gr.Column(scale=1):
        gr.Markdown('## Kết quả ML baseline & Charts')
        if df_results is not None:
            _df = df_results.copy()
            df_display = _df
        else:
            df_display = None
        out_results = gr.Dataframe(value=df_display, label='ML baseline results', interactive=False)
        # Precompute performance figures
        perf_figs = make_performance_figures(df_results)
        out_devf1 = gr.Plot(value=perf_figs.get('dev_f1') if perf_figs else None, label='Best dev F1 per model')
        out_testacc = gr.Plot(value=perf_figs.get('test_acc') if perf_figs else None, label='Test accuracy per model')
        out_hp = gr.Plot(value=perf_figs.get('hp') if perf_figs else None, label='Hyperparam curves')

    def analyze_and_plot(text: str):
        r = analyze(text)
        # analyze returns 6 values now
        if isinstance(r, tuple) and len(r) == 6:
            label_text, final_dict, per_comp, explain_html, top_df, per_model_probs = r
        else:
            return r
        comp_fig = make_probability_comparison_figure(per_model_probs)
        return label_text, final_dict, per_comp, explain_html, top_df, comp_fig

    btn.click(analyze_and_plot, inputs=inp, outputs=[out_label, out_final, out_per, out_html, out_top, out_comp])
    inp.submit(analyze_and_plot, inputs=inp, outputs=[out_label, out_final, out_per, out_html, out_top, out_comp])

def _find_free_port(start: int = 7861, end: int = 7871) -> int:
    for p in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(('127.0.0.1', p))
                return p
            except OSError:
                continue
    raise RuntimeError(f'No free port in range: {start}-{end}')

# Prefer port 7862 (user request). If busy, fall back to the existing auto-scan.
DESIRED_PORT = int(os.environ.get('DASHBOARD_PORT', 7862))
def _port_available(p: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(('127.0.0.1', p))
            return True
        except OSError:
            return False

if _port_available(DESIRED_PORT):
    PORT = DESIRED_PORT
else:
    print(f'Port {DESIRED_PORT} is busy; falling back to auto-select.')
    PORT = _find_free_port(7861, 7871)

print(f'Launching Gradio demo on http://127.0.0.1:{PORT} ...')
demo.launch(share=False, inbrowser=False, server_name='127.0.0.1', server_port=PORT)
