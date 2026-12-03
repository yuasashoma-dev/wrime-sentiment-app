from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

st.set_page_config(
    page_title="このレビュー、本当に怒ってる?",
    page_icon="😠",
    layout="centered",
)

MODEL_DIR = Path("./saved_sentiment_model")
MAX_LEN = 128
SAMPLES = [
    ("😊 ポジティブ例", "対応が早くてとても助かりました！またぜひ利用したいです。"),
    ("💢 怒り・不満例", "全然連絡が来ないし説明も不親切で本当にイライラする。"),
    ("🤔 微妙・普通例", "まあ普通だと思います。可もなく不可もなく。"),
]


@st.cache_resource(show_spinner="モデルを読み込んでいます...")
def load_model(model_dir: Path):
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    return tokenizer, model


def predict(text: str, tokenizer, model) -> tuple[float, float]:
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=MAX_LEN,
        return_tensors="pt",
    )
    with torch.inference_mode():
        probs = F.softmax(model(**inputs).logits, dim=-1)[0]
    # 0: positive, 1: negative
    return float(probs[0].item()), float(probs[1].item())


st.title("😠 このレビュー、本当に怒ってる?")
st.caption("日本語BERT感情分析モデルで入力テキストのトーンを判定します")

if not MODEL_DIR.is_dir():
    st.error(f"モデルフォルダが見つかりません: {MODEL_DIR}")
    st.stop()

try:
    tokenizer, model = load_model(MODEL_DIR)
except Exception as exc:
    st.error(f"モデルの読み込みに失敗しました: {exc}")
    st.stop()

if "review_text" not in st.session_state:
    st.session_state.review_text = ""

st.caption("サンプル文を試す")
cols = st.columns(len(SAMPLES))
for col, (label, sample) in zip(cols, SAMPLES):
    if col.button(label, use_container_width=True):
        st.session_state.review_text = sample

text = st.text_area(
    "判定したい口コミ・メッセージ",
    key="review_text",
    height=120,
    placeholder="例：思っていたのと少し違いましたが、まずまずです。",
)

if st.button("判定する", type="primary", use_container_width=True):
    query = text.strip()
    if not query:
        st.warning("文章を入力してください。")
    else:
        with st.spinner("分析中..."):
            pos_prob, neg_prob = predict(query, tokenizer, model)

        st.divider()
        st.subheader("判定結果")

        if neg_prob >= pos_prob:
            st.error(f"怒り・ネガティブ寄り（ネガティブ度 {neg_prob:.1%}）")
        else:
            st.success(f"ポジティブ寄り（ポジティブ度 {pos_prob:.1%}）")

        col_neg, col_pos = st.columns(2)
        col_neg.metric("怒り・ネガティブ度", f"{neg_prob:.1%}")
        col_pos.metric("ポジティブ度", f"{pos_prob:.1%}")

        st.caption("怒り・ネガティブ度ゲージ")
        st.progress(min(max(neg_prob, 0.0), 1.0))
        st.caption(
            "※WRIME由来の二値分類モデルによる推定値です。"
            "文脈依存の表現や中立的な文では偏りが生じることがあります。"
        )