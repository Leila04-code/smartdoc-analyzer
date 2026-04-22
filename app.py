import streamlit as st
from transformers import pipeline
from collections import defaultdict

# ─────────────────────────────────────────
#  Configuration de la page
# ─────────────────────────────────────────
st.set_page_config(
    page_title="SmartDoc Analyzer",
    layout="wide"
)

# ─────────────────────────────────────────
#  CSS personnalisé
# ─────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
    }
    .subtitle {
        text-align: center;
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .entity-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 4px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1rem;
        text-align: center;
        border-left: 4px solid #667eea;
    }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#  Chargement des modèles (mis en cache)
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="Chargement du modèle de résumé...")
def load_summarizer():
    return pipeline("summarization", model="facebook/bart-large-cnn")

@st.cache_resource(show_spinner="Chargement du modèle de sentiment...")
def load_sentiment():
    return pipeline("sentiment-analysis",
                    model="distilbert-base-uncased-finetuned-sst-2-english")

@st.cache_resource(show_spinner="Chargement du modèle NER...")
def load_ner():
    return pipeline("ner", model="dslim/bert-base-NER",
                    aggregation_strategy="simple")

@st.cache_resource(show_spinner="Chargement du modèle Q&A...")
def load_qa():
    return pipeline("question-answering", model="deepset/roberta-base-squad2")

# ─────────────────────────────────────────
#  En-tête
# ─────────────────────────────────────────
st.markdown('<h1 class="main-title">SmartDoc Analyzer</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">Résumé Automatique &nbsp;·&nbsp; Analyse de Sentiment '
    '&nbsp;·&nbsp; Extraction d\'Entités &nbsp;·&nbsp; Question-Answering</p>',
    unsafe_allow_html=True
)
st.divider()

# ─────────────────────────────────────────
#  Zone de saisie du texte
# ─────────────────────────────────────────
col_input, col_info = st.columns([3, 1])

with col_input:
    text = st.text_area(
        "📋 Collez votre texte ici (en anglais)",
        height=220,
        placeholder="Entrez un article, un document ou n'importe quel texte...\n\nExemple : un article de presse, un résumé de recherche, etc."
    )

with col_info:
    st.markdown("### 📌 Guide rapide")
    st.info(
        "1. Collez votre texte\n"
        "2. Choisissez un onglet\n"
        "3. Cliquez sur le bouton\n\n"
        "⚠️ Les modèles se chargent la **première fois** uniquement."
    )
    if text:
        words = len(text.split())
        chars = len(text)
        st.markdown(f"""
        <div class="metric-card">
        <b>Statistiques</b><br>
        🔤 {words} mots<br>
        📏 {chars} caractères
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
#  Onglets des fonctionnalités
# ─────────────────────────────────────────
if text and len(text.strip()) > 20:

    st.divider()
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Résumé Automatique",
        "🎭 Analyse de Sentiment",
        "🏷️ Extraction d'Entités",
        "❓ Question-Answering"
    ])

    # ── TAB 1 : Résumé ───────────────────
    with tab1:
        st.subheader("📝 Résumé Automatique")
        st.caption("Modèle : `facebook/bart-large-cnn` — Architecture Seq2Seq Transformer")

        col_a, col_b = st.columns(2)
        with col_a:
            max_len = st.slider("Longueur max du résumé (tokens)", 50, 300, 150)
        with col_b:
            min_len = st.slider("Longueur min du résumé (tokens)", 20, 100, 40)

        if st.button("Générer le résumé", type="primary", key="btn_summary"):
            if len(text.split()) < 30:
                st.warning("⚠️ Le texte est trop court. Essayez avec au moins 30 mots.")
            else:
                with st.spinner("Résumé en cours de génération..."):
                    summarizer = load_summarizer()
                    # BART accepte max ~1024 tokens, on tronque si nécessaire
                    input_text = text[:3000]
                    result = summarizer(
                        input_text,
                        max_length=max_len,
                        min_length=min_len,
                        do_sample=False
                    )
                    summary = result[0]['summary_text']

                st.success("Résumé généré !")
                st.markdown("### 📄 Résultat")
                st.markdown(f"> {summary}")

                # Taux de compression
                original_words = len(text.split())
                summary_words = len(summary.split())
                compression = (1 - summary_words / original_words) * 100
                st.metric("Taux de compression", f"{compression:.1f}%",
                          help="Pourcentage de texte supprimé")

    # ── TAB 2 : Sentiment ────────────────
    with tab2:
        st.subheader("🎭 Analyse de Sentiment")
        st.caption("Modèle : `distilbert-base-uncased-finetuned-sst-2-english`")

        if st.button("Analyser le sentiment", type="primary", key="btn_sentiment"):
            with st.spinner("Analyse en cours..."):
                sentiment_model = load_sentiment()
                # DistilBERT accepte max 512 tokens
                result = sentiment_model(text[:512])[0]
                label = result['label']
                score = result['score']

            st.success("Analyse terminée !")

            col1, col2 = st.columns(2)
            with col1:
                if label == "POSITIVE":
                    st.markdown("""
                    <div style="background:#d4edda;padding:2rem;border-radius:12px;text-align:center">
                    <h1>😊</h1>
                    <h2 style="color:#155724">POSITIF</h2>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style="background:#f8d7da;padding:2rem;border-radius:12px;text-align:center">
                    <h1>😔</h1>
                    <h2 style="color:#721c24">NÉGATIF</h2>
                    </div>
                    """, unsafe_allow_html=True)
            with col2:
                st.markdown("### Score de confiance")
                st.progress(score)
                st.metric("Confiance", f"{score:.1%}")
                st.caption("Plus le score est proche de 100%, plus le modèle est sûr.")

    # ── TAB 3 : NER ──────────────────────
    with tab3:
        st.subheader("🏷️ Extraction d'Entités Nommées (NER)")
        st.caption("Modèle : `dslim/bert-base-NER` — Identifie personnes, lieux, organisations")

        if st.button("Extraire les entités", type="primary", key="btn_ner"):
            with st.spinner("Extraction en cours..."):
                ner_model = load_ner()
                entities = ner_model(text[:512])

            st.success("Extraction terminée !")

            if entities:
                # Grouper par type d'entité
                grouped = defaultdict(list)
                for ent in entities:
                    grouped[ent['entity_group']].append(ent['word'])

                # Couleurs et labels par type
                config = {
                    'PER':  ('👤 Personnes',       '#FF6B6B', '#fff5f5'),
                    'ORG':  ('🏢 Organisations',   '#4ECDC4', '#f0fafa'),
                    'LOC':  ('🌍 Lieux',            '#45B7D1', '#f0f8ff'),
                    'MISC': ('📌 Divers',            '#96CEB4', '#f0fff4'),
                }

                cols = st.columns(len(grouped))
                for i, (etype, words) in enumerate(grouped.items()):
                    cfg = config.get(etype, (etype, '#aaa', '#fafafa'))
                    with cols[i]:
                        st.markdown(f"**{cfg[0]}**")
                        unique_words = list(set(words))
                        for w in unique_words:
                            st.markdown(
                                f'<span class="entity-badge" '
                                f'style="background:{cfg[2]};color:{cfg[1]};'
                                f'border:1px solid {cfg[1]}">{w}</span>',
                                unsafe_allow_html=True
                            )

                # Tableau récapitulatif
                st.divider()
                st.markdown("### Tableau récapitulatif")
                table_data = []
                for ent in entities:
                    table_data.append({
                        "Entité": ent['word'],
                        "Type": ent['entity_group'],
                        "Score": f"{ent['score']:.1%}"
                    })
                st.dataframe(table_data, use_container_width=True)
            else:
                st.info("Aucune entité nommée détectée dans ce texte.")

    # ── TAB 4 : Q&A ──────────────────────
    with tab4:
        st.subheader("❓ Question-Answering")
        st.caption("Modèle : `deepset/roberta-base-squad2` — Trouve la réponse dans le texte")

        question = st.text_input(
            "💬 Posez une question sur votre texte",
            placeholder="Ex: Who is mentioned in the text? / What year is mentioned?"
        )

        if question and st.button("Obtenir la réponse", type="primary", key="btn_qa"):
            with st.spinner("Recherche de la réponse..."):
                qa_model = load_qa()
                result = qa_model(question=question, context=text[:512])

            st.success("Réponse trouvée !")

            col1, col2 = st.columns([2, 1])
            with col1:
                st.markdown("### 💡 Réponse")
                st.markdown(f"""
                <div style="background:#e8f4fd;padding:1.5rem;border-radius:12px;
                            border-left:4px solid #45B7D1;font-size:1.2rem">
                <b>{result['answer']}</b>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                score = result['score']
                st.metric("Confiance", f"{score:.1%}")
                if score > 0.7:
                    st.success("Réponse fiable ")
                elif score > 0.4:
                    st.warning("Réponse probable ")
                else:
                    st.error("Réponse incertaine")

elif text and len(text.strip()) <= 20:
    st.warning("⚠️ Veuillez entrer un texte plus long (au moins 20 caractères).")
else:
    # Message d'accueil
    st.markdown("""
    <div style="text-align:center;padding:3rem;background:#f8f9fa;border-radius:16px">
    <h3>👆 Commencez par coller votre texte ci-dessus</h3>
    <p style="color:#888">Les 4 fonctionnalités s'activeront automatiquement</p>
    </div>
    """, unsafe_allow_html=True)