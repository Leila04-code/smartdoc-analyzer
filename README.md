# SmartDoc Analyzer

> Mini projet NLP — Module IA et Applications

Un assistant intelligent d'analyse de texte basé sur les **Transformers** (HuggingFace).

---

## Fonctionnalités

| Fonctionnalité | Modèle utilisé | Architecture |
|---|---|---|
| 📝 Résumé automatique | `facebook/bart-large-cnn` | Seq2Seq Transformer |
| 🎭 Analyse de sentiment | `distilbert-base-uncased-finetuned-sst-2-english` | DistilBERT |
| 🏷️ Extraction d'entités (NER) | `dslim/bert-base-NER` | BERT |
| ❓ Question-Answering | `deepset/roberta-base-squad2` | RoBERTa |

---

## Installation

### 1. Cloner / télécharger le projet
```bash
cd smartdoc
```

### 2. Créer un environnement virtuel (recommandé)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Installer les dépendances
```bash
pip install -r requirements.txt
```

### 4. Lancer l'application
```bash
streamlit run app.py
```

L'application s'ouvre automatiquement sur : **http://localhost:8501**

---

## Structure du projet

```
smartdoc/
│
├── app.py              # Application principale
├── requirements.txt    # Dépendances Python
└── README.md           # Ce fichier
```

---

## Comment utiliser

1. **Coller un texte** en anglais dans la zone de saisie
2. **Choisir un onglet** selon l'analyse souhaitée
3. **Cliquer sur le bouton** pour lancer l'analyse

> ⚠️ La première exécution télécharge les modèles (~1-2 Go). Ils sont ensuite mis en cache.

---

## Texte de test

```
Artificial intelligence (AI) is intelligence demonstrated by machines, 
as opposed to the natural intelligence displayed by animals including humans. 
AI research has been defined as the field of study of intelligent agents, 
which refers to any system that perceives its environment and takes actions 
that maximize its chance of achieving its goals.

The term "artificial intelligence" had previously been used to describe 
machines that mimic and display human cognitive skills associated with the 
human mind, such as learning and problem-solving. This definition has since 
been rejected by major AI researchers who now describe AI in terms of 
rationality and acting rationally.

OpenAI, Google DeepMind, and Meta AI are among the leading organizations 
in artificial intelligence research. Sam Altman, the CEO of OpenAI, 
announced in San Francisco that GPT-4 would be released in March 2023.
```

---

## Modèles & Architectures expliqués

### BART (Résumé)
- Architecture **encodeur-décodeur** (Seq2Seq)
- Pré-entraîné sur de larges corpus textuels
- Fine-tuné sur CNN/DailyMail pour la summarization

### DistilBERT (Sentiment)
- Version **allégée de BERT** (40% plus petit, 60% plus rapide)
- Fine-tuné sur SST-2 (Stanford Sentiment Treebank)

### BERT-NER (Entités)
- BERT fine-tuné sur des tâches de **Named Entity Recognition**
- Détecte : PER (personnes), ORG (organisations), LOC (lieux), MISC (divers)

### RoBERTa (Q&A)
- Version **optimisée de BERT** avec plus de données d'entraînement
- Fine-tuné sur SQuAD2 pour la compréhension de lecture

---

## Technologies utilisées

- **Python** — Langage principal
- **HuggingFace Transformers** — Bibliothèque de modèles NLP
- **Streamlit** — Framework d'interface web
- **PyTorch** — Framework de deep learning

---

*Projet réalisé dans le cadre du module "IA et Applications"*