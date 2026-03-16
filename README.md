# Image Segmentation & Captioning Web App

Cette application permet de **segmenter des images**, d’**extraire chaque segment**, de générer un **caption pour chaque segment**, et de produire un **résumé global** de l’image. Elle est construite avec **Streamlit** et utilise des modèles de la bibliothèque **Hugging Face Transformers**.  

---

## Fonctionnalités

- Upload d’une image (`jpg`, `jpeg`, `png`) via l’interface web.
- Segmentation d’image avec le modèle **Mask2Former** (`facebook/mask2former-swin-large-coco-panoptic`).
- Extraction de chaque segment avec possibilité de **crop**.
- Captioning de chaque segment avec **ViT-GPT2** (`nlpconnect/vit-gpt2-image-captioning`).
- Génération d’un résumé global de l’image avec **BART** (`facebook/bart-large-cnn`).

---

## Installation

1. **Cloner le dépôt**

```bash
git clone https://github.com/ISDEV13/-hichem_brief_2
cd segmentation
