import streamlit as st
from transformers import pipeline
from torch import torch
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer,AutoProcessor,BartTokenizer, BartForConditionalGeneration
from PIL import Image
import numpy as np
st.title("Segmentation d'image")

@st.cache_resource
def load_modelSeg():
    return pipeline("image-segmentation", model="facebook/mask2former-swin-large-coco-panoptic")

modelSegm = load_modelSeg()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# CAPTIONING MODEL ////////////////////////////////////////////////////
model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
feature_extractor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
processor = AutoProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
model.to(device)

# SUMMARIZING MODEL ////////////////////////////////////////////////////
tokenizer_sum = BartTokenizer.from_pretrained("facebook/bart-large-cnn")
model_sum = BartForConditionalGeneration.from_pretrained("facebook/bart-large-cnn")
model_sum.to(device)



# @st.cache_resource
# def load_modelCap():
#     return pipeline(
#     "image-text-to-text",
#     model=model,
#     tokenizer=tokenizer,
#     feature_extractor=processor
# )

# modelCap = load_modelCap()



uploaded_file = st.file_uploader(
    "Choisissez une image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Image originale", use_column_width=True)

    # Segmentation
    results = modelSegm(image)

    # Affichage des résultats bruts
    st.write("Résultats bruts du modèle :")
    st.write(results)

    # Affichage des masques séparés (convertis en RGB)
    st.write("Masques par segment :")
    images = []

    segments_colores = []
    for i, segment in enumerate(results):
        # extraire le masque
        mask = np.array(segment["mask"]) 
        
        ys, xs = np.where(mask)
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        
        masked = np.array(image).copy()
        masked =Image.fromarray(masked)
        crop = masked.crop((x_min, y_min, x_max, y_max))
        images.append(crop)
        
        st.image(mask, caption=f"Segment {i}", use_column_width=True)
        st.image(crop, caption=f"Crop {i}", use_column_width=True)
       
       
    max_length = 24
    num_beams = 8
    gen_kwargs = {"max_length": max_length, "num_beams": num_beams}
    pixel_values = feature_extractor(images=images, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    output_ids = model.generate(pixel_values, **gen_kwargs)

    preds = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    preds = [pred.strip() for pred in preds]
    st.write(preds)
    captions_text = "This image contains " + ", ".join(preds) + "."
    
    inputs = tokenizer_sum(
        captions_text,
        return_tensors="pt",
        max_length=1024,
        truncation=True
    )
    
    summary_ids = model_sum.generate(
    inputs["input_ids"],
    max_length=130,
    min_length=10,
    num_beams=12,
    early_stopping=True
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    summary_text = tokenizer_sum.decode(summary_ids[0], skip_special_tokens=True)

    st.write("Résumé de l'image :")
    st.write(summary_text)