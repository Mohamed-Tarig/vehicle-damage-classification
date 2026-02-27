# Vehicle Damage Classification using ResNet50

## Overview

This project is a deep learning–based image classification system that detects vehicle damage from uploaded images.

The model classifies images into six categories:

- Front Breakage  
- Front Crushed  
- Front Normal  
- Rear Breakage  
- Rear Crushed  
- Rear Normal  

The system is built using **PyTorch** with a fine-tuned **ResNet50** architecture and deployed via **Streamlit** for interactive inference.

---

## Approach

The model applies **transfer learning** using a pretrained ResNet50 (ImageNet).

- Backbone layers are frozen to retain pretrained feature representations  
- `layer4` and the final fully connected layer are fine-tuned  
- Dropout (0.2) is added before the classifier to reduce overfitting  
- Images are resized to 224×224 and normalized using ImageNet statistics  

This strategy enables efficient training while adapting the network to a domain-specific dataset.

---

## Potential Applications

- Insurance claim pre-assessment  
- Car rental damage verification  
- Fleet inspection systems  
- Automated vehicle inspection pipelines  

---

## Installation & Run

```bash
git clone <repo-url>
cd streamlit-app
pip install -r requirements.txt
streamlit run app.py