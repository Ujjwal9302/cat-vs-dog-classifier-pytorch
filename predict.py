import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms 
from PIL import Image

def predict():

    # Image Pre-processing
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],
                             [0.5,0.5,0.5])
                             ])
    st.title(' Dog vs Cat ')
    st.title('CLASSIFIER')

    # Uploading Image
    uploaded_image = st.file_uploader('Upload image of Dog or Cat',
                                      type=['jpg','jpeg','png']
                                      )
    

    # CNN Model
    model = nn.Sequential(
        nn.Conv2d(3,32,3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Conv2d(32,64,3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Conv2d(64,128,3,padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Conv2d(128,128, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2,2),
        nn.Flatten(),
        nn.Linear(128*8*8, 128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128,2)
        )
    
    # Load Trained Model
    model.load_state_dict(torch.load('dogcat.pth'))
    model.eval()

    # Prediction
    if uploaded_image is not None:
        st.write('Image uploaded successfully!')
        image = Image.open(uploaded_image)
        st.image(image)
        image = transform(image)

        # Add Batch Dimension
        image = image.unsqueeze(0)
        with torch.no_grad():
            output = model(image)
            _, predicted = torch.max(output,1)
            if predicted.item() == 0:
                st.write("Cat")
            else:
                st.write("Dog")
predict()