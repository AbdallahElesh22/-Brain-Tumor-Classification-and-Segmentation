import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from skimage.transform import resize

# ========== Device Setup ==========
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ========== Classification Model (GoogLeNet) ==========
@st.cache_resource
def load_classification_model():
    model = models.googlenet(pretrained=False, aux_logits=False)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, 2)
    )
    model_path = r"C:\brain_tumor_app\best_model_google_net.pth"
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

# ========== Segmentation Model (U-Net) ==========
class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=1):
        super(UNet, self).__init__()
        def conv_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True)
            )
        self.enc1 = conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = conv_block(256, 512)
        self.pool4 = nn.MaxPool2d(2, 2)
        self.enc5 = conv_block(512, 1024)
        self.up6 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.conv6 = conv_block(1024, 512)
        self.up7 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv7 = conv_block(512, 256)
        self.up8 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv8 = conv_block(256, 128)
        self.up9 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv9 = conv_block(128, 64)
        self.conv10 = nn.Conv2d(64, out_channels, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        e5 = self.enc5(self.pool4(e4))
        d6 = self.up6(e5)
        d6 = torch.cat([d6, e4], dim=1)
        d6 = self.conv6(d6)
        d7 = self.up7(d6)
        d7 = torch.cat([d7, e3], dim=1)
        d7 = self.conv7(d7)
        d8 = self.up8(d7)
        d8 = torch.cat([d8, e2], dim=1)
        d8 = self.conv8(d8)
        d9 = self.up9(d8)
        d9 = torch.cat([d9, e1], dim=1)
        d9 = self.conv9(d9)
        out = self.conv10(d9)
        return self.sigmoid(out)

@st.cache_resource
def load_segmentation_model():
    model = UNet()
    model.load_state_dict(torch.load("unet.pth", map_location=torch.device("cpu")))
    model.eval()
    return model

# ========== Load Models ==========
classification_model = load_classification_model()
segmentation_model = load_segmentation_model()

# ========== Streamlit UI ==========
st.title("🧠 Brain Tumor Detection and Segmentation App")
st.markdown("Upload an MRI image. The app will detect if a tumor is present and highlight its location if found.")

uploaded_file = st.file_uploader("📁 Upload MRI image (jpg, png, jpeg, tif)", type=["jpg", "png", "jpeg", "tif"])

if uploaded_file is not None:
    # --- Read Original Image ---
    image_pil = Image.open(uploaded_file).convert("RGB")
    image_np = np.array(image_pil)
    image_rgb = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    original_height, original_width = image_rgb.shape[:2]

    st.image(image_pil, caption="📸 Original Image", use_column_width=True)

    # --- Classification ---
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
    input_tensor = transform(image_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = classification_model(input_tensor)
        probs = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_class = int(torch.argmax(outputs, dim=1))

    class_names = ["No Tumor", "Tumor"]

    st.subheader("🔍 Classification Result:")
    st.success(f"**{class_names[pred_class]}**")

    st.write(f"📊 Probability of 'No Tumor': {probs[0]*100:.2f}%")
    st.write(f"📊 Probability of 'Tumor': {probs[1]*100:.2f}%")

    # --- Segmentation (only if Tumor is present) ---
    if pred_class == 1:
        st.subheader("🧩 Tumor Localization:")

        image_resized = resize(image_np, (256, 256), anti_aliasing=True)
        input_seg = torch.tensor(image_resized.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0) / 255.0

        with torch.no_grad():
            pred_mask = segmentation_model(input_seg)
            mask = (pred_mask.squeeze().numpy() > 0.5).astype(np.uint8)

        mask_resized = cv2.resize(mask, (original_width, original_height), interpolation=cv2.INTER_NEAREST)

        overlay = image_np.copy()
        overlay[mask_resized == 1] = [255, 0, 0]  # Red

        col1, col2, col3 = st.columns(3)
        with col1:
            st.image(image_np, caption="Original Image", use_column_width=True)
        with col2:
            st.image(mask_resized * 255, caption="Segmentation Mask", use_column_width=True)
        with col3:
            st.image(overlay, caption="Image + Mask", use_column_width=True)
    else:
        st.info("✅ No tumor detected, so no segmentation applied.")
