import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

# =========================
# 1. Load model
# =========================
@st.cache_resource
def load_model():
    num_classes = 14
    model = models.densenet121(weights=None)
    model.classifier = nn.Sequential(
        nn.Linear(model.classifier.in_features, num_classes),
        nn.Sigmoid()
    )
    state_dict = torch.load("xray_densenet121.pth", map_location=torch.device('cpu'))
    model.load_state_dict(state_dict)
    model.eval()
    return model

model = load_model()

# =========================
# 2. Classes & Transform
# =========================
disease_classes = [
    "Atelectasis",      # Xẹp phổi
    "Cardiomegaly",     # Tim to
    "Effusion",         # Tràn dịch màng phổi
    "Infiltration",     # Thâm nhiễm phổi
    "Mass",             # Khối u phổi
    "Nodule",           # Nốt phổi
    "Pneumonia",        # Viêm phổi
    "Pneumothorax",     # Tràn khí màng phổi
    "Consolidation",    # Đông đặc phổi
    "Edema",            # Phù phổi
    "Emphysema",        # Khí phế thũng
    "Fibrosis",         # Xơ phổi
    "Pleural_Thickening", # Dày màng phổi
    "Hernia"            # Thoát vị hoành
]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# =========================
# 3. Grad-CAM
# =========================
def grad_cam(model, image_tensor, target_class=None):
    model.eval()
    target_layer = model.features[-1]  # layer cuối của DenseNet

    gradients = []
    activations = []

    def backward_hook(module, grad_in, grad_out):
        gradients.append(grad_out[0].detach())

    def forward_hook(module, input, output):
        activations.append(output.detach())

    # gắn hook
    fwd_hook = target_layer.register_forward_hook(forward_hook)
    bwd_hook = target_layer.register_backward_hook(backward_hook)

    # forward
    output = model(image_tensor)
    if target_class is None:
        target_class = output.squeeze().argmax().item()
    target = output[:, target_class]

    # backward
    model.zero_grad()
    target.backward()

    grad = gradients[0]       # [B, C, H, W]
    act = activations[0]      # [B, C, H, W]

    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1).squeeze()
    cam = torch.relu(cam)
    cam = cam / cam.max()

    cam = cam.cpu().numpy()
    cam = cv2.resize(cam, (224, 224))

    # gỡ hook
    fwd_hook.remove()
    bwd_hook.remove()

    return cam

# =========================
# 4. Prediction + CAM
# =========================
def predict_with_cam(image, threshold=0.5):
    image_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        outputs = model(image_tensor)
        probs = outputs.squeeze().numpy()

    num_classes = min(len(probs), len(disease_classes))
    results = [(disease_classes[i], float(probs[i]))
               for i in range(num_classes) if probs[i] >= threshold]

    cam = None
    if len(probs) > 0:
        top_class = np.argmax(probs)
        cam = grad_cam(model, image_tensor, target_class=top_class)
    return results, cam

# =========================
# 5. Streamlit UI
# =========================
st.title("🩻 X-Ray Disease Detection + Grad-CAM")
st.write("Upload một ảnh X-ray để dự đoán bệnh lý và highlight vùng bất thường.")

uploaded_file = st.file_uploader("Chọn ảnh X-ray...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Ảnh X-ray", use_column_width=True)

    st.write("⏳ Đang phân tích...")
    results, cam = predict_with_cam(image)

    if results:
        st.success("✅ Kết quả dự đoán:")
        for label, prob in results:
            st.write(f"**{label}**: {prob:.2f}")

        if cam is not None:
            heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
            img = np.array(image.resize((224,224)))
            overlay = cv2.addWeighted(img, 0.5, heatmap, 0.5, 0)
            st.image(overlay, caption="Vùng bất thường (Grad-CAM)", use_column_width=True)
    else:
        st.warning("Không phát hiện bệnh lý rõ ràng.")
