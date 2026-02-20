import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

# 1. กำหนดคลาสของดอกไม้ (เรียงตามลำดับตัวอักษรตามปกติของ PyTorch ImageFolder)
CLASS_NAMES = ['chamomile', 'dandelion', 'rose', 'sunflower', 'tulip']
MODEL_PATH = 'best_resnet50.pth'

# 2. ฟังก์ชันสำหรับโหลดโมเดล (ใช้ @st.cache_resource เพื่อไม่ให้โหลดใหม่ทุกครั้งที่อัปโหลดรูป)
@st.cache_resource
def load_model():
    # สร้างโครงสร้าง ResNet50
    model = models.resnet50(weights=None)
    
    # เปลี่ยน Layer สุดท้ายให้ส่งออกค่า 5 คลาสตาม Dataset ของเรา
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, len(CLASS_NAMES))
    
    # โหลด Weights จากไฟล์ .pth (รองรับการรันบน CPU)
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
    except Exception as e:
        # กรณีที่เซฟมาแบบทั้งโมเดล (torch.save(model, path)) ไม่ใช่แค่ state_dict
        model = torch.load(MODEL_PATH, map_location=torch.device('cpu'))
        
    model.eval()
    return model

# 3. ฟังก์ชันเตรียมรูปภาพให้เข้ากับ ResNet
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(image).unsqueeze(0) # เพิ่ม Batch dimension

# --- หน้าตา Web App ด้วย Streamlit ---
st.title("🌸 Flower Classification Model")
st.write("โมเดลจำแนกสายพันธุ์ดอกไม้ 5 ชนิด: Chamomile, Dandelion, Rose, Sunflower, และ Tulip (ใช้ ResNet-50)")

# โหลดโมเดลเตรียมไว้
with st.spinner('กำลังโหลดโมเดล...'):
    model = load_model()

# ส่วนอัปโหลดไฟล์
uploaded_file = st.file_uploader("อัปโหลดรูปภาพดอกไม้ที่ต้องการทำนาย", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # แสดงรูปที่อัปโหลด
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='รูปภาพที่อัปโหลด', use_container_width=True)
    
    # ทำนายผล
    st.write("กำลังประมวลผล...")
    input_tensor = preprocess_image(image)
    
    with torch.no_grad():
        outputs = model(input_tensor)
        # หาค่าความน่าจะเป็นด้วย Softmax
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        confidence, predicted_idx = torch.max(probabilities, 0)
        
    # ดึงชื่อคลาสที่ทำนายได้
    predicted_class = CLASS_NAMES[predicted_idx.item()]
    confidence_score = confidence.item() * 100
    
    # แสดงผลลัพธ์
    st.success(f"**ผลการทำนาย:** {predicted_class.capitalize()}")
    st.info(f"**ความมั่นใจ (Confidence):** {confidence_score:.2f}%")