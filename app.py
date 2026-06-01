import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

MODEL_PATH = "ai_image_detector.pth"
CLASS_NAMES = ["AI生成图像", "真实照片"]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = models.squeezenet1_0(weights=None)
model.classifier[1] = nn.Conv2d(512, 2, kernel_size=(1, 1))
model.num_classes = 2
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((96, 96)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict(image):
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(2)}

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传图片"),
    outputs=gr.Label(num_top_classes=2, label="判断结果"),
    title="AI 图像检测器",
    description="上传一张图片，判断是真实照片还是 AI 生成的。"
)

iface.launch(share=True)