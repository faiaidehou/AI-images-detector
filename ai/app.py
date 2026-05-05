import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ---------- 配置 ----------
MODEL_PATH = "ai_image_detector.pth"
# 注意：顺序必须与训练时一致：索引0 -> AI生成图像，索引1 -> 真实照片
CLASS_NAMES = ["AI生成图像", "真实照片"]

# ---------- 加载模型 ----------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model = model.to(device)
model.eval()

# ---------- 预处理 ----------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ---------- 预测函数 ----------
def predict(image):
    # image: PIL Image
    img_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
    # 返回字典，键为类别名，值为概率Yes produced
    return {CLASS_NAMES[i]: float(probs[i]) for i in range(2)}


# ---------- Gradio 界面 ----------
iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传图片"),
    outputs=gr.Label(num_top_classes=2, label="判断结果"),
    title="AI 图像检测器",
    description="上传一张图片，模型会判断它是真实照片还是 AI 生成的。",
    article="基于 ResNet-18 在 CIFAKE 数据集上训练"
)

if __name__ == "__main__":
    iface.launch(share=True)   