import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score, classification_report
import os

MODEL_PATH = "ai_image_detector.pth"
TEST_DIRS = {
    "CIFAKE_test": r"C:\Users\hh\Desktop\test",
}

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

def evaluate(dataset_path):
    if not os.path.exists(dataset_path):
        return None, None, None, None
    dataset = datasets.ImageFolder(root=dataset_path, transform=transform)
    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)
    all_preds, all_labels = [], []
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='binary')
    cm = confusion_matrix(all_labels, all_preds)
    report = classification_report(all_labels, all_preds, target_names=["AI生成", "真实照片"])
    return acc, f1, cm, report

if __name__ == "__main__":
    print("=" * 50)
    print("多数据集全面评估")
    print("=" * 50)
    for name, path in TEST_DIRS.items():
        acc, f1, cm, report = evaluate(path)
        if acc is None:
            print(f"\n{name}: 路径不存在 ({path})")
        else:
            print(f"\n{name}:")
            print(f"  准确率: {acc:.4f}")
            print(f"  F1分数: {f1:.4f}")
            print(f"  混淆矩阵:\n{cm}")
            print("  分类报告:")
            print(report)