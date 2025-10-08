import torch
import torch.nn as nn
import torch.optim as optim
from os import getcwd
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.datasets import ImageFolder
from transformers import AutoImageProcessor, ConvNextV2ForImageClassification

def main():
    # -------- Setup: paths etc --------
    data_dir = getcwd() + "/data/medium_publications/agentic_cv_skin_cancer/iris_data/destination"  # should have subfolders per class
    batch_size = 16
    num_epochs = 5
    learning_rate = 1e-4
    # If running on cloud or Windows with GPU then use 'cuda'
    device = torch.device("mps" if torch.cuda.is_available() else "cpu")

    # -------- Data preprocessing / augmentation --------
    train_transforms = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(200),  # optional, adjust
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std= [0.229, 0.224, 0.225]),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std= [0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(root=f"{data_dir}/train", transform=train_transforms)
    val_dataset   = ImageFolder(root=f"{data_dir}/val",   transform=val_transforms)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader    = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=4)

    # -------- Model setup --------
    model_name = "facebook/convnextv2-base-1k-224"
    model = ConvNextV2ForImageClassification.from_pretrained(model_name)
    num_ftrs = model.classifier.in_features
    print(num_ftrs)
    # Replace the head to match number of classes in your task
    num_classes = len(train_dataset.classes)
    print(f"Number of classes: {num_classes}")
    model.classifier = nn.Linear(num_ftrs, num_classes)
    model.to(device)

    # -------- Loss & optimizer --------
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)

    # -------- Training loop --------
    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            print("Passing inputs through model.")
            outputs = model(inputs).logits
            print(outputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
        epoch_loss = running_loss / len(train_dataset)
        print(f"Epoch {epoch+1}/{num_epochs}, Train Loss: {epoch_loss:.4f}")

        # Validation
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs).logits
                _, preds = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (preds == labels).sum().item()
        val_acc = correct / total
        print(f"Validation Accuracy after epoch {epoch+1}: {val_acc:.4f}")

    # -------- Save the fine-tuned model --------
    # SErialized model path
    model_path = getcwd() + "/data/medium_publications/agentic_cv_skin_cancer/iris_data/saved_models"

    torch.save(model.state_dict(), f"{model_path}/convnextv2_finetuned.pth")

if __name__ == '__main__':
    main()