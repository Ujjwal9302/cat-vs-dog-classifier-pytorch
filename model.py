import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
from PIL import ImageFile

def main():
    # Ignore corrupted/truncated images in dataset
    ImageFile.LOAD_TRUNCATED_IMAGES = True

    # Image Preprocessing
    transform = transforms.Compose([
        transforms.Resize((128,128)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5,0.5,0.5],
                             [0.5,0.5,0.5])
                             ])
    
    # Use GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load Dataset
    dataset = ImageFolder(
        root=r'C:\Users\ujjwa\Downloads\PetImages',
        transform=transform
        )
    
    # Train-test split
    train_size = int(0.9*len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(
        dataset,
        [train_size,test_size]
        )
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=64,
        num_workers=2
        )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=64,
        num_workers=2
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
    loss = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    model = model.to(device)

    # Training Loop
    for i in range(20):
        model.train()
        for image,labels in train_loader:
            image = image.to(device)
            labels = labels.to(device)
            predict = model(image)
            loss_value = loss(predict, labels)
            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()
        if i%10==0:
            print('Training Loss', loss_value)

    # Model Evaluation
    model.eval()
    correct = 0 
    total = 0
    with torch.no_grad():
        for image,labels in test_loader:
            image = image.to(device)
            labels = labels.to(device)
            predict = model(image)
            _, predicted = torch.max(predict, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        print('Accuracy:', 100 * correct/total)
        
    # Save model
    torch.save(model.state_dict(), 'dogcat.pth')
if __name__ == '__main__':
    main()

