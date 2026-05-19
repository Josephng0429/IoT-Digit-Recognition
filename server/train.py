# train.py - Trains the CNN on MNIST

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from model import MNISTNet
import time
import os


def train_model(epochs=10, batch_size=64, learning_rate=0.001):
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data transforms - normalize to match what we'll receive from the app
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    # Download and load MNIST dataset
    print("Downloading MNIST dataset...")
    train_dataset = datasets.MNIST(
        root='./data', train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root='./data', train=False, download=True, transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model, loss function, optimizer
    model = MNISTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    print(f"\nTraining for {epochs} epochs...")
    print("-" * 60)

    training_log = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)

            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()

        train_acc = 100.0 * correct / total
        avg_loss = running_loss / len(train_loader)

        # Evaluate on test set
        model.eval()
        test_correct = 0
        test_total = 0
        test_loss = 0.0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                test_loss += criterion(output, target).item()
                _, predicted = output.max(1)
                test_total += target.size(0)
                test_correct += predicted.eq(target).sum().item()

        test_acc = 100.0 * test_correct / test_total
        avg_test_loss = test_loss / len(test_loader)

        log_entry = (
            f"Epoch {epoch:2d}/{epochs} | "
            f"Train Loss: {avg_loss:.4f} | Train Acc: {train_acc:.2f}% | "
            f"Test Loss: {avg_test_loss:.4f} | Test Acc: {test_acc:.2f}%"
        )
        print(log_entry)
        training_log.append(log_entry)

    elapsed = time.time() - start_time
    print("-" * 60)
    print(f"Training completed in {elapsed:.1f} seconds")
    print(f"Final Test Accuracy: {test_acc:.2f}%")

    # Save model
    model_path = os.path.join(os.path.dirname(__file__), 'mnist_model.pth')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to {model_path}")

    # Save training results to file (required by marking criteria)
    results_path = os.path.join(os.path.dirname(__file__), 'training_results.txt')
    with open(results_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("MNIST CNN Training Results\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Model Architecture: MNISTNet (2 Conv + 2 FC layers)\n")
        f.write(f"Dataset: MNIST (60,000 train / 10,000 test)\n")
        f.write(f"Optimizer: Adam (lr={learning_rate})\n")
        f.write(f"Batch Size: {batch_size}\n")
        f.write(f"Epochs: {epochs}\n")
        f.write(f"Training Time: {elapsed:.1f} seconds\n")
        f.write(f"Device: {device}\n\n")
        f.write("Training Log:\n")
        f.write("-" * 60 + "\n")
        for entry in training_log:
            f.write(entry + "\n")
        f.write("-" * 60 + "\n")
        f.write(f"\nFinal Test Accuracy: {test_acc:.2f}%\n")
        f.write(f"Final Test Loss: {avg_test_loss:.4f}\n")

    print(f"Training results saved to {results_path}")

    return model


if __name__ == '__main__':
    train_model(epochs=10, batch_size=64, learning_rate=0.001)
