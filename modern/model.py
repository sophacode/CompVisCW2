# Actual architecture of the CNN model used for the project. The architecture is based on a modified version of the VGG16 model, which is a popular convolutional neural network architecture known for its simplicity and effectiveness in image classification tasks.
# Should expose an option to train the model and return a trained model
# Should expose an option to predict using a trained model

import copy
import torch
import torch.nn as nn #needed for nn.CrossEntropyLoss() line 34
# import CustomCNN from modern.models.custom_cnn - wrong way round
from modern.models.custom_cnn import CustomCNN
from torch.utils.data import DataLoader, TensorDataset, random_split


# Sets device to GPU if available, otherwise uses CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Code to train the model using a set of training data and labels
def train(train_in, train_out, epochs=25, path="model.pt"):
    model = CustomCNN(classes=43).to(device)

    # Splits the training data into training and validation sets, with 80% of the data used for training and 20% used for validation
    dataset = TensorDataset(train_in, train_out)
    train_size, val_size = int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))
    train_subset, val_subset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_subset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=64, shuffle=False)

    # Define the loss function, optimizer, and learning rate scheduler for training the model
    # Use the AdamW optimizer, which is an improved version of the Adam optimizer that includes weight decay to prevent overfitting
    # Smoothly adjust the learning rate over time to improve convergence and avoid getting stuck in local minima
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # Keeps track of the best model weights and accuracy during training
    best_accuracy = 0.0
    best_weights = copy.deepcopy(model.state_dict())

    # Loop through the specified number of epochs to train the model
    for epoch in range(epochs):
        # This half of the epoch trains the model with training data
        model.train()
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Perform a forward pass through the model, compute the loss, and update the model weights using backpropagation
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        # Update the learning rate scheduler after each epoch to adjust the learning rate for the next epoch
        scheduler.step()

        # This half of the epoch evaluates the model with validation data
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for inputs, labels in val_loader:
                # Perform a forward pass through the updated model and compute loss
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                # Calculate the validation accuracy
                preds = outputs.argmax(dim=1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                val_accuracy = val_correct / val_total

        # Keep track of the best model weights and accuracy during training
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_weights = copy.deepcopy(model.state_dict())

    # Save the best model weights to a file for later use when training complete
    torch.save(best_weights, path)

# Predicts the output of the model given an input tensor
def predict(model, input):
    model.eval()
    with torch.no_grad():
        output = model(input)
    return output