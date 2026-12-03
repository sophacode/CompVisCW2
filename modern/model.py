# Actual architecture of the CNN model used for the project. The architecture is based on a modified version of the VGG16 model, which is a popular convolutional neural network architecture known for its simplicity and effectiveness in image classification tasks.
# Should expose an option to train the model and return a trained model
# Should expose an option to predict using a trained model

import copy
import torch
from tqdm.auto import tqdm
from pathlib import Path
from torch import nn
from modern.models.custom_cnn import CustomCNN
from torch.utils.data import DataLoader, TensorDataset, random_split

# Sets device to GPU if available, otherwise uses CPU
device = torch.device("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")

# Code to train the model using a set of training data and labels
def train(train_in, train_out, epochs=25, path="modern/model_weights.pt", force_train=False, fold_info=None):
    # Load model if weights available
    model = CustomCNN(classes=43).to(device)
    if Path(path).exists() and not force_train:
        model.load_state_dict(torch.load(path, map_location=device))
        print(f"Loaded model weights from {path}")
        return model

    # Splits the training data into training and validation sets, with 80% of the data used for training and 20% used for validation
    train_in = torch.as_tensor(train_in, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
    train_out = torch.as_tensor(train_out, dtype=torch.long)
    dataset = TensorDataset(train_in, train_out)
    train_size, val_size = int(0.8 * len(dataset)), len(dataset) - int(0.8 * len(dataset))
    train_subset, val_subset = random_split(dataset, [train_size, val_size], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(train_subset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_subset, batch_size=128, shuffle=False)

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
    folds, position = fold_info if fold_info else ("", 0)
    with tqdm(total=epochs * (len(train_loader) + len(val_loader)), desc=f"Training Progress (Fold {position}/{folds})", unit="batch", position=position, leave=False) as pbar:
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

                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({"Epoch": epoch + 1, "Loss": loss.item(), "Phase": "Training"})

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

                    # Update progress bar
                    pbar.update(1)
                    pbar.set_postfix({"Epoch": epoch + 1, "Loss": loss.item(), "Phase": "Validation"})


            # Keep track of the best model weights and accuracy during training
            if val_accuracy > best_accuracy:
                best_accuracy = val_accuracy
                best_weights = copy.deepcopy(model.state_dict())

    # Save the best model weights to a file for later use when training complete
    # torch.save(best_weights, path)
    return model

# Predicts the output of the model given an input tensor
def predict(model, input):
    input = torch.as_tensor(input, dtype=torch.float32)
    # If the input is a batch of images (4D tensor), permute the dimensions to match the expected input shape for the model
    if input.ndim == 4:
        input, batch = input.permute(0, 3, 1, 2), True
    # If the input is a single image (3D tensor), add a batch dimension to make it a 4D tensor
    else:
        input, batch = input.permute(2, 0, 1).unsqueeze(0), False
    
    input = input.to(device) / 255.0
    model.eval()
    with torch.no_grad():
        scores = model(input)
    return scores if batch else scores.squeeze(0)