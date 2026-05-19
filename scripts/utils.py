import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import timm
from transformers import AutoModel, AutoTokenizer
import numpy as np
from tqdm import tqdm
import torchmetrics
from functools import partial


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class CaloriePredictionModel(nn.Module):
    def __init__(
        self,
        text_model_name="bert-base-uncased",
        image_model_name="tf_efficientnet_b0",
        embedding_dim=256,
    ):
        super().__init__()

        self.embedding_dim = embedding_dim

        self.text_encoder = AutoModel.from_pretrained(text_model_name)

        self.image_encoder = timm.create_model(
            image_model_name, pretrained=True, num_classes=0
        )

        text_hidden_size = self.text_encoder.config.hidden_size
        image_features = self.image_encoder.num_features

        self.text_projection = nn.Linear(text_hidden_size, embedding_dim)
        self.image_projection = nn.Linear(image_features, embedding_dim)

        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim * 2, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.LayerNorm(embedding_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(embedding_dim // 2, 1),
        )

    def forward(self, images, text_inputs):
        text_features = self.text_encoder(**text_inputs).last_hidden_state[:, 0, :]
        image_features = self.image_encoder(images)

        text_emb = self.text_projection(text_features)
        image_emb = self.image_projection(image_features)

        fused_emb = torch.cat([text_emb, image_emb], dim=1)

        predictions = self.classifier(fused_emb)

        return predictions


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    total_loss = 0

    pbar = tqdm(dataloader, desc="Training")

    for images, text_inputs, targets in pbar:
        images = images.to(device)
        text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
        targets = targets.to(device).unsqueeze(1)

        optimizer.zero_grad()

        predictions = model(images, text_inputs)

        loss = criterion(predictions, targets)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    avg_loss = total_loss / len(dataloader)
    return avg_loss


def validate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_predictions = []
    all_targets = []

    with torch.no_grad():
        for images, text_inputs, targets in tqdm(dataloader, desc="Validation"):
            images = images.to(device)
            text_inputs = {k: v.to(device) for k, v in text_inputs.items()}
            targets = targets.to(device).unsqueeze(1)

            predictions = model(images, text_inputs)

            loss = criterion(predictions, targets)
            total_loss += loss.item()

            all_predictions.append(predictions.cpu())
            all_targets.append(targets.cpu())

    avg_loss = total_loss / len(dataloader)

    all_predictions = torch.cat(all_predictions)
    all_targets = torch.cat(all_targets)

    all_predictions = torch.expm1(all_predictions)
    all_targets = torch.expm1(all_targets)
    mae = torch.mean(torch.abs(all_predictions - all_targets)).item()

    return avg_loss, mae


def train(model, train_loader, test_loader, config):
    model = model.to(config.DEVICE)

    criterion = nn.HuberLoss(delta=50.0)

    optimizer = AdamW(
        [
            {"params": model.text_encoder.parameters(), "lr": config.TEXT_LR},
            {"params": model.image_encoder.parameters(), "lr": config.IMAGE_LR},
            {"params": model.text_projection.parameters(), "lr": config.CLASSIFIER_LR},
            {"params": model.image_projection.parameters(), "lr": config.CLASSIFIER_LR},
            {"params": model.classifier.parameters(), "lr": config.CLASSIFIER_LR},
        ],
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3, min_lr=1e-6
    )
    best_mae = float("inf")

    print(f"Обучение на устройстве: {config.DEVICE}")
    print(f"Количество эпох: {config.EPOCHS}")
    print(f"Weight Decay: {config.WEIGHT_DECAY}")
    print(f"Dropout: 0.15")
    print("=" * 60)

    for epoch in range(config.EPOCHS):
        print(f"\nЭпоха {epoch + 1}/{config.EPOCHS}")

        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, config.DEVICE
        )
        val_loss, val_mae = validate(model, test_loader, criterion, config.DEVICE)
        scheduler.step(val_mae)
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"Learning Rate: {current_lr:.2e}")

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val MAE: {val_mae:.4f}")

        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"✓ Модель сохранена! Лучший MAE: {best_mae:.4f}")

    print("=" * 60)
    print(f"Обучение завершено! Лучший MAE на test: {best_mae:.4f}")
    print(f"Целевой MAE < 50: {'✓ ДОСТИГНУТ' if best_mae < 50 else '✗ НЕ ДОСТИГНУТ'}")

    return best_mae
