import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
import albumentations as A
from albumentations.pytorch import ToTensorV2


class CalorieDataset(Dataset):
    def __init__(self, dataframe, tokenizer, transform=None, max_length=128):
        self.data = dataframe.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.transform = transform
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        dish_id = row["dish_id"]
        calories = row["total_calories"]
        ingredients_text = row["ingredients_text"]

        img_path = os.path.join("data", "images", str(dish_id), "rgb.png")

        image = Image.open(img_path).convert("RGB")
        image = np.array(image)

        if self.transform:
            image = self.transform(image=image)["image"]

        text_input = self.tokenizer(
            ingredients_text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        text_input = {k: v.squeeze(0) for k, v in text_input.items()}

        calories = np.log1p(calories)
        calories = torch.tensor(calories, dtype=torch.float32)

        return image, text_input, calories


def get_train_transforms(image_size=224):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.ShiftScaleRotate(
                shift_limit=0.05, scale_limit=0.05, rotate_limit=15, p=0.5
            ),
            A.HorizontalFlip(p=0.3),
            A.RandomBrightnessContrast(p=0.3),
            A.GaussNoise(var_limit=(10.0, 30.0), p=0.2),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def get_val_transforms(image_size=224):
    return A.Compose(
        [
            A.Resize(image_size, image_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ]
    )


def create_dataloaders(dish_df_processed, config):

    train_df = dish_df_processed[dish_df_processed["split"] == "train"].copy()
    test_df = dish_df_processed[dish_df_processed["split"] == "test"].copy()

    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
    # pin_memory = config.DEVICE == "cuda"
    pin_memory = str(config.DEVICE) == "cuda"

    train_dataset = CalorieDataset(
        train_df,
        tokenizer,
        transform=get_train_transforms(config.IMAGE_SIZE),
        max_length=128,
    )

    test_dataset = CalorieDataset(
        test_df,
        tokenizer,
        transform=get_val_transforms(config.IMAGE_SIZE),
        max_length=128,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_memory,
    )

    return train_loader, test_loader
