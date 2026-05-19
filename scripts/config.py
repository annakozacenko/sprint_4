import torch


class Config:
    DATA_PATH = "data/"
    DISH_CSV = "data/dish.csv"
    INGREDIENTS_CSV = "data/ingredients.csv"
    IMAGES_PATH = "data/images/"
    MODEL_SAVE_PATH = "models/best_model.pth"

    TEXT_MODEL_NAME = "bert-base-uncased"
    IMAGE_MODEL_NAME = "tf_efficientnet_b0"
    EMBEDDING_DIM = 256

    BATCH_SIZE = 4
    EPOCHS = 25
    NUM_WORKERS = 0
    WEIGHT_DECAY = 0.005

    TEXT_LR = 1e-5
    IMAGE_LR = 1e-4
    CLASSIFIER_LR = 1e-3

    IMAGE_SIZE = 224

    if torch.cuda.is_available():
        DEVICE = torch.device("cuda")
    elif torch.backends.mps.is_available():
        DEVICE = torch.device("mps")
    else:
        DEVICE = torch.device("cpu")

    SEED = 42
