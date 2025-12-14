import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

PICTURE_SIZE = 48
BATCH_SIZE = 128

def get_data_generators():
    datagen_train = ImageDataGenerator(rescale=1./255)
    datagen_test  = ImageDataGenerator(rescale=1./255)

    train_set = datagen_train.flow_from_directory(
        'Data/FER-2013/train',
        target_size=(PICTURE_SIZE, PICTURE_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=True
    )

    test_set = datagen_test.flow_from_directory(
        'Data/FER-2013/test',
        target_size=(PICTURE_SIZE, PICTURE_SIZE),
        color_mode="grayscale",
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        shuffle=False
    )

    return train_set, test_set