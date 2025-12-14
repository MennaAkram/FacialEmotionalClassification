from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Dense, Dropout, Flatten,
    Conv2D, BatchNormalization, Activation, MaxPooling2D
)

def build_model(no_of_classes=7):
    model = Sequential([

        Conv2D(64, (3,3), padding='same', input_shape=(48,48,1)),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(128, (5,5), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(512, (3,3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Conv2D(512, (3,3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2,2)),
        Dropout(0.25),

        Flatten(),

        Dense(256),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.25),

        Dense(512),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.25),

        Dense(no_of_classes, activation='softmax')
    ])

    return model