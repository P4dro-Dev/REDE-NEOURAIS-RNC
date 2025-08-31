import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import numpy as np

# Configurações do modelo
image_height, image_width = 128, 128
num_channels = 3
num_classes = 3

# Construção do modelo RNC
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(image_height, image_width, num_channels)),
    MaxPooling2D((2, 2)),
    
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Conv2D(128, (3, 3), activation='relu'),
    MaxPooling2D((2, 2)),
    
    Flatten(),
    
    Dense(128, activation='relu'),
    Dropout(0.5),
    
    Dense(num_classes, activation='softmax')
])

# Compilação do modelo
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

# Geração e carregamento de dados (simulado)
# OBS: Substitua 'path_to_your_dataset/' pelo caminho real do seu dataset
# O dataset deve estar em subpastas: path_to_your_dataset/banana/, path_to_your_dataset/apple/, etc.
try:
    datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        validation_split=0.2
    )

    train_generator = datagen.flow_from_directory(
        'path_to_your_dataset/',
        target_size=(image_height, image_width),
        batch_size=32,
        class_mode='categorical',
        subset='training'
    )

    validation_generator = datagen.flow_from_directory(
        'path_to_your_dataset/',
        target_size=(image_height, image_width),
        batch_size=32,
        class_mode='categorical',
        subset='validation'
    )

    # Treinamento do modelo
    epochs = 20
    history = model.fit(
        train_generator,
        steps_per_epoch=train_generator.samples // train_generator.batch_size,
        epochs=epochs,
        validation_data=validation_generator,
        validation_steps=validation_generator.samples // validation_generator.batch_size
    )

    # Avaliação do modelo
    test_generator = datagen.flow_from_directory(
        'path_to_your_dataset/',
        target_size=(image_height, image_width),
        batch_size=32,
        class_mode='categorical'
    )

    loss, accuracy = model.evaluate(test_generator, steps=test_generator.samples // test_generator.batch_size)
    print(f"Acurácia do modelo nos dados de teste: {accuracy:.4f}")

except FileNotFoundError:
    print("Erro: O caminho para o dataset não foi encontrado.")
    print("Substitua 'path_to_your_dataset/' pelo caminho real do seu diretório de imagens.")
    print("A estrutura de diretórios deve ser: 'caminho/do/dataset/classe1', 'caminho/do/dataset/classe2', etc.")
    
except Exception as e:
    print(f"Ocorreu um erro: {e}")