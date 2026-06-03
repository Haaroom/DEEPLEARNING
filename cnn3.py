from keras.preprocessing import image_dataset_from_directory
from keras import layers,Sequential,models,Input
# Load the dataset
dataset=image_dataset_from_directory("C:/Users/HP/Desktop/Deep Learning/dataset",image_size=(224,224),batch_size=32)
# Build the model
model = models.Sequential()

# Block 1
model.add(layers.Conv2D(32, (3, 3), activation="relu", input_shape=(224, 224, 3)))
model.add(layers.BatchNormalization()) # Stabilizes learning early on
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.2))          # Prevents over-reliance on specific features

# Block 2
model.add(layers.Conv2D(64, (3, 3), activation="relu"))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.2))

# Block 3
model.add(layers.Conv2D(128, (3, 3), activation="relu"))
model.add(layers.BatchNormalization())
model.add(layers.MaxPooling2D((2, 2)))
model.add(layers.Dropout(0.3))          # Slightly higher dropout for deeper layers

# Classifier
model.add(layers.Flatten())
model.add(layers.Dense(128, activation="relu"))
model.add(layers.BatchNormalization()) # Normalizes internal dense activations
model.add(layers.Dropout(0.5))          # Common to use 0.5 dropout in dense layers
model.add(layers.Dense(1, activation="sigmoid"))

model.summary()
#compile the model 
model.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
# Train the model
model.fit(dataset,epochs=10)
# using functional API 
Input = Input(shape=(224, 224, 3))
x= layers.Conv2D(32, (3, 3), activation="relu")(Input)
x= layers.BatchNormalization()(x)
x= layers.MaxPooling2D((2, 2))(x)
x= layers.Dropout(0.2)(x)
x= layers.Conv2D(64, (3, 3), activation="relu")(x)
x= layers.BatchNormalization()(x)
x= layers.MaxPooling2D((2, 2))(x)
x= layers.Dropout(0.2)(x)
x= layers.Conv2D(128, (3, 3), activation="relu")(x)
x= layers.BatchNormalization()(x)
x= layers.MaxPooling2D((2, 2))(x)
x= layers.Dropout(0.3)(x)
x= layers.Flatten()(x)
x= layers.Dense(128, activation="relu")(x)
x= layers.BatchNormalization()(x)
x=layers.Dropout(0.5)(x)
Output = layers.Dense(1, activation="sigmoid")(x)
model2 = models.Model(inputs=Input, outputs=Output)
model2.compile(optimizer="adam",loss="binary_crossentropy",metrics=["accuracy"])
model2.summary()
model2.fit(dataset,epochs=10)

