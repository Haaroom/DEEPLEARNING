from keras.datasets import mnist 
from keras.models import Model
from keras.layers import Dense,Input
import numpy as np 
#loading data
(x_train, _), (x_test, _) = mnist.load_data()
#normalizing data
x_train = x_train.astype('float32') / 255.
x_test = x_test.astype('float32') / 255.
#flattening data
x_train = x_train.reshape((len(x_train), np.prod(x_train.shape[1:])))
x_test = x_test.reshape((len(x_test), np.prod(x_test.shape[1:])))
#encoder 
input_img = Input(shape=(784,))

x = Dense(128, activation="relu")(input_img)
x = Dense(64, activation="relu")(x)
x = Dense(32, activation="relu")(x)
#bottleneck 
latent = Dense(16, activation="relu")(x)
#decoder 
x = Dense(32, activation="relu")(latent)
x = Dense(64, activation="relu")(x)
x = Dense(128, activation="relu")(x)
#output layer
output = Dense(784, activation="sigmoid")(x)
#creating model 
Autoencoder=Model(input_img , output )
#compiling model
Autoencoder.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
Autoencoder.summary()
#getting dimensions of 
print(Autoencoder.layers[0].get_weights()[0].shape)
print(Autoencoder.layers[0].get_weights()[0].min())
#encoder 
Encoder=Model(input_img , latent )
Encoder.summary()
compressed = Encoder.predict(x_train)
print(compressed.shape)
#decoder
latent_input = Input(shape=(16,))
x = Autoencoder.layers[4](latent_input)
x = Autoencoder.layers[5](x)
x = Autoencoder.layers[6](x)
output = Autoencoder.layers[7](x)
Decoder = Model(latent_input, output)
Decoder.summary()
decompressed = Decoder.predict(compressed)