from keras.datasets import mnist
from keras.layers import Dense, Input, Layer
from keras import Model
import tensorflow as tf
import numpy as np
(X_train, _), (X_test, _) = mnist.load_data()
X_train = X_train.astype("float32") / 255.0
X_test = X_test.astype("float32") / 255.0
X_train = X_train.reshape(-1, 784)
X_test = X_test.reshape(-1, 784)
print(X_train.shape) 
print(X_test.shape)   
class Sampling(Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
def build_vae(latent_dim=2):
    encoder_inputs = Input(shape=(784,), name="encoder_input")
    x = Dense(256, activation="relu")(encoder_inputs)
    x = Dense(128, activation="relu")(x)
    z_mean = Dense(latent_dim, name="z_mean")(x)
    z_log_var = Dense(latent_dim, name="z_log_var")(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = Model(
        encoder_inputs,
        [z_mean, z_log_var, z],
        name="encoder"
    )
    latent_inputs = Input(shape=(latent_dim,), name="latent_input")
    x = Dense(128, activation="relu")(latent_inputs)
    x = Dense(256, activation="relu")(x)
    decoder_outputs = Dense(
        784,
        activation="sigmoid"
    )(x)
    decoder = Model(
        latent_inputs,
        decoder_outputs,
        name="decoder"
    )
    z_mean, z_log_var, z = encoder(encoder_inputs)
    vae_outputs = decoder(z)
    vae = Model(
        encoder_inputs,
        vae_outputs,
        name="vae"
    )
    kl_loss = -0.5 * tf.reduce_mean(
        tf.reduce_sum(
            1 + z_log_var
            - tf.square(z_mean)
            - tf.exp(z_log_var),
            axis=1
        )
    )
    vae.add_loss(kl_loss)
    return vae, encoder, decoder
vae, encoder, decoder = build_vae(latent_dim=2)
vae.compile(
    optimizer="adam",
    loss="binary_crossentropy"
)
vae.summary()
history = vae.fit(
    X_train,
    X_train,
    epochs=20,
    batch_size=128,
    validation_data=(X_test, X_test)
)