from keras.datasets import imdb
from keras.models import Sequential
from keras.layers import Dense, LSTM, Embedding,GRU 
from keras.preprocessing.sequence import pad_sequences

(X_train,y_train),(X_test,y_test)=imdb.load_data(num_words=10000)

X_train = pad_sequences(X_train,maxlen=200)
X_test = pad_sequences(X_test,maxlen=200)

model1 = Sequential([
    Embedding(10000,32),
    LSTM(64),
    Dense(1,activation="sigmoid")
])

model1.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

history = model1.fit(
    X_train,
    y_train,
    epochs=10,
    validation_split=0.2
)

model1.evaluate(X_test,y_test)
#gru 
model2= Sequential([
    Embedding(10000,32),
    GRU(64),
    Dense(1,activation="sigmoid")
])

model2.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)
history2 = model2.fit(
    X_train,
    y_train,
    epochs=10,
    validation_split=0.2
)
