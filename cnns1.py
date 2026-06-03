from tensorflow.keras.datasets import fashion_mnist
from keras.models import Sequential 
from keras.layers import Dense, Conv2D,MaxPooling2D,Input,Flatten
from keras.utils import to_categorical
# load the dataset
(X_train, y_train), (X_test, y_test) = fashion_mnist.load_data()
# reshape dataset to have a single channel
X_train = X_train/255.0
X_test = X_test/255.0
X_train=X_train.reshape(-1, 28, 28, 1)
X_test=X_test.reshape(-1, 28, 28, 1)
y_train = to_categorical(y_train)
y_test = to_categorical(y_test)
# create model
model = Sequential()
model.add(Input(shape=(28,28,1)))
model.add(Conv2D(32,(5,5),strides=(1,1), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2),strides=(2,2)))
model.add(Conv2D(16,(5,5),strides=(1,1), activation='relu'))
model.add(MaxPooling2D(pool_size=(2,2),strides=(2,2)))
model.add(Flatten())
model.add(Dense(100, activation='relu'))
model.add(Dense(10, activation='softmax'))
# Compile model
model.compile(optimizer='adam',loss='categorical_crossentropy', metrics=['accuracy'])
# Fit the model
model.fit(X_train,y_train,validation_data=(X_test,y_test), epochs=10, batch_size=200,verbose=2)
# evaluate the model
scores = model.evaluate(X_test, y_test)