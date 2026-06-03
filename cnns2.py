from keras.models import Sequential 
from keras.layers import Dense, Conv2D,MaxPooling2D,Input,Flatten,BatchNormalization,Activation,Add
#basic model
model1 = Sequential([
Conv2D((32,(3,3)),activation="relu",input_shape=(64,64,3)),
MaxPooling2D((2,2)),
Conv2D((64,(3,3)),activation="relu")
MaxPooling2D((2,2)),
Flatten(),
Dense(128,activation="relu"),
Dense(10,activation="softmax")
])
model1.compile(optimizer="adam",loss="categorical_crossentropy",metrics=['accuracy'])
model1.summary()
#vgg like model 
model2=Sequential([
    Conv2D(64,(3,3),activation="relu",input_shape=(64,64,3)),
    Conv2D(64,(3,3),activation="relu"),
    MaxPooling2D((2,2)),
    Conv2D(128,(3,3),activation="relu"),
    Conv2D(128,(3,3),activation="relu"),
    MaxPooling2D((2,2)),
    Conv2D(256,(3,3),activation="relu"),
    Conv2D(256,(3,3),activation="relu"),
    MaxPooling2D((2,2)),
    Flatten(),
    Dense(512,activation="relu"),
    Dense(512,activation="relu"),
])
model2.compile(optimizer="adam",loss="categorical_crossentropy",metrics=['accuracy'])
model2.summary()
#res net implementation 
def residual_block(x,filters,kernel_size=3,stride=1):
    shortcut=x
    x=Conv2D(filters,kernel_size,strides=stride,padding='same')(x)
    x=BatchNormalization()(x)
    x=Activation("relu")(x)
    x=Conv2D(filters,kernel_size,strides=1,padding='same')(x)
    x=BatchNormalization()(x)
    x=Add([x,shortcut])
    x=Activation("relu")(x)
    return x
input=Input(shape=(64,64,3))
x=Conv2D(64,(7,7),strides=2,padding='same')(input)
x=BatchNormalization()(x)
x=Activation('relu')
x=residual_block(x,64)(x)
x=residual_block(x,64)(x)
x=Flatten()(x)
outputs=Dense(10,activation="softmax")(x)









