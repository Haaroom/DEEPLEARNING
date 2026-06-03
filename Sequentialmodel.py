from keras.models import Sequential 
from keras.layers import Dense,Input
kernel_initializer = ['zeroes','he_normal','glorot_uniform']
for i in range(3):
    model = Sequential([
    Input(shape=(100,)),
    Dense(64, activation='relu', kernel_initializer=kernel_initializer[i]),
    Dense(32, activation='relu', kernel_initializer=kernel_initializer[i]),
    Dense(1, activation='sigmoid')
])  
    print(kernel_initializer[i])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    a=model.layers[0].get_weights()
    a.shape
    a.min()
    a.max()
    a.mean()
    model = Sequential([
    Input(shape=(100,)),
    Dense(64, activation='linear', kernel_initializer=kernel_initializer[i]),
    Dense(32, activation='linear', kernel_initializer=kernel_initializer[i]),
    Dense(1, activation='softmax')
])  
    print(kernel_initializer[i])
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    model.summary()
    a=model.layers[0].get_weights()
    a.shape
    a.min()
    a.max()
    a.mean()
    
