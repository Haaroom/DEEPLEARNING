import pandas as pd 
from  keras.models import Sequential
from keras.layers import Dense, Input
from sklearn.model_selection import train_test_split

# load the dataset
df = pd.read_csv(r'https://s3-api.us-geo.objectstorage.softlayer.net/cf-courses-data/CognitiveClass/DL0101EN/labs/data/concrete_data.csv')
# split into input (X) and output (Y) variables
X = df[df.columns[df.columns != 'Strength']] # all columns except Strength
Y = df['Strength'] # Strength column
# split into 67% for train and 33% for test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)
# create model
model = Sequential()
model.add(Dense(50, activation='relu'))
model.add(Dense(50, activation='relu'))
model.add(Dense(1))
# Compile model
model.compile(optimizer='adam',loss='mean_squared_error', metrics=['accuracy'])
# Fit the model
model.fit(X_train, Y_train, epochs=150, batch_size=10)
# evaluate the model
scores = model.evaluate(X_test, Y_test)
print("\n%s: %.2f%%" % (model.metrics_names[1], scores[1]*100))
