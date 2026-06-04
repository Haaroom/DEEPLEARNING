from datasets import load_dataset
from collections import Counter 
from keras.layers import TextVectorization,Embedding
from keras import layers,Input,Model
import keras 
import warnings
#loading the data set 
def load_data():
    data = load_dataset("ag_news")
    train_text = data['train']['text']
    train_label = data['train']['label']
    test_text = data['test']['text']
    test_label = data['test']['label']
    return train_text, train_label, test_text, test_label
train_text,train_label,test_text,text_label = load_data()
#checking distribution 
Counter(train_label)
#word map 
label_map = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}
print(label_map[train_label[0]])
#checking sequences 
lengths = [ len(text.split()) for text in train_text]
print(min(lengths))
print(max(lengths))
print(sum(lengths)/len(lengths))
#vectorizers
vectorizer = TextVectorization(max_tokens=10000,output_mode='int',output_sequence_length=50)
tokens=vectorizer.adapt(train_text)
#embedding
embedding=Embedding(input_dim=10000,output_dim=64)
embedded=embedding(tokens)
#Token and positional encoding 
class TokenAndPositionalEncoding:
    def __init__(self,max_len,vocab_size,embed_dim):
        super().__init__()
        self.token_embedding = layers.Embedding(
            input_dim=vocab_size,
            output_dim=embed_dim
        )
        self.position_embedding = layers.Embedding(
            input_dim=max_len,
            output_dim=embed_dim
        )
    def call(self,x):
        seq_len = keras.ops.shape(x)[-1]
        positions = keras.ops.arange(
            start=0,
            stop=seq_len,
            step=1
        )
        token_embeddings = self.token_embedding(x)
        position_embeddings = self.position_embedding(
            positions
        )
        return token_embeddings + position_embeddings
class TransformerEncoder(layers.Layer):
    def __init__(
        self,
        embed_dim,
        num_heads,
        ff_dim,
        dropout_rate=0.1
    ):
        super().__init__()
        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )
        self.ffn = keras.Sequential([
            layers.Dense(
                ff_dim,
                activation="relu"
            ),
            layers.Dense(
                embed_dim
            )
        ])
        self.layernorm1 = layers.LayerNormalization(
            epsilon=1e-6
        )
        self.layernorm2 = layers.LayerNormalization(
            epsilon=1e-6
        )
        self.dropout1 = layers.Dropout(
            dropout_rate
        )
        self.dropout2 = layers.Dropout(
            dropout_rate
        )
    def call(self,inputs,training=False):
        attn_output=self.attention(inputs,inputs)
        attn_output=self.dropout1(attn_output,training=training)
        out1=self.layernorm1(inputs+attn_output)
        ffn_output=self.ffn(out1)
        ffn_output=self.droupout2(ffn_output,training=training)
        return self.layernorm2(out1+ffn_output)
#hyper paramters 
VOCAB_SIZE = 20000
MAX_LEN = 150

EMBED_DIM = 64
NUM_HEADS = 4
FF_DIM = 128
#model
inputs = Input(
    shape=(1,),
    dtype="string"
)
x=vectorizer(inputs)
x=TokenAndPositionalEncoding(MAX_LEN,VOCAB_SIZE,EMBED_DIM)(x)
x=TransformerEncoder(EMBED_DIM,NUM_HEADS,FF_DIM)(x)
x = layers.GlobalAveragePooling1D()(x)
x=layers.Dropout(0.2)(x)
x=layers.Dense(128,activation="relu")(x)
x=layers.Dropout(0.2)(x)
output_layer=layers.Dense(4,activation="softmax")
model=Model(inputs,output_layer)
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()



