# Neuroverkot luento 5

## Token- ja sijaintivektorit

- **Token embedding** hakee kullekin tokenitunnukselle opittavan vektorin.
- **Positional embedding** hakee kullekin sijainnille opittavan vektorin ja lisää sen tokenivektoriin.
- **Padding** täyttää lyhyet tekstit nollilla. Maskilla voi jättää täytetyt paikat pois laskuista.
- **GlobalAveragePooling1D** laskee tokenivektoreiden keskiarvon piirre kerrallaan. Kun mukana on maski, vain oikeat tokenipaikat lasketaan mukaan.
- **Functional API** yhdistää Keras-kerrokset syötteestä tulokseen.

### IMDb-aineiston valmistelu

IMDb-arvostelut ovat valmiiksi tokenitunnuksia. `padding="post"` lisää nollat lyhyen tekstin loppuun. `truncating="pre"` säilyttää pitkästä tekstistä viimeiset 250 tokenia.

```python
import keras
from keras.datasets import imdb

max_features = 10_000
max_len = 250

(x_train, y_train), (x_test, y_test) = imdb.load_data(
    num_words=max_features
)

x_train = keras.utils.pad_sequences(
    x_train, maxlen=max_len, padding="post", truncating="pre"
)
x_test = keras.utils.pad_sequences(
    x_test, maxlen=max_len, padding="post", truncating="pre"
)
```

### Tokenin ja sijainnin yhdistäminen

Tokeni- ja sijaintivektorit ovat samanpituisia. Niiden summa on kunkin tokenipaikan uusi vektori.

**KAAVA** → `uusi vektori = tokenivektori + sijaintivektori`. Laske vastaavat kohdat yhteen. Esim. `[1, 2] + [3, 4] = [4, 6]`.

Parametreja on `(sanaston koko + paikkojen määrä) × vektorin pituus`. Tässä `(10 000 + 250) × 32 = 328 000`.

```python
from keras.layers import Layer, Embedding

class TokenAndPositionEmbedding(Layer):
    def __init__(self, seq_len, vocab_size, emb_dim):
        super().__init__()
        self.token_emb = Embedding(vocab_size, emb_dim)
        self.pos_emb = Embedding(seq_len, emb_dim)

    def call(self, token_ids):
        seq_len = keras.ops.shape(token_ids)[-1]
        positions = keras.ops.arange(seq_len)
        return self.token_emb(token_ids) + self.pos_emb(positions)
```

### Luokittelumalli ja Functional API

`(batch, 250) → (batch, 250, 32) → (batch, 32) → (batch, 1)`

`GlobalAveragePooling1D` laskee jokaiselle piirteelle `mukana olevien tokenien arvojen summa / mukana olevien tokenien määrä`. Esim. yhdessä piirteessä `[2, 4]` antaa keskiarvon `3`.

```python
from keras.layers import Input, Dense, GlobalAveragePooling1D, Dropout
from keras.models import Model

embed_dim = 32
inputs = Input(shape=(max_len,), dtype="int32")
valid_tokens = keras.ops.not_equal(inputs, 0)

x = TokenAndPositionEmbedding(max_len, max_features, embed_dim)(inputs)
x = GlobalAveragePooling1D()(x, mask=valid_tokens)
x = Dropout(0.5)(x)
outputs = Dense(1, activation="sigmoid")(x)

model = Model(inputs=inputs, outputs=outputs)
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
```

## Self-attention

Self-attention muodostaa jokaiselle tokenille uuden vektorin painottamalla saman tekstin tokenien tietoa.

| Vektori | Tehtävä |
| --- | --- |
| **Query (Q)** | Mitä tietoa tämä token etsii? |
| **Key (K)** | Millä perusteella tämä token vastaa kyselyyn? |
| **Value (V)** | Mitä tietoa tästä tokenista siirretään eteenpäin? |

Esimerkiksi lauseessa *Koira juoksi, koska se oli iloinen* sanan *se* kysely voi saada suuren painon sanan *koira* avaimelle. Tällöin sanan *koira* value-vektori vaikuttaa tavallista enemmän sanan *se* uuteen vektoriin.

1. Tehdään samasta embedding-taulukosta `X` kolme eri taulukkoa. Kerrotaan `X` aina omalla opittavalla painomatriisilla. Saadaan `Q = X × W_Q`, `K = X × W_K` ja `V = X × W_V`. Keras lisää myös biasit oletuksena.
2. Verrataan jokaista kyselyä avaimiin. Lasketaan pistetulot `QKᵀ / √d_k`, missä `d_k` on yhden pään avainvektorin alkioiden määrä. Esim. kun `d_k = 16`, jaetaan pistetulot neljällä.
3. Softmax tekee kunkin kyselyn sallituista pistetuloista painot. Painojen summa on 1.
4. Kerrotaan jokainen value-vektori omalla painollaan ja summataan. Esim. `0.75 × [2, 0] + 0.25 × [0, 4] = [1.5, 1]`.

**Koko lasku lyhyesti** → `attention = softmax(QKᵀ / √d_k) × V`

### Multi-head attention

Useat attention-päät tekevät laskun rinnakkain. Tulokset liitetään yhteen ja projisoidaan ulostuloon. Tässä mallissa on 2 päätä ja jokaisen pään Q- ja K-vektorissa on `32 // 2 = 16` lukua.

Parametrilaskussa päät tuottavat yhteensä `2 × 16 = 32` lukua jokaiselle Q-, K- ja V-projektiolle. Jokaisen projektion parametrimäärä on `(32 + 1) × 32 = 1 056`. Kun mukaan lisätään yhtä suuri ulostuloprojektio, saadaan `4 × 1 056 = 4 224`.

Sekä kysely että value tulevat samasta `x`-tensorista. Keras käyttää toista `x`:ää myös key-syötteenä, kun key jätetään pois. Attention-maskilla ohitetaan täytetyt avainpaikat, ja pooling-maskilla ohitetaan täytetyt kyselypaikat.

```python
from keras.layers import MultiHeadAttention

num_heads = 2
key_dim = embed_dim // num_heads

inputs = Input(shape=(max_len,), dtype="int32")
valid_tokens = keras.ops.not_equal(inputs, 0)
valid_keys = keras.ops.expand_dims(valid_tokens, axis=1)
x = TokenAndPositionEmbedding(max_len, max_features, embed_dim)(inputs)

attention_output, attention_scores = MultiHeadAttention(
    num_heads=num_heads,
    key_dim=key_dim,
)(
    x, x,
    attention_mask=valid_keys,
    return_attention_scores=True,
)

x = GlobalAveragePooling1D()(attention_output, mask=valid_tokens)
x = Dropout(0.5)(x)
outputs = Dense(1, activation="sigmoid")(x)

att_model = Model(inputs=inputs, outputs=outputs)
att_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)
att_model.fit(x_train, y_train, epochs=5, batch_size=32)
```

## Attention-painot lämpökartalla

Attention-painojen muoto on `(batch, päät, kyselypaikat, avainpaikat)`. Kerasin palauttamat painot ovat softmaxin jälkeisiä arvoja. Lämpökartan rivi on kyselytoken ja sarake avaintoken. Leikkaus `[:n, :n]` valitsee ensimmäiset `n` riviä ja saraketta.

```python
import matplotlib.pyplot as plt

# Mallit käyttävät samoja koulutettuja embedding- ja attention-painoja.
score_model = Model(
    inputs=att_model.inputs,
    outputs=[attention_output, attention_scores],
)
sample = x_train[:1]
_, scores = score_model.predict(sample, verbose=0)

# Valitaan toisen pään painot ja enintään 60 tokenia ilman täytetunnuksia.
n = min(60, int((sample[0] != 0).sum()))
head_scores = scores[0, 1, :n, :n]

# IMDb:n sanastoindekseihin on lisätty kolme.
id_to_word = {idx + 3: word for word, idx in imdb.get_word_index().items()}
id_to_word.update({0: "<PAD>", 1: "<START>", 2: "<UNK>"})
tokens = [id_to_word.get(int(idx), "?") for idx in sample[0, :n]]

fig, ax = plt.subplots(figsize=(10, 10))
image = ax.imshow(head_scores, cmap="viridis")
ax.set_xticks(range(n), labels=tokens, rotation=90)
ax.set_yticks(range(n), labels=tokens)
ax.set_xlabel("Avain (K)")
ax.set_ylabel("Kysely (Q)")
fig.colorbar(image, ax=ax)
fig.tight_layout()
plt.show()
```

[Luentomateriaali · Positional embedding and self-attention](https://github.com/kopuj/neuralNetworks/blob/master/Attention.ipynb) · [Keras · MultiHeadAttention](https://keras.io/api/layers/attention_layers/multi_head_attention/) · [Keras · IMDb](https://keras.io/api/datasets/imdb/) · [Keras · GlobalAveragePooling1D](https://keras.io/api/layers/pooling_layers/global_average_pooling1d/)
