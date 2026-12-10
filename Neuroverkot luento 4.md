# Neuroverkot luento 4

## Tekstin esikäsittely

| Vaihe | Mitä tapahtuu? | Esimerkki |
| --- | --- | --- |
| Standardointi | Teksti yhtenäistetään, esimerkiksi muuttamalla kirjaimet pieniksi ja poistamalla välimerkit. | `"Koira juoksi." → "koira juoksi"` |
| Tokenisointi | Teksti pilkotaan tokeneiksi. Tässä esimerkissä tokenit ovat sanoja. | `["koira", "juoksi"]` |
| Vektorointi | Tokenit esitetään kokonaislukutunnuksina tai koko teksti yhtenä vektorina. | `[7, 42]` tai multi-hot-vektori |
| Embedding | Embedding-kerros hakee jokaiselle tokenitunnukselle opittavan vektorin. | `7 → [0.1, 0.4, 0.7]` |

### Bag-of-Words ja Multi-Hot
Molemmat muuttavat tekstin numeroiksi.

Multi-Hot kertoo vain, esiintyykö sana tekstissä:

Sanasto: ["koira", "kissa", "juoksi"]

Teksti: "koira juoksi"

Tulos: [1, 0, 1]

Bag-of-Words kertoo lisäksi, kuinka monta kertaa sana esiintyy:

Teksti: "koira koira juoksi"

Tulos: [2, 0, 1]

Ero:

Multi-Hot = sana esiintyy vai ei (0 tai 1)
Bag-of-Words = montako kertaa sana esiintyy
Molemmissa sanojen järjestys katoaa.

### Bag-of-words ja multi-hot

Multi-hot-vektori kertoo, mitkä sanaston tokenit esiintyvät tekstissä. Jokaisessa kohdassa on `1`, jos kyseinen token esiintyy, ja muuten `0`. Sanajärjestys ja esiintymiskerrat jäävät pois. Esimerkiksi sanastolla `["koira", "kissa", "juoksi"]` teksti `"koira juoksi"` antaa vektorin `[1, 0, 1]`.
Bag-of-words = tapa muuttaa teksti numeroiksi. sanajärjestys katoaa.malli näkee vain mikä sana esiintyy.
Koodissa `train_ds` sisältää erissä koulutustekstit ja niiden luokat.

```python
from keras.layers import TextVectorization

max_tokens = 10_000
train_texts = train_ds.map(lambda text, label: text)

bow_vectorizer = TextVectorization(
    max_tokens=max_tokens,
    output_mode="multi_hot",
)
bow_vectorizer.adapt(train_texts)

train_ds_bow = train_ds.map(
    lambda text, label: (bow_vectorizer(text), label)
)
```

### Kokonaislukutunnukset embedding-mallille

`output_mode="int"` säilyttää tokenien järjestyksen. Lyhyet tekstit täydennetään nollilla ja pitkät katkaistaan 250 tokenipaikkaan. Tässä sanastossa `0` on täytetunnus ja `1` tuntemattoman tokenin tunnus. Molemmat sisältyvät `max_tokens`-rajaan.

```python
sequence_length = 250

vectorization_layer = TextVectorization(
    max_tokens=max_tokens,
    output_mode="int",
    output_sequence_length=sequence_length,
)
vectorization_layer.adapt(train_texts)

train_ds_int = train_ds.map(
    lambda text, label: (vectorization_layer(text), label)
)
```

## Embedding-neuroverkko

Yksi teksti muuttuu muodoissa `(250,) → (250, 64) → (16_000,)`. Embedding antaa 64 lukua tokenipaikkaa kohti ja `Reshape` yhdistää ne yhdeksi vektoriksi. Sigmoid tuottaa todennäköisyyden positiiviselle arvostelulle, kun sen luokkatunnus on `1`.

```python
from keras.models import Sequential
from keras.layers import Input, Embedding, Reshape, Dense, Dropout

embed_dim = 64

model = Sequential([
    Input(shape=(sequence_length,), dtype="int32"),
    Embedding(max_tokens, embed_dim, name="word_embedding"),
    Reshape((sequence_length * embed_dim,)),
    Dropout(0.5),
    Dense(32, activation="relu"),
    Dropout(0.5),
    Dense(1, activation="sigmoid"),
])

model.compile(
    loss="binary_crossentropy",
    optimizer="rmsprop",
    metrics=["accuracy"],
)
model.fit(train_ds_int, epochs=10)
```

### Embeddingin parametrien määrä

**KAAVA** → `sanaston koko × embedding-vektorin pituus`

Tässä on `10 000 × 64 = 640 000` opittavaa lukua. Jokaisella tokenilla on taulukossa oma 64 luvun rivi.

`10 000 × 64` laskee koko embedding-taulukon parametrit. `250 × 64 = 16 000` on yhden tekstin vektorin pituus `Reshape`-kerroksen jälkeen.

## Kosinisamankaltaisuus

Kosinisamankaltaisuus vertaa kahden nollasta poikkeavan vektorin suuntia.

```text
cos(u, v) = (u · v) / (||u|| * ||v||)
```

- **1** tarkoittaa samaa suuntaa.
- **0** tarkoittaa kohtisuoria vektoreita.
- **−1** tarkoittaa vastakkaisia suuntia.

### Samankaltaisten sanojen haku

Haetaan sanasto ja sitä vastaavat embedding-vektorit koulutetusta mallista. Haussa ohitetaan täytetunnus, tuntematon token sekä hakusana itse.

```python
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

vocabulary = vectorization_layer.get_vocabulary()
word_index = {word: idx for idx, word in enumerate(vocabulary)}
embedding_weights = model.get_layer("word_embedding").get_weights()[0]

def find_similar_words(target_word, top_n=10):
    target_idx = word_index.get(target_word)
    if target_idx is None or target_idx < 2:
        return []

    candidate_ids = np.arange(2, len(vocabulary))
    candidate_ids = candidate_ids[candidate_ids != target_idx]
    if candidate_ids.size == 0 or top_n <= 0:
        return []

    similarities = cosine_similarity(
        embedding_weights[candidate_ids],
        embedding_weights[target_idx:target_idx + 1],
    ).ravel()

    best_ids = candidate_ids[np.argsort(-similarities)[:top_n]]
    return [vocabulary[idx] for idx in best_ids]
```

[Luentomateriaali · Text preprocessing and word vectors](https://github.com/kopuj/neuralNetworks/blob/master/Text_preprocessing.ipynb) · [Keras · TextVectorization](https://keras.io/api/layers/preprocessing_layers/text/text_vectorization/)
