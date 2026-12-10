# Neuroverkot luento 6

## Transformer-arkkitehtuuri

Transformer on neuroverkkoarkkitehtuuri, jota käytetään erityisesti tekstin ja muiden peräkkäisten syötteiden käsittelyyn. Se hyödyntää attention-mekanismia, jonka avulla malli voi yhdistää toisiinsa liittyviä kohtia syötteestä.

Alkuperäisessä Transformer-arkkitehtuurissa on kaksi osaa:

1. **Encoder** käsittelee syötteen ja muodostaa siitä esityksen, jossa huomioidaan eri kohtien väliset yhteydet. Encoder sopii esimerkiksi tekstin luokitteluun.
2. **Decoder** tuottaa tulostetta askel kerrallaan. Kielimallissa se ennustaa seuraavaa tokenia aiempien tokenien perusteella.

Kaikki Transformer-mallit eivät sisällä molempia osia: esimerkiksi BERT-tyyppiset mallit käyttävät encoderia ja GPT-tyyppiset mallit decoderia.

Transformer-lohkoissa käytetään usein myös seuraavia osia:

- **Embedding** muuntaa tokenit vektoreiksi. Sijaintivektori voi lisäksi ilmaista tokenien järjestyksen.
- **Dense-kerrokset** käsittelevät attentionin tuottamaa esitystä.
- **Residual connection** lisää kerroksen syötteen sen tuottamaan tulokseen.
- **Layer normalization** normalisoi aktivaatioita ja voi helpottaa verkon kouluttamista.

## Self-attention ja maskit

Self-attention muodostaa jokaiselle tokenille uuden esityksen huomioimalla saman sekvenssin muita tokeneita.

| Vektori | Tehtävä |
| --- | --- |
| **Query (Q)** | Kuvaa, mitä tietoa token etsii. |
| **Key (K)** | Kuvaa, millä perusteella tokenin tietoa voidaan hakea. |
| **Value (V)** | Sisältää tiedon, jota token välittää eteenpäin. |

Attention laskee kyselyjen ja avainten pistetulot ja jakaa ne luvulla `√d_k`. `d_k` on yhden pään avainvektorin alkioiden määrä. Softmax muuttaa tulokset painoiksi. Lopuksi lasketaan value-vektorien painotettu summa.

- **Padding mask** estää täytetunnuksia/paddingit vaikuttamasta tulokseen.
- **Causal mask** estää decoderia näkemästä tulevia tokeneita. Kun kysely on paikassa `i` ja avain paikassa `j`, avain on sallittu, jos `i >= j`. Paikka 2 näkee siis paikat 0, 1 ja 2.
- Kun molemmat maskit ovat käytössä, attention käyttää paikkaa vain, jos kumpikin maski sallii sen.

## Transformer-encoder tekstin luokittelussa

1. Laske `x = tokenivektori + sijaintivektori` jokaiselle tokenille. Padding-maskissa `token_id != 0` tarkoittaa oikeaa tokenia.
2. Laske self-attention ja lisää alkuperäinen syöte. Normalisoi summa → `a = LayerNorm(x + attention(x))`.
3. Aja `a` kahden Dense-kerroksen läpi. Ensimmäinen käyttää ReLUa ja antaa 64 lukua. Toinen palauttaa vektorin 32 luvun mittaan. Lisää vielä `a` ja normalisoi → `tulos = LayerNorm(a + Dense-kerrosten tulos)`.
4. `GlobalAveragePooling1D` laskee keskiarvon oikeista tokenipaikoista piirre kerrallaan. Sen jälkeen tulevat Dropout ja yksi sigmoid-neuroni, joka antaa positiivisen arvostelun todennäköisyyden.

Esim. yhden tekstin muodot ovat `(250, 32) → encoder (250, 32) → pooling (32,) → sigmoid (1,)`.

**LayerNorm** laskee keskiarvon ja varianssin yhden tokenivektorin luvuista. `gamma` ja `beta` ovat opittavat arvot.

`y = gamma * (x - keskiarvo) / sqrt(varianssi + epsilon) + beta`

## Transformer-decoder tekstin tuottamisessa

Decoderin koulutuksessa syöte ja tavoite muodostetaan siirtämällä tokenijonoa yhden paikan verran:

```python
def prepare_lm_dataset(text_batch):
    # text_vectorization on aiemmin sovitettu koulutusteksteihin.
    token_sequences = text_vectorization(text_batch)

    inputs = token_sequences[:, :-1]
    targets = token_sequences[:, 1:]
    return inputs, targets

lm_dataset = dataset.map(prepare_lm_dataset)
```

Esimerkiksi syöte `this movie is` saa tavoitteeksi `movie is amazing`. Malli oppii ennustamaan jokaisesta syötteen kohdasta sitä seuraavan tokenin. Jos alkuperäisessä jonossa on 100 tokenipaikkaa, sekä syöte että tavoite ovat 99 paikkaa pitkiä.

**Ulostulo** → `Dense(sanaston koko, activation="softmax")`. Opettajan mallissa jokainen tokenipaikka saa 5 000 todennäköisyyttä. Jaa jokaisen sanastotunnuksen `exp(z)` kaikkien sanastotunnusten `exp(z)`-arvojen summalla.

**Loss** → `sparse_categorical_crossentropy`, koska oikea token annetaan kokonaislukutunnuksena. Yhden tokenin loss on `-ln(p_oikea)`. Esim. jos oikean tokenin todennäköisyys on `0.8`, loss on noin `0.223`.

## Transformer-decoder-lohko

Alla oleva Keras-kerros toteuttaa yhden decoder-lohkon. Se yhdistää causal maskin mahdolliseen padding maskiin, tekee self-attention-laskun ja käsittelee tulosta Dense-kerroksilla.

```python
import keras
from keras import layers, ops


class TransformerDecoder(layers.Layer):
    def __init__(self, embed_dim, latent_dim, num_heads, **kwargs):
        super().__init__(**kwargs)

        if embed_dim <= 0 or latent_dim <= 0:
            raise ValueError("embed_dim- ja latent_dim-arvojen on oltava positiivisia.")
        if num_heads <= 0:
            raise ValueError("num_heads-arvon on oltava positiivinen.")

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim,
        )
        self.dense_proj = keras.Sequential([
            layers.Dense(latent_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        causal_mask = self.get_causal_attention_mask(inputs)

        if mask is not None:
            padding_mask = ops.expand_dims(ops.cast(mask, "bool"), axis=1)
            attention_mask = ops.logical_and(padding_mask, causal_mask)
        else:
            attention_mask = causal_mask

        attention_output = self.attention(
            query=inputs,
            value=inputs,
            key=inputs,
            attention_mask=attention_mask,
        )
        out_1 = self.layernorm_1(inputs + attention_output)
        proj_output = self.dense_proj(out_1)
        return self.layernorm_2(out_1 + proj_output)

    def get_causal_attention_mask(self, inputs):
        length = ops.shape(inputs)[1]
        positions = ops.arange(length)
        query_positions = positions[:, None]
        key_positions = positions[None, :]
        return ops.expand_dims(query_positions >= key_positions, axis=0)
```

`num_heads` kertoo attention-päiden määrän. `key_dim` kertoo, montako lukua on yhden pään Q- ja K-vektorissa. Opettajan luennon 6 decoder käyttää `embed_dim=64`, `num_heads=4` ja `key_dim=64`. Jokaisessa päässä on siis 64 lukua. Luennon 5 mallissa käytettiin asetusta `key_dim=embed_dim // num_heads`.

## Seuraavan tokenin näytteistäminen

Kielimalli tuottaa kullekin mahdolliselle tokenille todennäköisyyden. **Temperature** säätää näytteistämisen satunnaisuutta:

- `temperature < 1` tekee jakaumasta terävämmän ja valinnoista ennustettavampia.
- `temperature > 1` tasoittaa jakaumaa ja lisää valintojen vaihtelua.
- `temperature = 1` säilyttää alkuperäisen jakauman.

**KAAVA** → `p_uusi[i] = p[i]^(1/T) / sum(p[j]^(1/T))`, missä `T` on temperature. Summa lasketaan koko sanaston yli. Esim. `[0.8, 0.2]` ja `T=2` antavat `[2/3, 1/3]`.

Jos jonossa on `n` oikeaa tokenia ja padding on lopussa, ota ennuste indeksistä `n - 1`. Anna sen paikan todennäköisyydet alla olevalle funktiolle. Funktio arpoo seuraavan tokenin uuden jakauman mukaan.

```python
import numpy as np


def sample_next(probabilities, temperature=1.0):
    probabilities = np.asarray(probabilities, dtype="float64")

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature-arvon on oltava äärellinen ja positiivinen.")
    if probabilities.ndim != 1 or probabilities.size == 0:
        raise ValueError("probabilities-arvon on oltava yksiulotteinen, ei-tyhjä taulukko.")
    if not np.all(np.isfinite(probabilities)):
        raise ValueError("probabilities-arvon on sisällettävä vain äärellisiä lukuja.")
    if np.any(probabilities < 0) or not np.any(probabilities > 0):
        raise ValueError("probabilities-arvon on sisällettävä vähintään yksi positiivinen todennäköisyys.")

    positive = probabilities > 0
    log_probs = np.full_like(probabilities, -np.inf)
    log_probs[positive] = np.log(probabilities[positive]) / temperature

    # Vähennys parantaa numeerista vakautta ennen eksponentointia.
    adjusted = np.exp(log_probs - np.max(log_probs))
    adjusted /= adjusted.sum()
    return np.random.choice(probabilities.size, p=adjusted)
```

## Muista

- **Encoder** käsittelee syötteen; **decoder** tuottaa tulostetta.
- **Padding mask** ohittaa täytetunnukset; **causal mask** estää tulevien tokenien näkemisen.
- **Self-attention** painottaa sekvenssin eri kohtien tietoa.
- Decoder ennustaa seuraavaa tokenia siirrettyjen syöte- ja tavoitejonojen avulla.
- **Temperature** muuttaa tokenien näytteistämisen satunnaisuutta.

[Luentomateriaali · Transformer](https://github.com/kopuj/neuralNetworks/blob/master/Transformer.ipynb) · [Keras · MultiHeadAttention](https://keras.io/api/layers/attention_layers/multi_head_attention/) · [Keras · LayerNormalization](https://keras.io/api/layers/normalization_layers/layer_normalization/)
