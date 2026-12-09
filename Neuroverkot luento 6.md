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

Attention laskee kyselyjen ja avainten väliset pistetulot, skaalaa ne avainvektorin pituudella ja muuntaa ne softmaxilla painoiksi. Painotetulla summalla yhdistetään value-vektorien tietoa.

- **Padding mask** estää täytetunnuksia/paddingit vaikuttamasta tulokseen.
- **Causal mask** estää decoderia käyttämästä tulevien tokenien tietoa. Näin mallin on ennustettava seuraava token aiemman kontekstin perusteella. EI TIEDÄ TULEVAISUUTTA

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

Esimerkiksi syöte `this movie is` saa tavoitteeksi `movie is amazing`. Malli oppii ennustamaan jokaisesta syötteen kohdasta sitä seuraavan tokenin.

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
        if num_heads <= 0 or embed_dim % num_heads != 0:
            raise ValueError("embed_dim-arvon on oltava jaollinen positiivisella num_heads-arvolla.")

        self.attention = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim // num_heads,
        )
        self.dense_proj = keras.Sequential([
            layers.Dense(latent_dim, activation="relu"),
            layers.Dense(embed_dim),
        ])
        self.layernorm_1 = layers.LayerNormalization()
        self.layernorm_2 = layers.LayerNormalization()
        self.supports_masking = True

    def call(self, inputs, mask=None):
        causal_mask = ops.cast(
            self.get_causal_attention_mask(inputs),
            "bool",
        )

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
```

`num_heads` kertoo rinnakkaisten attention-päiden määrän. Tässä `key_dim` on yhden pään avainvektorin koko. Esimerkiksi `embed_dim=32` ja `num_heads=2` tarkoittavat 16 ulottuvuutta päätä kohti.

## Seuraavan tokenin näytteistäminen

Kielimalli tuottaa kullekin mahdolliselle tokenille todennäköisyyden. **Temperature** säätää näytteistämisen satunnaisuutta:

- `temperature < 1` tekee jakaumasta terävämmän ja valinnoista ennustettavampia.
- `temperature > 1` tasoittaa jakaumaa ja lisää valintojen vaihtelua.
- `temperature = 1` säilyttää alkuperäisen jakauman.

Seuraava funktio ottaa syötteeksi yhden tokenijoukon todennäköisyydet, esimerkiksi mallin viimeisen aikapaikan ennusteet.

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

[Keras · MultiHeadAttention](https://keras.io/api/layers/attention_layers/multi_head_attention/) · [Keras · LayerNormalization](https://keras.io/api/layers/normalization_layers/layer_normalization/)
