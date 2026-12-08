# Neuroverkot – laskukaavat ja koeharjoitukset

[1. Dense ja batchit](#1-dense-ja-batchit) · [2. Standardointi ja virheet](#2-standardointi-ja-virheet) · [3. CNN:n mitat ja parametrit](#3-cnnn-mitat-ja-parametrit)

Laske ensin koodista paperilla. Avaa malliratkaisu, kun haluat tarkistaa välivaiheet.

## 1. Dense ja batchit

| Laske | Kaava |
| --- | --- |
| Skaalattu pikseli | `x / 255` |
| One-hot, `K` luokkaa | `v[j] = 1`, kun `j = luokka`, muuten `0`. Keras-indeksi alkaa nollasta. |
| Flatten | `(B, d1, d2, …) → (B, d1 * d2 * …)` |
| Dense | `(B, n_in) → (B, n_out)` |
| Dense-parametrit | `n_in * n_out + n_out = (n_in + 1) * n_out`. Jos `use_bias=False`, käytä `n_in * n_out`. |
| Painotettu summa | `z = w1*x1 + … + wn*xn + b` |
| ReLU | `max(0, z)` |
| Sigmoid | `1 / (1 + exp(-z))` |
| Softmax | `p[i] = exp(z[i]) / sum(exp(z[j]))`, summa yli kaikkien luokkien |
| Batchit per epoch | `K_batch = ceil(N / B)` |
| Viimeisen batchin koko | `N - (K_batch - 1) * B`, kun `N > 0` |
| Batchit yhteensä | `K_batch * epochien määrä` |
| Accuracy prosentteina | `100 * oikein / kaikki` |

`N` = koulutushavaintojen määrä, `B` = batch-koko. `ceil` pyöristää ylöspäin. Inputissa ja Flattenissa on 0 parametria.

### Harjoitus 1 – kuvaluokittelija

```python
model = keras.Sequential([
    keras.Input(shape=(28, 28)),
    keras.layers.Flatten(),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# x_train.shape == (1000, 28, 28)
model.fit(x_train / 255.0, keras.utils.to_categorical(y_train, 10),
          batch_size=64, epochs=3)
```

1. Skaalaa pikseliarvo `128` ja kirjoita one-hot-vektori luokalle `3`.
2. Laske normaalin ja viimeisen batchin muodot Flattenin ja kummankin Densen jälkeen.
3. Laske kummankin Densen parametrimäärä sekä summa.
4. Laske batchit yhdessä epochissa ja kaikissa kolmessa sekä viimeisen batchin koko. Mitä viimeisen batchin koolle käy, jos kuvia onkin `960`?
5. Testissä `90` ennustetta sadasta osuu oikein. Laske accuracy.
6. Laske `z`, ReLU ja sigmoid, kun `x = [2, -1]`, `w = [0.5, 2]` ja `b = 0.5`. Laske erikseen Softmax kolmelle logitille `[0, ln(2), 0]`.

<details>
<summary>Malliratkaisu 1</summary>

1. `128 / 255 ≈ 0,502`. Luokka 3 → `[0, 0, 0, 1, 0, 0, 0, 0, 0, 0]`.
2. `28 * 28 = 784`. Normaalin batchin muodot ovat `(64, 784) → (64, 64) → (64, 10)`. Viimeisessä batchissa ne ovat `(40, 784) → (40, 64) → (40, 10)`.
3. `(784 + 1) * 64 = 50 240` ja `(64 + 1) * 10 = 650`. Yhteensä `50 890`.
4. `ceil(1000 / 64) = 16`. Kolme epochia → `16 * 3 = 48`. Viimeinen batch → `1000 - 15 * 64 = 40`. Jos `N = 960`, batchit ovat tasan täysiä: `ceil(960 / 64) = 15` ja `960 - 14 * 64 = 64`.
5. `100 * 90 / 100 = 90 %`.
6. `z = 0,5 * 2 + 2 * (-1) + 0,5 = -0,5`. `ReLU(-0,5) = 0`. `sigmoid(-0,5) = 1 / (1 + exp(0,5)) ≈ 0,378`. Softmaxissa osoittajat ovat `[1, 2, 1]` ja nimittäjä on `4`, joten `p = [0,25; 0,50; 0,25]`.

**Opettajan MNIST-malli vertailuksi** · `(784 + 1) * 128 + (128 + 1) * 10 = 101 770`.

</details>

Lähde · [Luento 1, Fully connected neural networks](https://github.com/kopuj/neuralNetworks/blob/master/Fully_connected.ipynb)

## 2. Standardointi ja virheet

### Kaavat

| Laske | Kaava |
| --- | --- |
| Training-keskiarvo | `μ = sum(x_train) / N`, erikseen jokaiselle piirteelle |
| Training-keskihajonta | `σ = sqrt(sum((x_train - μ)^2) / N)` |
| Standardoitu arvo | `(x - μ) / σ`. Käytä trainingin `μ`:ta ja `σ`:ta kaikille jaoille. |
| Ennustevirhe | `e = ennuste - oikea arvo` |
| MAE | `sum(abs(e)) / N` |
| MSE | `sum(e^2) / N` |
| BCE yhdelle havainnolle | `-ln(p)`, kun oikea luokka on `1`. `-ln(1 - p)`, kun se on `0`. `p` = todennäköisyys luokalle 1. |
| CCE yhdelle havainnolle | `-ln(p_oikea)`, kun oikea luokka on one-hot-koodattu. |
| Batchin BCE tai CCE | `havaintokohtaisten lossien summa / N` |
| Mean baseline | `vakioennuste = sum(y_train) / N`. Jos koulutus käyttää `train + val` -joukkoa, laske vakio siitä. |
| L2 | `rangaistus = λ * sum(w^2)` ja `loss = ennusteiden loss + rangaistusten summa` |
| Dropout | `odotettu nollattujen määrä = p * aktivaatioiden määrä` |
| BatchNormalization | `y = γ * (x - μ_batch) / sqrt(σ_batch^2 + ε) + β`. Koulutettavia `γ`- ja `β`-arvoja on kaksi per piirre yhteensä. |

`N` tarkoittaa kulloinkin kaavassa käytettävien havaintojen määrää. `ln` on luonnollinen logaritmi.

### Harjoitus 2 – asuntojen hintojen ennustaminen

```python
mean = x_train.mean(axis=0)
std = x_train.std(axis=0)
x_train_z = (x_train - mean) / std
x_val_z = (x_val - mean) / std
x_test_z = (x_test - mean) / std

model = keras.Sequential([
    keras.Input(shape=(8,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(1),
])
model.compile(optimizer="adam", loss="mse", metrics=["mae"])

# 380 train, 100 validation, 120 test
model.fit(x_train_z, y_train, batch_size=32, epochs=500,
          validation_data=(x_val_z, y_val))
```

1. Yhden piirteen training-arvot pienessä laskunäytteessä ovat `[8, 8, 12, 12]`. Laske `μ` ja `σ` sekä standardoidut arvot validation-arvolle `9` ja testiarvolle `14`.
2. Laske kerrosten parametrit ja summa. Laske batchit per epoch, viimeisen batchin koko ja batchit yhteensä.
3. Tosiarvot ovat `[10, 20]` ja ennusteet `[12, 17]`. Laske MAE ja MSE. Jos erillisessä ajossa `test_mae = 0.25` ja kohdearvot oli jaettu `100 000`:lla, laske MAE dollareina.
4. Opetusjoukon kohdearvojen keskiarvo on `12`. Laske vakioennusteen MAE samoille kahdelle tosiarvolle.
5. Oletetaan, että MSE on `6,5` ja yhden regularisoitavan painoryhmän ainoat painot ovat `2` ja `-3`. Laske loss, kun `l2(0.01)`. Montako 64 aktivaatioarvosta `Dropout(0.2)` nollaa keskimäärin?
6. Jos `480` havaintoa annetaan `fit`-kutsulle käyttäen `validation_split=0.2`, laske training- ja validation-määrät. Jos paras `val_loss` nähtiin epochilla `12` ja seuraavat epochit eivät paranna sitä, mihin `EarlyStopping(patience=10)` pysähtyy?
7. Laske BCE, kun oikeat luokat ovat `[1, 0]` ja ennustetut luokan 1 todennäköisyydet `[0.8, 0.3]`. Laske CCE, kun todennäköisyydet kahden havainnon oikeille luokille ovat `[0.8, 0.5]`.

<details>
<summary>Malliratkaisu 2</summary>

1. `μ = (8 + 8 + 12 + 12) / 4 = 10`. `σ = sqrt((4 + 4 + 4 + 4) / 4) = 2`. Validation `(9 - 10) / 2 = -0,5` ja test `(14 - 10) / 2 = 2`.
2. `(8 + 1) * 64 = 576`, `(64 + 1) * 64 = 4 160` ja `(64 + 1) * 1 = 65`. Yhteensä `4 801`. `ceil(380 / 32) = 12`, `380 - 11 * 32 = 28` ja `500 * 12 = 6 000`.
3. Virheet ovat `[2, -3]`. `MAE = (2 + 3) / 2 = 2,5`. `MSE = (4 + 9) / 2 = 6,5`. Dollareina `0,25 * 100 000 = 25 000`.
4. `MAE = (abs(12 - 10) + abs(12 - 20)) / 2 = (2 + 8) / 2 = 5`.
5. `L2 = 0,01 * (2^2 + (-3)^2) = 0,13`. Kokonaisloss `6,5 + 0,13 = 6,63`. Dropoutissa `64 * 0,2 = 12,8` keskimäärin.
6. `480 * 0,2 = 96` validointiin ja `480 - 96 = 384` koulutukseen. Epochit `13–22` ovat 10 peräkkäistä epochia ilman parannusta → pysähtyy epochin `22` jälkeen.
7. `BCE = (-ln(0,8) - ln(0,7)) / 2 ≈ 0,290`. `CCE = (-ln(0,8) - ln(0,5)) / 2 ≈ 0,458`.

**BatchNormalization-pikalasku** · 64 piirrettä → `2 * 64 = 128` koulutettavaa parametria. Kun `x = 3`, `μ_batch = 2`, `σ_batch^2 = 0,99`, `ε = 0,01`, `γ = 2` ja `β = 1`, tulos on `2 * (3 - 2) / sqrt(0,99 + 0,01) + 1 = 3`.

</details>

Lähde · [Luento 2, Graphical monitoring and overfitting](https://github.com/kopuj/neuralNetworks/blob/master/Graphical_monitoring.ipynb)

## 3. CNN:n mitat ja parametrit

| Laske | Kaava |
| --- | --- |
| Conv2D, `valid`, stride `1` | `uusi mitta = vanha mitta - suodattimen mitta + 1` |
| Conv2D tai pooling, `valid` | `uusi mitta = floor((vanha mitta - ikkunan mitta) / stride) + 1`, kun ikkuna mahtuu ja dilation on `1` |
| Conv2D, `same` | `uusi mitta = ceil(vanha mitta / stride)` |
| Conv2D:n lähtökanavat | `suodattimien määrä` |
| Conv2D-parametrit | `(korkeus * leveys * tulokanavat + 1) * suodattimien määrä`. Jätä `+ 1` pois, jos `use_bias=False`. |
| MaxPooling `2×2`, stride `2`, `valid` | `H_out = floor(H / 2)`, `W_out = floor(W / 2)`. Kanavat säilyvät. |
| Flatten-pituus | `H * W * C` |
| Kokonaisparametrit | `summa Conv2D- ja Dense-parametreista` tässä mallissa. Rescaling, MaxPooling, Flatten ja Dropout → `0`. |
| Kierto | `enimmäiskulma = abs(kerroin) * 360°`, kun RandomRotation saa yhden kertoimen |
| Zoom | `RandomZoom(0.2)` → korkeuden zoomauskertoimen väli `0,8–1,2` |

`floor` pyöristää alaspäin. Laske korkeus ja leveys erikseen. `C` tarkoittaa kanavien määrää.

### Harjoitus 3 – kokonainen CNN

```python
L = keras.layers
model = keras.Sequential([
    L.Input(shape=(31, 29, 3)),
    L.Rescaling(1 / 255),
    L.Conv2D(8, (3, 5), activation="relu"),
    L.MaxPooling2D((2, 2)),
    L.Conv2D(12, (3, 3), activation="relu"),
    L.MaxPooling2D((2, 2)),
    L.Flatten(),
    L.Dropout(0.2),
    L.Dense(16, activation="relu"),
    L.Dense(10, activation="softmax"),
])

model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])

# x.shape == (1500, 31, 29, 3), y.shape == (1500, 10)
model.fit(x, y, batch_size=32, epochs=10, validation_split=0.2)
```

1. Kirjoita **jokaisen kerroksen tulosmuoto yhdelle kuvalle**. Lisää lopuksi tavallisen ja viimeisen training-batchin koko tulostensoriin.
2. Laske painot ja biasit molemmille Conv2D- ja Dense-kerroksille. Laske koko mallin parametrimäärä.
3. Laske koulutus- ja validation-kuvien määrät, training-batchit per epoch, viimeinen training-batch ja kaikkien 10 epochin training-batchit.
4. Vaihda ensimmäiseksi konvoluutioksi `Conv2D(8, 3, strides=2, padding="same", use_bias=False)`. Laske vain sen lähtömuoto ja parametrit.
5. Yhdessä suodattimen ikkunassa arvot ovat `[1, 2; 3, 4]`, painot `[1, 0; -1, 2]` ja bias `-1`. Laske suodattimen painotettu summa ja ReLU. Laske lisäksi MaxPooling suoraan alkuperäiselle `2×2`-ikkunalle.
6. Laske `RandomRotation(0.1)`:n enimmäiskierto ja `RandomZoom(0.2)`:n kerroinväli.

<details>
<summary>Malliratkaisu 3</summary>

| Kerros | Lasku ja lähtömuoto yhdelle kuvalle | Painot + biasit |
| --- | --- | ---: |
| Input / Rescaling | `31 × 29 × 3` | 0 |
| Conv2D `8` | `(31 - 3 + 1) × (29 - 5 + 1) × 8 = 29 × 25 × 8` | `3 * 5 * 3 * 8 + 8 = 368` |
| MaxPooling | `floor(29/2) × floor(25/2) × 8 = 14 × 12 × 8` | 0 |
| Conv2D `12` | `(14 - 3 + 1) × (12 - 3 + 1) × 12 = 12 × 10 × 12` | `3 * 3 * 8 * 12 + 12 = 876` |
| MaxPooling | `6 × 5 × 12` | 0 |
| Flatten | `6 * 5 * 12 = 360` | 0 |
| Dropout | `360` | 0 |
| Dense `16` | `16` | `360 * 16 + 16 = 5 776` |
| Dense `10` | `10` | `16 * 10 + 10 = 170` |
| **Yhteensä** | | **7 190** |

3. `1500 * 0,2 = 300` kuvan validation-joukko, `1500 - 300 = 1200` koulutuskuvaa. `ceil(1200 / 32) = 38`, `1200 - 37 * 32 = 16` ja `38 * 10 = 380`. Lopputensorit ovat `(32, 10)` ja `(16, 10)`.
4. `ceil(31/2) × ceil(29/2) × 8 = 16 × 15 × 8`. Parametrit `3 * 3 * 3 * 8 = 216`.
5. `z = 1*1 + 2*0 + 3*(-1) + 4*2 - 1 = 5`. `ReLU(5) = 5`. MaxPooling `max(1, 2, 3, 4) = 4`.
6. `0,1 * 360° = 36°` kumpaankin suuntaan. Zoomauskerroin `[1 - 0,2; 1 + 0,2] = [0,8; 1,2]`.

**Opettajan CNN vertailuksi** · `32 × 32 × 3 → 30 × 30 × 32 → 15 × 15 × 32 → 13 × 13 × 64 → 6 × 6 × 64 → 2 304 → 64 → 10`. Parametrit `896 + 18 496 + 147 520 + 650 = 167 562`.

</details>

Lähde · [Luento 3, Convolutional neural networks](https://github.com/kopuj/neuralNetworks/blob/master/ConvNets.ipynb)
