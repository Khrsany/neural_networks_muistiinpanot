# neuroverkot luento 2

## Standardointi

ennen mallin kouluttamista, arvot muunnetaan yhteiseen mittakaavaan.

**KAAVA** --> `x uusi = (x - keskiarvo)/keskihajonta`

> **Keskiarvo ja keskihajonta lasketaan vain training-datasta.** Samoja arvoja käytetään validation- ja testidatan standardointiin.

Asuntoesimerkissä myös hinta skaalataan. Mallin tavoite on `hinta / 100 000`. Saat MAE:n takaisin dollareiksi laskemalla `MAE * 100 000`.

```py
model = Sequential([
   Input(shape=(8,)),
   Dense(64, activation='relu'),
   Dense(64, activation='relu'),
   Dense(1)            # Regressio: yksi lukuarvo, ei aktivaatiofunktiota
])

model.compile(
   optimizer='adam',   # optimointialgoritmi, Päivittää painot ja biasit
   loss='mse',         # Ennustevirheiden neliöiden keskiarvo. malli yrittää pienentää koulutuksessa.
   metrics=['mae']     # mittari, Ennustevirheiden itseisarvojen keskiarvo
)
```

## Grafical monitoring

sillä seurataan neuroverkon oppimista kuvaajasta. seuraamme kaks asiaa:

- **training loss**: paljonko malli tekee virheitä training datassa.
- **validation loss**: paljonko malli tekee virheitä uudella datalla.

### Overfitting

malli on oppinut harjoitusdatan yksityiskohtia liikaa, ei osaa soveltaa uutta dataa.

esim. training loss pienenee, mutta validation loss kasvaa.

### underfitting

malli ei ole oppinut tarpeeksi hyvin.

Esim. training loss ja validation loss jäävät molemmat korkeiksi.

```py
history = model.fit(
    x_train,
    y_train,
    epochs=500,
    batch_size=32,
    validation_data=(x_val, y_val),  # Seurataan myös validation-dataa
    verbose=0                        # Ei tulosteta jokaisen epochin tietoja
)

# history tallentaa koulutuksen tulokset
plt.plot(                            #piirtää kuvaajan
    history.history['loss'][10:],
    label='train loss'               # Harjoitusdatan virhe
)

plt.plot(                            #piirtää kuvaajan
    history.history['val_loss'][10:],
    label='val loss'                 # Validation-datan virhe
)

plt.legend()
plt.xlabel('Epoch')
plt.ylabel('Loss')
```

## Vurheiden mittaus:

### 1. MAE (mean absulute error)

itseis arvojen keskiarvo esim.

| oikea arvo | ennuste | virheen suuruus |
| --- | --- | --- |
| 10 | 12 | 2 |
| 20 | 17 | 3 |

`MAE = (2+3)/2 = 2.5`

### 2. MSE (mean squared error)

neljöiden keskiarvo esim.

`(2^2 + 3^2)/2 = 6.5`

- Regressio → MSE tai MAE
- Binääriluokittelu → Sigmoid + Binary Crossentropy
- Moniluokittelu → Softmax + Categorical Crossentropy

> **Lisäksi:** MSE korostaa suuria virheitä enemmän kuin MAE.

## Regularization

menetelmä jolla yritetään vähentää overfitting:

### 1. L2 regularisointi

estää painojen kasvua liikaa mallissa, lisäämällä suurista painoista rangaistus loss funktioon

```py
from keras.regularizers import l2

model = Sequential([
    Input(shape=(8,)),
    Dense(64, activation='relu',
          kernel_regularizer=l2(0.01)),  # L2 rankaisee suurista painoista
    Dense(64, activation='relu',
          kernel_regularizer=l2(0.01)),
    Dense(1)
])
```

### 2. dropout

neuroverkko jättää randomisti osan outputeista pois. jotta verkko ei luota vain muutamaan neuroniin

```py
from keras.layers import Dropout

model = Sequential([
    Input(shape=(8,)),
    Dense(64, activation='relu'),
    Dropout(0.2),                 # Pudottaa 20 % ulostuloista koulutuksessa
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(1)
])
```

### 3. batch normalization

Ensin kerroksen ulostulot standardoidaan. Jokaiselle piirteelle lasketaan oma keskiarvo ja varianssi batchista. Sitten tulos kerrotaan opittavalla `gamma`-arvolla ja siihen lisätään opittava `beta`.

`y = gamma * (x - keskiarvo) / sqrt(varianssi + epsilon) + beta`

`epsilon` on pieni luku, joka pitää jakajan nollaa suurempana.

### 4. early stopping

Koulutus lopetetaan, kun validation loss ei ole parantunut `patience`-asetuksen verran. Esim. `patience=10` odottaa 10 epookkia peräkkäin ilman parannusta.

```py
from keras.callbacks import EarlyStopping

# Seurataan validation lossia.
# Odotetaan 10 epochia ilman parannusta.
early_stopping = EarlyStopping(
    monitor='val_loss',        # seurataan val loss
    patience=10                # oroteaab 10 epochia ilman parannusta ennen pysäytystä
)

model.fit(
    x_train_full,
    y_train_full,
    epochs=500,                 # Enimmäismäärä, voi loppua aiemmin
    batch_size=32,
    validation_split=0.2,       # 20 % koulutukseen annetusta datasta validointiin
    callbacks=[early_stopping]  # Ottaa automaattisen pysäytyksen käyttöön
)
```

## Baseline

yksinkertainen vertailutaso, johon neuroverkon tulokset verrataan.
