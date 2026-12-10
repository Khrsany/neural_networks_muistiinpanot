# Neuroverkot luento 3

## CNN(convolution neural networks)

neuroverkko joka sopii kuvien tunnistamiseen ja käsittelyyn.

ottaa kuvasta pieniä alueita kuten reunoja, muotoja ja tunnistaa kuvan kun kuvassa on samat piirteet

`Input(shape=(32, 32, 3))` määrittää yhden värikuvan muodon. Kuvassa on 32 × 32 pikseliä ja 3 värikanavaa (RGB). Kymmenen kuvan batchin muoto on `(10, 32, 32, 3)`.

## RAKENNE:

1. `Input(shape=(32, 32, 3))` – alkuperäinen värikuva
2. `rescaling` – pikseliarvot välillä 0-1
3. `Conv2D(32)` – etsii kuvasta piirteitä
4. `MaxPooling2D` – pienentää kuvaesitystä
5. Toinen `Conv2D` ja `MaxPooling2D` etsivät uusia piirteitä ja pienentävät esitystä vielä kerran
6. `Flatten` – muuttaa yhden kuvan tiedot yhdeksi vektoriksi
7. `Dense(64)` – käsittelee piirteet
8. `Dense(10, softmax)` – antaa todennäköisyyden jokaiselle luokalle

```py
model = Sequential([
    Input(shape=(32, 32, 3)),               # 32x32 RGB-kuva

    Rescaling(scale=1./255),                # Pikselit 0-255 -> 0-1

    Conv2D(32, (3, 3), activation='relu'),  # 32 suodatinta, koko 3x3
    MaxPooling2D((2, 2)),                   # Pienentää kuvan mittoja

    Conv2D(64, (3, 3), activation='relu'),  # 64 suodatinta
    MaxPooling2D((2, 2)),

    Flatten(),                              # Muuttaa tiedot yhdeksi jonoksi

    Dense(64, activation='relu'),
    Dense(10, activation='softmax')         # 10 luokan todennäköisyydet
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',        # Moniluokittelu
    metrics=['accuracy']                    # Oikein ennustettujen osuus
)
```

## Conv2D:

se käyttää filter joka menee kuvan päälle ja etsii piirteitä.

esim kuva joko on 5x5 se tutkii 3x3 filterille ja filtteri liikkuu koko sen 5x5 kuvan läpi

```py
Input(shape=(32, 32, 3))
Conv2D(32, (3, 3))
```

**tensorimuodon kaava** → `uusi koko = vanha koko - suodattimen koko + 1`, kun `padding='valid'` ja `stride=1`. Laske korkeus ja leveys erikseen.  
Esim. `32 - 3 + 1 = 30`.

**parametrien kaava** → `(suodattimen korkeus × leveys × tulokanavat + 1) × suodattimien määrä`. `+ 1` on yhden suodattimen bias.  
Esim. `(3 × 3 × 3 + 1) × 32 = 896`.

## MaxPooling2D:

puolittaa edellisen kerroksen leveys ja koerkeus, jos luku on pariton pyöristää alas.

## Data Augmentation:

olemasta olevasta kuvasta tehdään vähän erillaisia verssioita.

esim. kääntää, pyörittää kuna jne... tämä auttaa vähentämään overfitting

```py
data_augmentation = Sequential([
    layers.RandomFlip("horizontal"),  # Kääntää kuvan vaakasuunnassa 50 %:n todennäköisyydellä
    layers.RandomRotation(0.1),       # Pyörittää satunnaisesti (enintään 36°)
    layers.RandomZoom(0.2)            # Zoomaa satunnaisesti enintään 20 %
])
```

## Data Augmentation ja Dropout yhdessä

```py
model = Sequential([
    layers.Input(shape=(32, 32, 3)),

    data_augmentation,  # Muokkaa harjoituskuvia satunnaisesti
    layers.Rescaling(scale=1./255),

    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    layers.Flatten(),

    layers.Dropout(0.2),  # Pudottaa 20 % ulostuloista koulutuksessa

    layers.Dense(64, activation='relu'),
    layers.Dense(10, activation='softmax')
])
```

Koulutettavat kerrokset:

✅ Conv2D → sisältää painot ja biasit
✅ Dense → sisältää painot ja biasit
Ei koulutettavia parametreja:

❌ MaxPooling2D → vain pienentää dataa
❌ Flatten → vain muuttaa datan muotoa
Muistisääntö:

Conv2D ja Dense oppivat, MaxPooling ja Flatten eivät opi. ✅
