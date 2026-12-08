# Neuroverkot luento 1

## luokittelu (classification)

valitsee mihin luokkaan havainto kuuluu:

- **binääriluokitteli**: valitsee kahdesta vaihtoehdosta yhden esim. kissa vai koira
- **moniluokittelu**: montaa vaihtoehtoa esim 0-9

## Regressio (Regression)

Regressiossa neuroverkko ennustaa lukuarvon, joka voi vaihdella jatkuvasti.

**MNIST** = Käsinkirjoitettujen numeroiden 0–9 luokitteluaineisto.

**Supervised learning** = opetetaan easimerkkeille, oikeat vastauksegt tiedetään jo.

## Datan esikäsittely

muutetaan data sopivaan muotoon ennen mallin koujlutusta.

### A) pikseliarvojen skaalaaminen:

tarkoitus on saada arvon 0-1 välillä. käyttämällä kaavaa luku/maksimilla.

```py
x_train = x_train / 255.0
x_test = x_test / 255.0
```

### B) ONE HOT koodaus:

kaikki 0 paitsi se numero mitä halutaan on 1. esim halutaa 3.

```text
1 2 3 4 5 6 7 8 9 10
0 0 1 0 0 0 0 0 0 0
```

```py
y_train = to_categorical(y_train, 10)
y_test = to_categorical(y_test, 10)
```

## Neuroverkon kolme kerros tyyppejä:

1. **INPUT layer** = ottaa vastaan alkuperäisen datan esim kuva.
2. **HIDDEN layer** = Käsittelee datan ja opii siitä tunnistamaan piirteitä.
3. **OUTPUT layer** = tuottaa lopullisen ennusteen .

**FLATTEN kerros** = muuttaa kaksiulotteinen taulun esim. 28x28 yksi ulotteiseen vektoriksi 784.

siellä ei ole koulutettuja painoja tai bisejä. eli paramitri määrä on 0.

**DENSE (fully conected layer)** = jokainen kerroksen neuroni saa kaikki edellisen neuronin syötteet.

painotettu summa: `z = w1x1 + w2x2...+ b`

## Aktivaatiofunktiot:

**ReLU** = palauttaa jos nega -> 0 jos postv -> saman numeon. käytetään piilokerroksessa.

**Sigmoid** = palauttaa arvon 0-1 välillä, sopii Binääriluokitteluun, jossa on 2 luokkaa,

`sigmoid(z)= 1/1+e^-z`

**Softmax** = muuttaa neuroonien ennusteet luokkien todennäköisyyksiksi esim.

kissa 0.80  
koira 0.20

todennäköiksen summa on aina 1 --> 0.80 + 0.20 = 1.0 sopii moniluokitteluun.

## Koulutetut parametrit

painot ja bijasit jotka malli voi muutta koulutuksen aikana.

KAAVA -->  `(syötteet + 1) * neornonien määrä`

jos on toinen paraetri sama juttu ja summataan molemmat parametrit

## tensori

Lukutaulukko, joka sisältää dataa.

**tensor muoto** = montako lukua joakisella ulottavuudella on ja mikä on taulukon koko.

```py
model = Sequential([                #rakentaa mallin jossa kerrokset on peräkkäin. 
    Input(shape=(28, 28)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])
```

**COMPIle** = määritetään koulutksen asetukset.

```py
model.compile(
    optimizer='rmsprop',              #algoritmi joka päivittää painoja ja biasit 
    loss='categorical_crossentropy',  #virhefunktio, mittää oikean ja väärän ennusteen ero
    metrics=['accuracy']              #mittarit jolla seurataan mallin suorituskykyä 
)
```

**FIT** = koulutetaan neuroverkko.

```py
model.fit(
    x_train,
    y_train,
    epochs=5,       #käydään opetusdata läpi 5 kertaa
    batch_size=32   #data käsitellään 32 kuvan osissa. 
)
```

**EVULATE** = testataan malli uusilla kuvilla jotka ei ole käytetty koulutuksessa,

```py
test_loss, test_acc = model.evaluate(x_test, y_test)
```

## koulutetut parametrit VS hyper parametrit

<table>
<tbody>
<tr><td>Malli oppii arvot koulutuksessa</td><td>Ohjelmoija valitsee asetukset</td></tr>
<tr><td>Painokertoimet (weights)</td><td>Neuronien määrä</td></tr>
<tr><td>Biasit</td><td>Kerrosten määrä</td></tr>
<tr><td>Muuttuvat koulutuksessa</td><td>Batch size, epochs, learning rate</td></tr>
</tbody>
</table>

## LASKUJEN PIKAMUISTIO – LUENTO 1

### 1. TENSORIN MUOTO (SHAPE)

(2,3) = 2 riviä, 3 saraketta.

### 2. FLATTEN

Kerro mitat keskenään.  
`(20,10) -> (200)`  
`(8,20,10) -> (8,200)`  
8 = batch-koko, se säilyy.

### 3. DENSE(N)

Tuottaa N lukua per havainto.  
`(8,200) -> Dense(16) -> (8,16)`

### 4. DENSE-PARAMETRIT

`KAAVA: (syötteet + 1) * neuronit`  
`+1 = bias`

`6 -> Dense(4) -> Dense(2)`  
`(6+1)*4 = 28`  
`(4+1)*2 = 10`  
**Yhteensä = 38 parametria.**

### 5. NEURONIN LASKU

```text
z = w1*x1 + w2*x2 + ... + b
ReLU(z) = max(0,z)
Sigmoid(z) = 1/(1+e^(-z))
```

### 6. BATCH JA EPOCH

**Batch** = havaintoja yhdessä erässä.  
**Epoch** = koko opetusdata kerran.

#### A) Batchien määrä yhdessä epochissa:

`Datan koko / batch size`  
**-> PYÖRISTÄ YLÖSPÄIN!**

`Esim. 1000 / 64 = 15,625 -> 16 batchia`

#### B) Batchien määrä kaikissa epookeissa:

`Batchien määrä * epochs`

`Esim. 16 * 3 = 48 batchia`

#### C) Viimeisen batchin koko:

`Datan koko - (täydet batchit * batch size)`

`Esim. 1000 - (15 * 64) = 40 havaintoa`

> **MUISTA:**
>
> 64 = havaintoa yhdessä batchissa,  
> EI batchien lukumäärä!

### 7. ACCURACY

`oikein ennustetut / kaikki * 100 %`  
`Esim. 90/100 * 100 % = 90 %`

### 8. NORMALISOINTI

`Pikseliarvo / 255`  
`Esim. 128/255 = 0,502`

## MUISTA ERITYISESTI:

- **FLATTEN** = kerro mitat
- **DENSE(N)** = N tulostetta
- **PARAMETRIT** = (syötteet+1)*neuronit
- **BATCH** = datan koko / batch size
- **EPOCHIT** = batchien määrä * epochs
- **VIIMEINEN** = data - täydet batchit * koko

> **Batch ei vaikuta parametrien määrään!**
