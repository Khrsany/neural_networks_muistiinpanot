# ⚡ PIKAKERTAUS ENNEN KOETTA

**Neuroverkot · luennot 1–6** | Kun tehtävässä on kokonainen malli, kirjoita jokaiselle kerrokselle kaksi asiaa: **mitä siitä tulee ulos** ja **montako lukua se oppii**.

| Mitä pitää laskea? | Kaava paperille | Muista |
|---|---|---|
| Dense-parametrit | (syötteet + 1) × neuronit | Yksi bias eli vakiotermi per neuroni. |
| Batchit yhdessä epochissa | koulutushavainnot / batch-koko, pyöristä ylös | Viimeinen vajaa erä lasketaan mukaan. |
| Accuracy / MAE | oikein / kaikki · MAE = itseisarvovirheiden keskiarvo | Accuracy prosentteina: kerro osuus sadalla. |
| Conv2D-parametrit | (ikkunan korkeus × leveys × tulokanavat + 1) × suodattimet | Suodattimien määrä antaa lähtökanavat. |
| Kuvan korkeus tai leveys | `valid`: (mitta − ikkuna) / askel, pyöristä alas ja lisää 1 · `same`: mitta / askel, pyöristä ylös | Laske molemmat suunnat erikseen. |
| Flatten | korkeus × leveys × kanavat | Batch-koko jää kertolaskun ulkopuolelle. |
| Embedding | sanaston koko × vektorin leveys | Opittu paikkataulukko lisää enimmäispituus × leveys parametria. |
| Attention yhdelle kysyjälle | pistetulot → jaa avaimen leveyden neliöjuurella → softmax → painotettu summa | Vertaa avaimia, yhdistä arvoja. |
| Dekooderin maski | sallittu = aito avain **ja** sen paikka ≤ kysyjän paikka | Nykyinen token saa näkyä. |

**Siirry luentoon** · [1 Dense](#l1) · [2 Koulutuksen seuranta](#l2) · [3 CNN](#l3) · [4 Teksti](#l4) · [5 Attention](#l5) · [6 Transformer](#l6) · [Harjoitukset](#tehtavat) · [Ratkaisut](#ratkaisut)

**Lukuavain.** Muoto `(2, 3, 4)` kertoo, että batchissa eli erässä on 2 näytettä ja kummassakin 3 paikkaa, joissa on 4 lukua. `None` batchin kohdalla tarkoittaa, että erän koko voi vaihdella. Alla olevat pienet numerot ja koeharjoitukset ovat itse laadittuja. Opettajan mallien luvut on merkitty erikseen.

<a name="l1"></a>

## 1 · Fully connected – mitä Dense oppii?

### Dense-kerroksen muoto ja parametrimäärä

**Milloin?** Kun näet `Dense(8)` ja kysytään kerroksen ulostuloa, painoja tai biaseja.

$$
\text{painot}=\text{syötteet per neuroni}\times\text{neuronit}
$$

$$
\text{parametrit}=(\text{syötteet per neuroni}+1)\times\text{neuronit}
$$

**Esimerkki.** Kahdella näytteellä on kummallakin 4 piirrettä. Jokainen 8 neuronista saa kaikki 4 piirrettä. Painoja on $4\times8=32$ ja biaseja $1\times8=8$.

**Vastaus: 40 parametria. Muoto `(2, 4) → (2, 8)`.** Kun `use_bias=False`, jäljelle jäävät 32 painoa.

**Muista:** Sama neuroni käyttää samoja painoja batchin jokaiselle näytteelle.

### Yhden neuronin lasku ja aktivaatio

**Milloin?** Kun annetaan syötteet, niiden painot ja bias ja kysytään neuronin palauttamaa lukua.

$$
z=(\text{syöte}_1\times\text{paino}_1)+(\text{syöte}_2\times\text{paino}_2)+\cdots+\text{bias}
$$

$z$ on luku ennen aktivointia. Alaindeksi yhdistää syötteen sen omaan painoon. **Esimerkki:** syötteet 2 ja −1, painot 0,5 ja 2, bias 0,5. Siis $z=2\times0{,}5+(-1)\times2+0{,}5=1-2+0{,}5=-0{,}5$.

| Mitä tehtävä pyytää? | Kaava ja välivaihe | Vastaus |
|---|---|---|
| Lineaarinen ulostulo, esim. hinnan ennuste | Palauta $z$ sellaisenaan. | **−0,5** |
| ReLU, esim. piilokerros | $\max(0,z)=\max(0,-0{,}5)$ | **0** |
| Sigmoid, kahden luokan tehtävä | $1/(1+e^{-z})=1/(1+e^{0{,}5})\approx1/2{,}649$ | **0,378** luokan 1 todennäköisyydeksi |

**Muista:** Kerro pareittain, summaa, lisää bias ja aktivoi vasta lopuksi. $e^x$ on laskimen `exp(x)`.

### Softmax – luokkien todennäköisyydet

**Milloin?** Kun saat jokaiselle luokalle raakapisteen eli *logitin*. Laske kullekin luokalle oma osuus.

$$
\text{luokan todennäköisyys}=\frac{e^{\text{luokan piste}}}{e^{\text{piste}_1}+e^{\text{piste}_2}+\cdots}
$$

Nimittäjässä on yksi termi jokaiselle luokalle. **Esimerkki.** Pisteet ovat $[0,\ln 2,0]$. Luonnollinen logaritmi $\ln$ kumoaa eksponentin: osoittajat ovat $[1,2,1]$. Niiden summa on 4. Jaa jokainen neljällä.

**Vastaus: [0,25; 0,50; 0,25]. Keskimmäinen luokka voittaa.**

**Muista:** Todennäköisyyksien summa on 1.

**Kaksi syötteen muunnosta.** Kun 8-bittinen pikseli skaalataan välille 0–1, jaa 255:llä: $128/255\approx$ **0,502**. Kun luokka koodataan *one-hot*-vektoriksi, merkitse oikean luokan kohtaan 1. Kolmella luokalla `0, 1, 2` luokka 2 on **`[0, 0, 1]`**. Indeksit alkavat nollasta.

Opettajan MNIST-mallissa `Flatten` muuttaa kuvan 784 luvuksi ($28\times28$). Kerrokset `Dense(128)` ja `Dense(10)` oppivat $(784+1)\times128+(128+1)\times10=$ **101 770 parametria**. [Luento 1 · Fully connected](https://github.com/kopuj/neuralNetworks/blob/master/Fully_connected.ipynb)

<a name="l2"></a>

## 2 · Graphical monitoring – mitä koulutuskäyrä mittaa?

### Epoch, batch ja viimeinen erä

**Milloin?** Kun kysytään, montako kertaa painot päivittyvät tavallisessa `fit`-ajossa. *Epoch* on yksi kierros koulutusjoukon läpi. *Batch* on yhden päivityksen havaintojoukko.

$$
\text{eriä kierroksessa}=\left\lceil\frac{\text{koulutushavainnot}}{\text{eräkoko}}\right\rceil
$$

**Esimerkki.** 25 havainnosta 20 % menee validointiin: $25\times0{,}2=5$, joten koulutukseen jää 20. Eräkoko on 8. Sulkeet $\lceil\,\rceil$ pyöristävät ylöspäin: $20/8=2{,}5\to3$. Viimeiseen jää $20-2\times8=4$. Kolmella kierroksella päivityksiä on $3\times3=9$.

**Vastaus: erät 8, 8 ja 4. Kolmessa epochissa 9 päivitystä.**

**Muista:** Varaa validointihavainnot ensin. Tasan jaollisessa jaossa viimeinen erä on täysi.

### Accuracy ja luokittelun loss

**Milloin?** Accuracy kertoo, kuinka usein valittu luokka osui oikein. Ristientropia (*cross-entropy*) mittaa, kuinka suuren todennäköisyyden malli antoi oikealle luokalle.

$$
\text{accuracy prosentteina}=100\times\frac{\text{oikein luokitellut}}{\text{kaikki luokitellut}}
$$

$$
\text{yhden havainnon loss}=-\ln(\text{oikean luokan todennäköisyys})
$$

**Esimerkki.** Kolme neljästä luokitellaan oikein: $100\times3/4=$ **75 %**. Lossin laskussa ota laskimen luonnollinen logaritmi (`ln`). Alla oletetaan yksi oikea luokka per havainto.

| Kumpi loss? | Miten löydän oikean luokan luvun? | Esimerkki ja vastaus |
|---|---|---|
| BCE, binäärinen | Sigmoid antaa luokan 1 todennäköisyyden. Jos oikea luokka on 0, vähennä sigmoidin antama luku $p$ ykkösestä. | Oikeat luokat 1 ja 0, ennusteet 0,8 ja 0,3. Valitse 0,8 ja $1-0{,}3=0{,}7$. Erän keskiarvo $(-\ln 0{,}8-\ln 0{,}7)/2\approx$ **0,290**. |
| CCE, useita luokkia | Lue softmax-vektorista oikean luokan kohdalta. One-hot-tavoitteessa siinä kohdassa on 1. | Ennuste `[0.2, 0.5, 0.3]` ja tavoite `[0, 1, 0]`. Loss $=-\ln 0{,}5\approx$ **0,693**. |

**Muista:** Accuracy laskee osumat. Loss huomaa myös ennusteen varmuuden.

### Regressio – MAE vai MSE?

**Milloin?** Kun ennustetaan lukua, esimerkiksi asunnon hintaa. Laske ensin kunkin havainnon virhe: ennuste miinus oikea arvo.

$$
\mathrm{MAE}=\frac{\text{virheiden itseisarvojen summa}}{\text{havaintojen määrä}}
\qquad
\mathrm{MSE}=\frac{\text{virheiden neliöiden summa}}{\text{havaintojen määrä}}
$$

**Esimerkki.** Oikeat arvot ovat 10 ja 20, ennusteet 12 ja 17. Virheet ovat $12-10=2$ ja $17-20=-3$. MAE $=(2+3)/2$. MSE $=(2^2+(-3)^2)/2=(4+9)/2$.

**Vastaus: MAE = 2,5 ja MSE = 6,5.** Jos hintayksikkö on 100 000 dollaria, MAE 0,25 tarkoittaa $0{,}25\times100\,000=$ **25 000 dollaria**.

**Muista:** MAE säilyttää alkuperäisen yksikön. MSE korostaa suuria virheitä.

### Piirteen standardointi

**Milloin?** Kun piirteet ovat eri asteikoilla. Laske jokaisen piirteen keskiarvo ja keskihajonta koulutusdatasta. Käytä samoja lukuja myös validointi- ja testidatalle.

$$
\text{standardoitu arvo}=\frac{\text{arvo}-\text{koulutuksen keskiarvo}}{\text{koulutuksen keskihajonta}}
$$

**Esimerkki.** Koulutusarvot ovat 8, 8, 12 ja 12. Keskiarvo on $40/4=10$. Poikkeamat ovat −2, −2, 2 ja 2. Keskihajonta on neliöjuuri neliöpoikkeamien keskiarvosta: $\sqrt{(4+4+4+4)/4}=2$. Testiarvolle 14 saadaan $(14-10)/2$.

**Vastaus: 2 eli kaksi keskihajontaa keskiarvon yläpuolella.**

**Muista:** Vähennä keskiarvo, jaa hajonnalla. Kaava edellyttää nollasta poikkeavaa hajontaa.

**Käyrän lukeminen.** Jos `loss` laskee mutta `val_loss` alkaa nousta usean kierroksen ajan, malli todennäköisesti ylisovittaa. Valitse malli validointijoukolla. Mittaa lopullinen tulos testijoukolla. Kun paras `val_loss` on epochilla 12 ja `patience=10`, kymmenen parannuksetonta kierrosta 13–22 pysäyttävät koulutuksen epochin **22 jälkeen**.

<details>
<summary>Lisäkertaus · vakioennuste, L2, Dropout ja BatchNormalization</summary>

| Milloin? | Laskutapa ja numeroesimerkki | Muista |
|---|---|---|
| Vertaat hintamallia vakioennusteeseen | Ennusta jokaiselle koulutuskohteiden keskiarvo. Arvoista 10 ja 14 saat $(10+14)/2=12$. Testiarvoilla 10 ja 20 vakion MAE on $(2+8)/2=$ **5**. | Laske vakio koulutusjoukosta. |
| `kernel_regularizer=l2(0.01)` | Rangaistus = kerroin × painojen neliöiden summa. Painoille 2 ja −3 lisä on $0{,}01\times(4+9)=0{,}13$. MSE:n ollessa 6,5 loss on **6,63**. | Laske mukaan vain regularisoidut painot. |
| `Dropout(0.2)` koulutuksessa | Odotettu nollattujen määrä = osuus × aktivaatioiden määrä. $0{,}2\times10=$ **2 keskimäärin**. | Toteutunut määrä vaihtelee. |
| `BatchNormalization` oletusasetuksilla | Vähennä piirteen batch-keskiarvo, jaa luvulla $\sqrt{\text{varianssi}+\varepsilon}$, kerro opitulla kertoimella ja lisää opittu siirto. Kun arvo on 3, keskiarvo 2, varianssi 0,99, pieni vakio $\varepsilon=0{,}01$, kerroin 2 ja siirto 1, saat $2(3-2)/\sqrt{0{,}99+0{,}01}+1=$ **3**. | Kerroin ja siirto per piirre: 4 piirrettä → **8 opetettavaa** parametria. |

</details>

[Luento 2 · Graphical monitoring](https://github.com/kopuj/neuralNetworks/blob/master/Graphical_monitoring.ipynb)

<a name="l3"></a>

## 3 · CNN – seuraa kuvaa kerros kerrokselta

### Conv2D-parametrit ja yhden ikkunan arvo

**Milloin?** Kun tehtävä antaa `Conv2D`-kerroksen. *Ikkuna* on kuvan alue, jonka suodatin näkee kerralla. *Tulokanavia* on harmaasävykuvassa 1 ja RGB-kuvassa 3.

$$
\text{parametrit}=(\text{ikkunan korkeus}\times\text{ikkunan leveys}\times\text{tulokanavat}+1)\times\text{suodattimet}
$$

**Esimerkki.** Harmaasävykuvalle käytetään kahta 2 × 2 -suodatinta. Yhdessä suodattimessa on $2\times2\times1=4$ painoa ja 1 bias. Kaksi suodatinta tarvitsee $2\times(4+1)=10$ lukua. Asetuksella `use_bias=False` määrä olisi $2\times4=8$.

**Vastaus: 10 parametria ja 2 lähtökanavaa.**

**Muista:** Sama suodatin liikkuu koko kuvassa. Kuvan koko ei kasvata painojen määrää.

**Mitä yksi suodatin palauttaa?** Lue ikkunan arvot `[1, 2, 3, 4]` ja painot `[1, 0, −1, 2]` samassa järjestyksessä. Kerro pareittain ja lisää bias −1: $1\times1+2\times0+3\times(-1)+4\times2-1=5$. ReLU palauttaa **5**.

### Conv2D-ulostulo – `valid`, `same` ja stride

**Milloin?** Kun haluat seuraavan kerroksen korkeuden ja leveyden. *Stride* on ikkunan askel pikseleinä. *Padding* on reunan täyttö. Alla suodattimen alkiot ovat vierekkäin (`dilation_rate=1`).

$$
\text{valid-mitta}=\left\lfloor\frac{\text{vanha mitta}-\text{ikkunan mitta}}{\text{askel}}\right\rfloor+1
$$

$$
\text{same-mitta}=\left\lceil\frac{\text{vanha mitta}}{\text{askel}}\right\rceil
$$

**Esimerkki.** Kuva on 7 × 6, ikkuna 3 × 3, askel 2 ja suodattimia 4. Laske suunnat erikseen. $\lfloor\,\rfloor$ pyöristää alas, $\lceil\,\rceil$ ylös.

| Täyttö | Korkeus | Leveys | Vastaus yhdelle kuvalle |
|---|---|---|---|
| `valid`, ikkuna mahtuu kokonaan | $\lfloor(7-3)/2\rfloor+1=3$ | $\lfloor(6-3)/2\rfloor+1=2$ | **`(3, 2, 4)`** |
| `same`, reunoille täytettä tarpeen mukaan | $\lceil7/2\rceil=4$ | $\lceil6/2\rceil=3$ | **`(4, 3, 4)`** |

**Muista:** Askeleella 1 `same` säilyttää korkeuden ja leveyden. `valid` antaa silloin mitan *vanha mitta − ikkuna + 1*.

### MaxPooling2D ja Flatten

**Milloin?** Pooling pienentää kuvaa ottamalla jokaisesta ikkunasta suurimman arvon kanava kerrallaan. Flatten kirjoittaa kaikki jäljellä olevat arvot yhteen jonoon.

$$
\text{poolattu mitta}=\left\lfloor\frac{\text{vanha mitta}}{2}\right\rfloor
\qquad(\text{ikkuna 2, askel 2, valid})
$$

$$
\text{Flatten-pituus}=\text{korkeus}\times\text{leveys}\times\text{kanavat}
$$

**Esimerkki.** Syöte on `(5, 6, 2)`. Ikkuna `[1, 2, 3, 4]` antaa arvon **4**. Uusi korkeus on $\lfloor5/2\rfloor=2$ ja leveys $6/2=3$. Kaksi kanavaa säilyy. Flatten antaa $2\times3\times2=12$ lukua.

**Vastaus: `(5, 6, 2) → (2, 3, 2) → (12,)`. Molemmissa kerroksissa on 0 parametria.**

**Muista:** Pooling säilyttää kanavat, Flatten kertoo ne mukaan. Muulle `valid`-poolingikkunalle käytä edellisen kohdan yleistä `valid`-kaavaa.

### Kokonaisen CNN-mallin parametrit

**Milloin?** Kun koepaperissa on kerroslista. Laske jokaisen rivin lähtömuoto ennen kuin siirryt seuraavan rivin painoihin.

$$
\text{opetettavat parametrit yhteensä}=\text{kerrosten opetettavien parametrien summa}
$$

**Esimerkki opettajan CIFAR-10-mallista.** Muodot ovat yhdelle kuvalle. Kaikissa Conv2D- ja Dense-kerroksissa on bias.

| Kerros | Lähtömuoto | Parametrilasku |
|---|---|---:|
| Kuva ja Rescaling | `(32, 32, 3)` | 0 |
| Conv2D, 32 suodatinta, 3 × 3 | `(30, 30, 32)` | $(3\times3\times3+1)\times32=896$ |
| MaxPooling, 2 × 2 | `(15, 15, 32)` | 0 |
| Conv2D, 64 suodatinta, 3 × 3 | `(13, 13, 64)` | $(3\times3\times32+1)\times64=18\,496$ |
| MaxPooling, 2 × 2 | `(6, 6, 64)` | 0 |
| Flatten | `(2304,)` | $6\times6\times64=2304$ arvoa, 0 parametria |
| Dense, 64 neuronia | `(64,)` | $(2304+1)\times64=147\,520$ |
| Dense, 10 luokkaa | `(10,)` | $(64+1)\times10=650$ |

**Vastaus: 896 + 18 496 + 147 520 + 650 = 167 562 opetettavaa parametria.**

**Muista:** Edellisen kerroksen lähtö on seuraavan kerroksen syöte. Jos viikkotehtävän tapaan jäädytät kerroksen, sen painot siirtyvät pois opetettavien summasta.

<details>
<summary>Lisäkertaus · kuvien muuntelu koulutuksessa</summary>

`RandomRotation(0.1)` sallii kumpaankin suuntaan $0{,}1\times360^\circ=$ **36°**. `RandomZoom(0.2)` antaa korkeuden zoomauskertoimet $1-0{,}2=0{,}8$ ja $1+0{,}2=1{,}2$ välin rajoiksi. Molemmat säilyttävät kuvatensorin muodon.

</details>

[Luento 3 · ConvNets](https://github.com/kopuj/neuralNetworks/blob/master/ConvNets.ipynb)

<a name="l4"></a>

## 4 · Text preprocessing – sanasta vektoriksi

### Multi-hot vai tokenijono?

**Milloin?** Kun tehtävä kysyy, mitä tekstivektorin pituus tarkoittaa. *Token* on tekstin yksikkö, tässä sana. Luennon `multi_hot` kertoo sanan esiintymisen. `int` palauttaa tokenien tunnukset lukujärjestyksessä.

| Esitys | Mistä leveys tulee? | Esimerkki tekstille ”hyvä hyvä elokuva” |
|---|---|---|
| Multi-hot | Yksi sarake jokaista käytetyn sanaston kohtaa kohti. | Sarakkeet `[tuntematon, hyvä, huono, elokuva]` → **`[0, 1, 0, 1]`**. Toinen ”hyvä” ei muuta ykköstä. |
| Kokonaislukujono | Yksi paikka per token, tarvittaessa täyttö tai katkaisu. | Jos hyvä = 2, elokuva = 4 ja pituus = 5, saadaan **`[2, 2, 4, 0, 0]`**. Nollat ovat täyttöä. |

**Vastaus kahdelle tekstille:** esimerkin multi-hot-muoto on **`(2, 4)`**, kokonaislukujonojen **`(2, 5)`**. Sanastot ovat esitystapakohtaisia.

**Muista:** Multi-hot vastaa ”mitkä sanat?”, tokenijono myös ”missä järjestyksessä?”.

### Embeddingin parametrit ja tulosmuoto

**Milloin?** Kun `Embedding` muuttaa jokaisen tunnuksen opittavaksi vektoriksi. `input_dim` on taulukon rivimäärä, varatut tunnukset mukaan lukien. `output_dim` on yhden vektorin leveys.

$$
\text{parametrit}=\text{taulukon rivit}\times\text{vektorin leveys}
$$

$$
(\text{eräkoko},\text{jonon pituus})\longrightarrow(\text{eräkoko},\text{jonon pituus},\text{vektorin leveys})
$$

**Esimerkki.** `Embedding(6, 2)` saa kaksi neljän tokenin tekstiä. Taulukossa on $6\times2=12$ lukua. Jokainen neljästä paikasta saa 2 lukua. Luennon `Reshape` yhdistää tekstin paikat: $4\times2=8$ lukua per teksti.

**Vastaus: 12 parametria. Muodot `(2, 4) → (2, 4, 2) → (2, 8)`.**

**Muista:** Laske painot sanastosta ja ulostulo tekstin pituudesta.

### Kosinisamankaltaisuus ja lähin sana

**Milloin?** Kun etsit samaan suuntaan osoittavaa sanavektoria. Pistetulo saadaan kertomalla vastinparit ja summaamalla tulot. Pituus on neliöjuuri vektorin lukujen neliöiden summasta.

$$
\text{kosinisamankaltaisuus}=\frac{\text{pistetulo}}{\text{ensimmäisen vektorin pituus}\times\text{toisen vektorin pituus}}
$$

**Esimerkki.** Vertaa vektoreita `[1, 0]` ja `[3, 4]`. Pistetulo on $1\times3+0\times4=3$. Pituudet ovat $\sqrt{1^2+0^2}=1$ ja $\sqrt{3^2+4^2}=5$. Jaa $3/(1\times5)$.

**Vastaus: 0,6.** Samansuuntainen pari saa arvon 1, kohtisuora 0 ja vastakkaissuuntainen −1. Kaava edellyttää kahta nollasta poikkeavaa vektoria.

**Muista:** Suurin kosini voittaa. Viikon 4 analogiassa laske ensin uusi vektori alkioittain, esimerkiksi $[2,1]-[1,0]+[3,0]=[4,1]$, ja vertaa sitä sanaston ehdokkaisiin.

[Luento 4 · Text preprocessing](https://github.com/kopuj/neuralNetworks/blob/master/Text_preprocessing.ipynb) · [Viikon 4 sanavektoritehtävä](https://github.com/kopuj/neuralNetworks/blob/master/Assignments/Assignment_week4.md)

<a name="l5"></a>

## 5 · Attention – mihin sana kiinnittää huomiota?

### Opittava token- ja paikkavektori

**Milloin?** Kun kerroksessa on kaksi Embedding-taulukkoa. Ensimmäisestä haetaan sanan vektori, toisesta sen paikan vektori.

$$
\text{parametrit}=(\text{sanaston koko}+\text{paikkojen enimmäismäärä})\times\text{vektorin leveys}
$$

**Esimerkki.** 6 tokenia, enintään 4 paikkaa, vektorin leveys 2. Tokenitaulukossa on $6\times2=12$ ja paikkataulukossa $4\times2=8$ parametria. Jos sana antaa `[2, 1]` ja sen paikka `[0, 3]`, kerros laskee $[2+0,1+3]=[2,4]$.

**Vastaus: 20 parametria. Yhden paikan tulos on edelleen 2 lukua.**

**Muista:** Taulukoiden parametrimäärät lasketaan yhteen. Vektorit summataan alkioittain.

### Scaled dot-product attention – yksi kysyjä, kaksi avainta

**Milloin?** Kun annetaan **Q** (*query*, mitä tämä sana etsii), **K** (*key*, mitä kukin sana tarjoaa vertailuun) ja **V** (*value*, mitä tietoa kukin sana välittää). Self-attention muodostaa kaikki kolme saman jonon vektoreista omilla opituilla painoillaan.

$$
\text{piste avaimelle}=\frac{\text{kysyjän ja avaimen pistetulo}}{\sqrt{\text{yhden avaimen leveys}}}
$$

$$
\text{painot}=\operatorname{softmax}(\text{kysyjän pisteet}),\qquad
\text{tulos}=\text{paino}_1 V_1+\text{paino}_2 V_2+\cdots
$$

**Esimerkki.** Yhden pään kysyjä on `[1, 1]`. Avaimet ovat `[1, 0]` ja `[0, 1]`. Niiden arvot $V_1$ ja $V_2$ ovat `[2, 0]` ja `[0, 4]`.

1. **Vertaa.** Ensimmäinen pistetulo on $1\times1+1\times0=1$, toinen $1\times0+1\times1=1$.
2. **Skaalaa.** Avaimessa on 2 lukua. Molemmat pisteet ovat $1/\sqrt{2}\approx0{,}707$.
3. **Laske softmax riville.** Kaksi yhtä suurta pistettä saa yhtä suuret painot: $e^{0{,}707}/(2e^{0{,}707})=0{,}5$ kummallekin.
4. **Yhdistä arvot.** $0{,}5[2,0]+0{,}5[0,4]=[1,0]+[0,2]$.

**Vastaus: tämän kysyjän uusi vektori on [1, 2].**

**Muista:** Q ja K määräävät painot. V määrää, mitä kerätään.

**Sama lasku matriisina.** $Q$, $K$ ja $V$ sisältävät yhden pään kysyjät, avaimet ja arvot riveinä. $K^\mathsf{T}$ vaihtaa rivit ja sarakkeet. $d_k$ on yhden avaimen leveys. Softmax otetaan erikseen jokaiselta kysyjäriviltä.

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\mathsf{T}}{\sqrt{d_k}}\right)V
$$

### MultiHeadAttention – mitkä ovat painojen ja ulostulon muodot?

**Milloin?** Kun koodi palauttaa `return_attention_scores=True`. Painotaulukon rivi vastaa kysyjää ja sarake avainta.

$$
\text{painojen muoto}=(\text{eräkoko},\text{päät},\text{kysyjien määrä},\text{avainten määrä})
$$

**Esimerkki.** Yksi teksti, 3 tokenia, 2 päätä ja syötteen leveys 4. Luennon 5 jaolla yhden pään avaimen leveys on $4/2=2$. Yhdessä päässä Q, K ja oletusarvoinen V ovat kukin `(3, 2)`. Pisteiden muoto on `(3, 2) × (2, 3) → (3, 3)`. Kun painot kerrotaan V:llä, saadaan `(3, 3) × (3, 2) → (3, 2)`.

**Vastaus: painot `(1, 2, 3, 3)`, kerroksen ulostulo `(1, 3, 4)`.** Keras yhdistää päät ja tekee lopuksi projektion eli opitun muunnoksen kysyjän alkuperäiseen leveyteen oletusasetuksilla.

**Muista:** Painokartassa tokenit ovat molemmilla akseleilla. Ulostulossa kullakin tokenilla on taas oma vektori.

[Luento 5 · Attention](https://github.com/kopuj/neuralNetworks/blob/master/Attention.ipynb)

<a name="l6"></a>

## 6 · Transformer – muodot ja näkyvät tokenit

### Enkooderi – miksi viimeinen Dense palauttaa alkuperäisen leveyden?

**Milloin?** Kun seurataan luokittelumallia tai tarkistetaan, onnistuuko *residuaalisumma*: kerroksen syöte lisätään sen tulokseen alkioittain.

$$
(\text{erä},\text{paikat},\text{leveys})
\longrightarrow(\text{erä},\text{paikat},\text{piiloleveys})
\longrightarrow(\text{erä},\text{paikat},\text{leveys})
$$

**Esimerkki.** Erässä on 2 tekstiä, tekstissä 3 tokenia ja tokenissa 4 piirrettä. Piilokerroksen leveys on 6.

| Vaihe | Muodon lasku |
|---|---|
| Self-attention → residuaalisumma → LayerNormalization | Attention palauttaa `(2, 3, 4)`. Lisää samankokoinen syöte. Yhdessä kohdassa esim. $[1,0,2,1]+[0,3,1,1]=[1,3,3,2]$. Normalisointi säilyttää muodon. |
| `Dense(6) → Dense(4)` → residuaalisumma → LayerNormalization | `(2, 3, 4) → (2, 3, 6) → (2, 3, 4)`. Nyt alun 4 piirteen vektorin voi taas lisätä. |
| `GlobalAveragePooling1D → Dense(1, sigmoid)` | Ota kunkin piirteen keskiarvo tekstin kelvollisista paikoista. Esimerkiksi yhden piirteen arvoista 2 ja 6 tulee $(2+6)/2=4$, kun kolmas paikka on maskattu. `(2, 3, 4) → (2, 4) → (2, 1)`. |

**Vastaus: enkooderi antaa `(2, 3, 4)` ja luokittelija `(2, 1)` eli yhden todennäköisyyden per teksti.**

**Muista:** Residuaalisummaa varten viimeisen Densen pitää palauttaa ohitushaaran leveys.

**Tarkista `key_dim` koodista.** Opettajan luennolla 5 leveys on 32 ja päitä 2, joten `key_dim = 32 // 2 = 16`. Luennon 6 enkooderi antaa suoraan `key_dim=embed_dim` eli **32 per pää**. Molemmissa attention-ulostulon leveys on projektion jälkeen **32**.

### Padding-mask ja causal mask

**Milloin?** Kun kysytään, mistä paikoista token saa kerätä tietoa. *Padding-mask* sulkee täytteenä olevat avaimet. *Causal mask* sallii dekooderissa nykyisen ja aikaisemmat paikat.

$$
\text{sallittu avain}=(\text{avaimen token}\ne0)\ \text{ja}\ (\text{avaimen paikka}\le\text{kysyjän paikka})
$$

**Esimerkki.** Dekooderin syöte on `[7, 9, 5, 0]`. Paikat numeroidaan 1–4. Padding-maski on `[1, 1, 1, 0]`. Kun kysyjä on paikassa 2, kausaalimaskin rivi on `[1, 1, 0, 0]`. Yhdistä ehdot sarake kerrallaan.

| Kysyjä paikassa 2 | 1 · token 7 | 2 · token 9 | 3 · token 5 | 4 · täyte |
|---|---:|---:|---:|---:|
| Enkooderi: pelkkä padding-maski | 1 | 1 | 1 | 0 |
| Dekooderi: molemmat maskit | 1 | 1 | 0 | 0 |

**Vastaus: dekooderin token 9 näkee tokenit 7 ja 9.** Jos kaikkien avainten alkuperäiset pisteet ovat samat, tämän rivin attention-painot ovat **[0,5; 0,5; 0; 0]**. Estetyt paikat suljetaan pois ennen softmaxia.

**Muista:** Maskin 1 tarkoittaa lupaa, 0 estoa. Softmax jakaa painon sallittujen avainten kesken.

**Maskien muodot luennon koodissa.** Kahdella neljän tokenin tekstillä tokenimaski on `(2, 4)`. `mask[:, None, :]` tekee siitä `(2, 1, 4)`, jolloin sama avainmaski käy jokaiselle kysyjälle. Kausaalimaski `(1, 4, 4)` antaa eri rivin kullekin kysyjälle. Yhdistelmä on **`(2, 4, 4)`**.

### Dekooderin tavoite ja ennusteen muoto

**Milloin?** Kun ennustetaan seuraavaa tokenia. Jokainen syötepaikka saa tavoitteeksi alkuperäisen jonon seuraavan tunnuksen.

$$
\text{ennusteen muoto}=(\text{eräkoko},\text{alkuperäinen pituus}-1,\text{sanaston koko})
$$

**Esimerkki.** Jono `[2, 4, 3, 5]` → syöte `[2, 4, 3]` ja tavoite `[4, 3, 5]`. Yhdelle tekstille ja 6 tokenin sanastolle viimeinen `Dense(6, softmax)` antaa $4-1=3$ jakaumaa, kussakin 6 lukua.

**Vastaus: tavoitteet `(1, 3)`, ennusteet `(1, 3, 6)`.** `sparse_categorical_crossentropy` lukee oikean luokan kokonaislukutunnuksesta. Esimerkiksi ensimmäisellä paikalla oikea tunnus on 4: jos sen todennäköisyys on 0,5, paikan loss on $-\ln 0{,}5\approx$ **0,693**.

**Muista:** Syötteestä pois viimeinen, tavoitteesta pois ensimmäinen.

<details>
<summary>Lisäkertaus · lämpötila seuraavan tokenin arvonnassa</summary>

**Milloin?** Kun luennon generaattori säätää valmiin jakauman satunnaisuutta. Positiivisella lämpötilalla $T$ korota jokainen todennäköisyys potenssiin $1/T$ ja jaa tulos uusien lukujen summalla. Tämä vastaa luennon laskua `softmax(log(p) / T)`.

**Esimerkki.** Jos todennäköisyydet ovat 0,8 ja 0,2 ja $T=0{,}5$, eksponentti on $1/0{,}5=2$. Saat 0,64 ja 0,04, summa 0,68. Uudet todennäköisyydet ovat $0{,}64/0{,}68$ ja $0{,}04/0{,}68$ eli noin **0,941 ja 0,059**.

**Muista:** Pieni lämpötila suosii jo valmiiksi todennäköistä tokenia.

</details>

[Luento 6 · Transformer](https://github.com/kopuj/neuralNetworks/blob/master/Transformer.ipynb) · [Opettajan viikkotehtävät 1–6](https://github.com/kopuj/neuralNetworks/tree/master/Assignments)

<a name="tehtavat"></a>

# 📝 Harjoittele ennen koetta

Nämä neljä paperitehtävää on laadittu tätä kokoelmaa varten opettajan mallien ja viikkotehtävien pohjalta. Peitä ratkaisut ja merkitse laskun viereen, onko tulos **muoto**, **parametrimäärä** vai **ennuste**.

### A · Kukka kolmesta lajista

Iris-luokittelija saa 4 piirrettä per kukka. Malli on `Dense(5, relu) → Dense(3, softmax)`. Molemmissa on bias. Koulutuksessa on 18 kukkaa, eräkoko 8 ja 2 epochia.

1. Mitkä ovat kerrosten lähtömuodot täydellä batchilla? Kuinka monta parametria malli oppii?
2. Montako päivitystä tehdään? Kuinka monta kukkaa viimeisessä erässä on?
3. Oikea luokka on 2 ja ennuste `[0.1, 0.2, 0.7]`. Kirjoita one-hot-tavoite ja laske tämän kukan CCE. Mikä on accuracy, jos 9 testikukkaa 10:stä luokitellaan oikein?

### B · Pieni kuvamalli

`Input(shape=(8, 8, 1)) → Conv2D(2, 3) → MaxPooling2D(2) → Flatten → Dense(3)`. Konvoluution ikkuna on 3 × 3, askel 1 ja täyttö `valid`. Poolingin askel on 2. Painollisissa kerroksissa on bias.

1. Kirjoita jokaisen kerroksen lähtömuoto yhdelle kuvalle.
2. Erottele painot ja biasit. Kuinka monta opetettavaa parametria mallissa on yhteensä?
3. Vaihda **vain ensimmäiseen konvoluutioon** `padding="same", strides=2, use_bias=False`. Mikä on tämän kerroksen uusi lähtömuoto ja parametrimäärä?

### C · Sanan paikka ja huomio

Sanastossa on 8 tunnusta ja paikkataulukossa 3 paikkaa. Molempien vektorien leveys on 2. Kahdessa tekstissä on kummassakin 3 tokenia.

1. Laske tokeni- ja paikkataulukon yhteinen parametrimäärä sekä summattujen vektorien tensorimuoto.
2. Yhdelle kysyjälle jää maskin jälkeen kaksi sallittua avainta. Niiden **valmiiksi skaalatut** pisteet ovat $[0,\ln 3]$ ja arvot `[4, 0]` ja `[0, 4]`. Laske painot ja tämän kysyjän tulos.
3. Mikä on koko batchin attention-painojen muoto, jos self-attentionissa on 2 päätä ja jokaisella tekstillä 3 paikkaa?

### D · Voiko dekooderi nähdä vastauksen?

Yksi alkuperäinen jono on `[2, 4, 1, 0, 0]`. Nolla merkitsee täytettä. Sanastossa on 6 tunnusta. Malli ennustaa seuraavaa tokenia jokaisessa syötepaikassa.

1. Kirjoita syöte ja tavoite. Mikä on softmax-ennusteen muoto?
2. Kirjoita toiselle syötepaikalle padding-maskin rivi, kausaalimaskin rivi ja niiden yhdistelmä. Mitkä tokenit ovat näkyvissä?
3. Jos samalla syötteellä luokiteltaisiin koko teksti enkooderilla, mitkä tokenit toinen paikka saisi silloin nähdä?

<a name="ratkaisut"></a>

## Ratkaisut vaihe vaiheelta

<details>
<summary>A · Kukka kolmesta lajista</summary>

1. Täysi erä kulkee `(8, 4) → (8, 5) → (8, 3)`. Ensimmäinen Dense oppii $4\times5+5=25$ ja toinen $5\times3+3=18$ parametria. **Yhteensä 43.**
2. $18=8+8+2$, joten kierroksessa on 3 erää. $2\times3=$ **6 päivitystä**, viimeisessä erässä **2 kukkaa**.
3. Luokka 2 on kolmas kohta: **`[0, 0, 1]`**. Oikean luokan todennäköisyys on 0,7, joten CCE on $-\ln 0{,}7\approx$ **0,357**. Accuracy on $100\times9/10=$ **90 %**.

</details>

<details>
<summary>B · Pieni kuvamalli</summary>

| Kerros | Lähtö yhdelle kuvalle | Painot + biasit |
|---|---|---:|
| Input | `(8, 8, 1)` | 0 |
| Conv2D | $8-3+1=6$ kummassakin suunnassa → `(6, 6, 2)` | $3\times3\times1\times2+2=20$ |
| MaxPooling | $6/2=3$ → `(3, 3, 2)` | 0 |
| Flatten | $3\times3\times2=18$ → `(18,)` | 0 |
| Dense | `(3,)` | $18\times3+3=57$ |

Yhteensä $20+57=$ **77 opetettavaa parametria**. Muutetun konvoluution korkeus ja leveys ovat $\lceil8/2\rceil=4$. Suodattimia on edelleen kaksi: **`(4, 4, 2)`**. Biasit poistuvat, joten $3\times3\times1\times2=$ **18 parametria**.

</details>

<details>
<summary>C · Sanan paikka ja huomio</summary>

1. Tokenit $8\times2=16$, paikat $3\times2=6$. Yhteensä **22 parametria**. Kaksi tekstiä × kolme paikkaa × kaksi piirrettä → **`(2, 3, 2)`**.
2. Softmaxin osoittajat ovat $e^0=1$ ja $e^{\ln 3}=3$. Summa on 4, joten painot ovat **¼ ja ¾**. Tulos on $\tfrac14[4,0]+\tfrac34[0,4]=[1,0]+[0,3]=$ **[1, 3]**.
3. Kaksi tekstiä, kaksi päätä, kolme kysyjää ja kolme avainta → **`(2, 2, 3, 3)`**. Maski muuttaa rivien painoja ja säilyttää muodon.

</details>

<details>
<summary>D · Voiko dekooderi nähdä vastauksen?</summary>

1. Syöte on **`[2, 4, 1, 0]`**, tavoite **`[4, 1, 0, 0]`**. Jäljelle jää $5-1=4$ paikkaa. Ennusteessa on yksi teksti, neljä jakaumaa ja kuusi vaihtoehtoa per jakauma → **`(1, 4, 6)`**.
2. Aidot avaimet: `[1, 1, 1, 0]`. Toisen paikan kausaalirivi: `[1, 1, 0, 0]`. Molemmat ehdot täyttää **`[1, 1, 0, 0]`**. Token 4 näkee **2 ja 4**. Sen tavoite, token 1, on vasta seuraavassa paikassa.
3. Enkooderissa jäljelle jää padding-maski `[1, 1, 1, 0]`. Toinen paikka näkee **2, 4 ja 1**.

</details>
