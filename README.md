# Struje na Jadranu, za aplikaciju Bonaca

Jednom dnevno uzima prognozu struje i temperature mora iz modela **Adriac**, izdvoji površinu i napravi mali fajl koji karta u aplikaciji može da preuzme.

| | |
|---|---|
| Izvor | [Arpae Emilia-Romagna, model Adriac](https://dati.arpae.it/explore/assets/mare-costa-previsioni-mare/), mreža od 1 km, 72 sata unaprijed |
| Licenca podataka | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.it) |
| Šta je promijenjeno | samo površina, svaka 3 sata, prosjek na mreži od 0,03° (oko 2,4 × 3,3 km), brzina u km/h |
| Gotovi podaci | grana [`podaci`](../../tree/podaci): `struje.json`, `stanje.json`, `dubina.json` (dubina mora u modelu) i `slika.png` za brzu provjeru |
| Posljednji zapisnik | grana [`zapisnik`](../../tree/zapisnik) |

Prognoza modela nije mjerenje i nije za navigaciju.

![Posljednja prognoza](../../raw/podaci/slika.png)

## Kako radi

`.github/workflows/struje.yml` se pokreće četiri puta dnevno, a obrađuje samo kad stigne nova prognoza. Ako podaci izgledaju pogrešno, ostaju prethodni. Ako nove prognoze nema više od dva dana, GitHub šalje mejl.

```bash
pip install -r requirements.txt
python -m unittest          # provjera na izmišljenim fajlovima s poznatom strujom
python struje.py            # preuzme oko 2,8 GB i napravi izlaz/struje.json
```
