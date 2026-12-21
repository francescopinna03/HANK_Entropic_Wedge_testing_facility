# Specificazione 3: liquidità per reddito iniziale

Script e risultati aggregati dell'applicazione alle indagini sulle famiglie, 18–21 dicembre 2026. È il terzo dei tre esercizi, dopo quelli delle cartelle `controesempio` e `redditi_annui`: misura nelle indagini le probabilità di calo del reddito per liquidità e reddito iniziale che la cartella `redditi_annui` studia nel modello. La cartella non contiene microdati. Gli script sono quelli eseguiti, senza modifiche successive.

## Che cosa si misura

Le famiglie sono divise in quattro celle, per liquidità e per reddito iniziale: `senza_bassa`, `senza_alta`, `con_bassa`, `con_alta`.

- Liquidità. Capacità della famiglia di far fronte a una spesa imprevista: variabile HS060 nell'Encuesta de Condiciones de Vida, variabile c7010 nella Consumer Expectations Survey.
- Fascia di reddito. Primo terzile ponderato del reddito disponibile familiare, per anno, contro gli altri due. Nell'indagine della BCE, i due quintili inferiori contro gli altri tre.
- Tempi nell'indagine spagnola. Ogni persona è seguita per tre interviste consecutive dello stesso rilascio. La liquidità è rilevata all'intervista t. Il reddito dell'anno t, rilevato all'intervista t+1, fissa la fascia. Il reddito dell'anno t+1, rilevato all'intervista t+2, dà l'esito.
- Esito principale. Calo di almeno l'8% del reddito disponibile familiare fra i due anni, al netto della crescita dell'aggregato dell'indagine.
- Regressore. Crescita annua dei redditi da lavoro dipendente aggregati della Spagna, deflazionati con l'indice armonizzato dei prezzi al consumo.
- Equazione. Minimi quadrati ponderati con un indicatore per cella, indicatori del mese dell'intervista e la crescita aggregata per cella. Varianza a grappoli per anno. Ricampionamento a grappoli per anno con 999 estrazioni e seme 20261220.
- Campione. 142.855 terne di interviste, anni t dal 2004 al 2023. Per cella: 23.776, 20.859, 22.020 e 76.200.

Nessuna risposta a uno shock monetario è stimata in questa cartella.

## Esecuzioni

| Passo | Script | Esecuzione | Natura |
|---|---|---|---|
| Specificazione 2 | `pannello_spec2.py` | 18 dicembre 2026, una volta | Precedente. Qui serve per le funzioni comuni |
| Apertura | `apertura_spec3.py` | 20 dicembre 2026, 19:19:59–19:20:07, una volta | Disegno e lettura fissati prima |
| Dipendenza fra anni | `dipendenza_spec3.py` | 21 dicembre 2026, 11:34:56–11:35:01, una volta | Deciso dopo l'apertura |
| Base dei redditi | `base_spec3.py` | 21 dicembre 2026, 12:43:54–12:44:24, una volta | Deciso dopo l'apertura |
| Rischio dichiarato per cella | `ces_celle_spec3.py` | 21 dicembre 2026 | Solo livelli, senza serie nel tempo |

L'esito dell'apertura resta com'è. I due controlli successivi riaprono i microdati una volta ciascuno, con impronta, seme e regola di lettura annotati prima dell'esecuzione.

## Impronte SHA-256 degli script

| File | Impronta |
|---|---|
| `pannello_spec2.py` | `57b607ab52b2d1077dc55a64b72e55bc0a6336b697c7bdf8661841e04b717ca4` |
| `pannello_spec3.py` | `25a7bba6397a8f551edaef38d31f3424366bed05c32077fccd8a616e8b5e4a55` |
| `apertura_spec3.py` | `815512a86f955dad6fe91bcd3ef01480b597e21ef52baa8c3990c7e85d504157` |
| `dipendenza_spec3.py` | `e2f6d073bbd3745487b4d59e4acec93dc95d2aee79e87e110a82b9ed3369c0f6` |
| `base_spec3.py` | `4f80cefa249dfe9b57a1995226d321d0d8b8ff6729a0e0acfe7592dd375b9d31` |
| `ces_celle_spec3.py` | `c5623f19da98e8aaa37e25559b83c8644841edef1cc4dd0a2a3f70e5579c17e5` |

## Risultati aggregati

Nella cartella `registri`.

| File | Contenuto |
|---|---|
| `apertura_spec3_riassunto.txt`, `apertura_spec3_log.txt`, `apertura_spec3_risultati.json` | Apertura: lettura fissata prima, livelli e carichi per cella, costi del pareggio con due gruppi e con quattro celle |
| `dipendenza_spec3_riassunto.txt`, `dipendenza_spec3_risultati.json` | Stime senza un anno alla volta, errori jackknife per anno, valori critici simulati |
| `base_spec3_riassunto.txt`, `base_spec3_risultati.json`, `base_spec3_anni.csv` | Equazione con un livello diverso per cella fino al 2008 ed equazione sui soli anni dal 2009 |
| `ces_spec3_riassunto.txt`, `ces_spec3_celle.csv`, `ces_spec3_contrasti.csv`, `ces_spec3_file.csv` | Probabilità dichiarata di un calo e di un aumento del reddito di almeno l'8% per cella, Spagna e altri paesi. Ondate da 4 a 81 senza la 40 |
| `aggregati_es.csv` | Serie mensili spagnole: tasso di disoccupazione, indice armonizzato dei prezzi, redditi da lavoro dipendente trimestrali |

## Per rieseguire

Servono file che non sono nel repository.

- Il pannello persona-anno costruito dai microdati anonimizzati dell'Encuesta de Condiciones de Vida, `silc_es_persona_anno.parquet`, impronta `41fa23b4fc94e642a5010ad9f95a05c20e85a27396f602539fafc431dca403ca`.
- I file del modello letti con `--modelli`, costruiti da `model.py` e `closure.py` al commit 33a4886 nelle calibrazioni `liquid` e `total`, su 480 punti e 64 trimestri e su 120 punti e 40 trimestri.
- I microdati della Consumer Expectations Survey nella cartella `ces` sotto `HANK_DATA`.

Gli script che costruiscono il pannello e i file del modello non sono in questa cartella.

```bash
python apertura_spec3.py --core silc_es_persona_anno.parquet --aggregati registri/aggregati_es.csv --modelli MODELLI --out USCITA --seme 20261220 --B 999
python dipendenza_spec3.py --core silc_es_persona_anno.parquet --aggregati registri/aggregati_es.csv --modelli MODELLI --registro registri/apertura_spec3_risultati.json --out USCITA --seme 20261220 --B 999
python base_spec3.py --core silc_es_persona_anno.parquet --aggregati registri/aggregati_es.csv --modelli MODELLI --registro registri/apertura_spec3_risultati.json --dipendenza registri/dipendenza_spec3_risultati.json --out USCITA --seme 20261220 --B 999
python ces_celle_spec3.py --out USCITA
```

`dipendenza_spec3.py` e `base_spec3.py` si fermano se non ritrovano i numeri dell'apertura. `base_spec3.py` si ferma anche se le impronte degli script importati sono diverse da quelle della tabella. Con l'opzione `--prova` i tre script sull'indagine spagnola sostituiscono gli esiti veri con esiti simulati.

## Fonti

- Instituto Nacional de Estadística, Encuesta de Condiciones de Vida, file longitudinali e trasversali dei microdati anonimizzati. Elaborazione propria su dati tratti dal sito dell'INE: www.ine.es.
- European Central Bank, Consumer Expectations Survey. I microdati si scaricano dal sito della BCE accettandone le condizioni d'uso. Gli script non li scaricano.
- Eurostat, per le serie di `aggregati_es.csv`.
