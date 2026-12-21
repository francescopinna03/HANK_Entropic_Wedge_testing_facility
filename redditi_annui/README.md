# Redditi annui e vincoli di segno per fascia di reddito

Secondo dei tre esercizi sul modello del repository al commit 33a4886. Nella cartella `controesempio` un modello alternativo rovescia la graduatoria delle risposte dei consumi dei due gruppi di ricchezza, pur riproducendo il consumo aggregato, il reddito medio dei gruppi e 16 probabilità di aumento e di calo del reddito. Questa cartella chiede quali osservazioni sui redditi annui, come quelli rilevati dalle indagini sulle famiglie, rendano più costoso un simile rovesciamento. La cartella non contiene microdati: il file `calcoli/outputs/ECV_estratto.json` riporta soltanto coefficienti aggregati e matrici di covarianza delle stime sull'indagine spagnola, descritte nella cartella `spec3`.

## Esperimento

L'anno base è formato dai quattro trimestri che precedono lo shock di politica monetaria, l'anno successivo dai trimestri da 0 a 3. Le famiglie sono assegnate a due gruppi di ricchezza secondo i titoli scelti nel secondo trimestre dell'anno base: il gruppo 1 comprende quelle con titoli inferiori a un mese di reddito medio, il gruppo 2 le altre. Ciascuna famiglia resta nel proprio gruppo. Le famiglie sono inoltre divise in due fasce secondo il reddito dell'anno base, il primo terzile della distribuzione (B) e gli altri due (H), con la stessa soglia per i due gruppi e con ripartizione proporzionale delle famiglie il cui reddito coincide con la soglia.

Una famiglia subisce un calo quando il rapporto fra il suo reddito e quello aggregato si riduce di almeno l'8 per cento fra i due anni. Il differenziale di rischio di una fascia è la differenza, al suo interno, fra la probabilità di un calo nel gruppo 1 e nel gruppo 2.

Un modello alternativo differisce dal riferimento soltanto nelle probabilità di transizione dello stato di reddito dopo lo shock, che possono dipendere dal gruppo, e deve riprodurre il consumo aggregato del riferimento in ogni trimestre. La sua distanza dal riferimento è l'entropia relativa $`\mathcal{D}(\tilde p\,\|\,p)`$ definita nel README principale. Un pareggio è un modello alternativo nel quale le risposte dei consumi dei due gruppi nel primo anno coincidono. Il vincolo di segno in una fascia richiede che il differenziale di rischio di quella fascia non superi quello del riferimento dopo lo stesso shock.

## Specificazioni delle transizioni

Con `two` le probabilità di transizione sono quelle del README principale: per $`e' \neq e`$,

```math
\tilde p_t(e' \mid e, j) = p(e' \mid e)\,\bigl(1+\Delta^{\mathrm{risk}}_{j,t}\bigr) \times
\begin{cases} 1+\Delta^{\mathrm{mean}}_{j,t} & \text{se } e' > e, \\ 1-\Delta^{\mathrm{mean}}_{j,t} & \text{se } e' < e, \end{cases}
```

e la probabilità di restare in $`e`$ è tale che le probabilità sommino a uno. I due termini sono comuni a tutti gli stati di partenza. Nel codice i parametri sono i due fattori che moltiplicano le probabilità di salita e quelle di discesa.

Con `bd` la matrice di transizione del riferimento è letta come quella di una catena a tempo continuo con passaggi fra stati adiacenti, osservata dopo un trimestre. Ciascuna delle 12 intensità di passaggio può variare per gruppo e per trimestre ed è costante all'interno del trimestre, e le probabilità trimestrali sono l'esponenziale della matrice delle intensità.

Le due specificazioni non sono annidate.

## Risultati

Le prime due colonne di cifre riportano la quota della differenza iniziale fra le risposte dei consumi dei due gruppi che rimane quando il modello alternativo rispetta il vincolo di segno e la sua distanza non supera quella del pareggio senza vincolo. L'ultima colonna è il rapporto fra la distanza di un pareggio con il vincolo in H e quella di un pareggio con il vincolo in B.

| Specificazione | Parametrizzazione | Quota residua, vincolo in B | Quota residua, vincolo in H | Distanza con il vincolo in H su distanza con il vincolo in B |
|---|---|---:|---:|---:|
| `bd` | `liquid` | 0,05% | 22,52% | 1,6613 |
| `bd` | `total` | 1,07% | 14,97% | 1,3520 |
| `two` | `liquid` | 42,67% | 26,25% | 0,6053 |
| `two` | `total` | 27,68% | 18,51% | 0,7925 |

La differenza iniziale è 0,1404 punti percentuali in `liquid` e 0,4549 in `total`. La distanza del pareggio senza vincolo varia con la specificazione e con la parametrizzazione, e il confronto fra le due fasce si legge all'interno di ciascuna riga. Le cifre sono soluzioni del problema non lineare su 120 punti per i titoli e 40 trimestri. Sulla griglia di 480 punti e 64 trimestri il confronto è svolto sul problema linearizzato, che dà 0,04% e 21,68% per `bd` e 41,91% e 25,31% per `two` in `liquid`, 1,09% e 15,22% per `bd` e 27,71% e 18,31% per `two` in `total`.

## Problema linearizzato

Per deviazioni piccole la distanza è quadratica e i vincoli sono lineari. Siano $`\mathcal{D}^{*}`$ la distanza del pareggio senza vincolo di segno, `m` la variazione del differenziale di rischio di una fascia in quel pareggio ed `s` la massima riduzione dello stesso differenziale ottenibile, a distanza $`\mathcal{D}^{*}`$, con deviazioni che lasciano invariati la differenza fra le risposte dei due gruppi e il consumo aggregato. La distanza di un pareggio che rispetta il vincolo è

```math
\mathcal{D}^{*}\Bigl[1+\Bigl(\frac{\max\{m,0\}}{s}\Bigr)^{2}\Bigr],
```

la quota residua a distanza $`\mathcal{D}^{*}`$ è $`1-[1+(m/s)^{2}]^{-1/2}`$ quando `m` è positivo, e un modello alternativo che elimina il 90 per cento della differenza deve aumentare il differenziale di almeno $`0{,}9\,m-\sqrt{0{,}19}\,s`$. Le unità di `m` e di `s` sono punti percentuali di probabilità per un aumento dell'1 per cento del reddito aggregato al netto delle imposte.

In `liquid` il rapporto `m/s` della fascia B passa da 0,029 con `bd` a 1,401 con `two`, quello della fascia H da 0,796 a 0,891. Per la fascia B si passa da `m` = 0,030 e `s` = 1,031 a `m` = 0,308 e `s` = 0,220: con due termini comuni a tutti gli stati di partenza il pareggio sposta anche il differenziale della fascia B e resta poco margine per compensarlo.

## Riproduzione

Il primo comando usa la libreria standard di Python e i file JSON della cartella.

```bash
python calcoli/tabella.py
```

Per ricostruire i risultati dal modello servono NumPy, SciPy e i moduli `model.py` e `closure.py` del repository al commit 33a4886, dei quali `check_sign.py` controlla gli hash Git. La variabile `REPO` indica la copia locale del repository. La replica scrive in una cartella nuova.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export REPO=/percorso/del/repository
mkdir -p replica
cp calcoli/outputs/ECV_estratto.json replica/
for cal in liquid total
do
  for law in bd two
  do
    python calcoli/check_sign.py "$cal" "$law" --repo "$REPO" --out replica
    python calcoli/check_sign.py "$cal" "$law" --repo "$REPO" --out replica --local --fine
  done
  python calcoli/check_sign.py "$cal" two --repo "$REPO" --out replica --dynamic
done
python calcoli/tabella.py --out replica
```

I calcoli sono stati eseguiti con Python 3.12.16, NumPy 2.3.5 e SciPy 1.17.0 e ripetuti con Python 3.13.18, NumPy 2.5.3 e SciPy 1.18.1. I file JSON conservano i risultati numerici, e le esecuzioni complete producono anche i vettori delle deviazioni in formato NPZ.

## Verifiche numeriche e limiti

- Le soluzioni del problema non lineare soddisfano le condizioni del primo ordine con i vincoli di segno attivi e moltiplicatori positivi. Per ciascuna l'equilibrio è risolto di nuovo, e lo scarto massimo sul prodotto rispetto al riferimento è inferiore a 10⁻⁹ punti percentuali.
- Le storie di reddito che contano come un calo sono determinate al riferimento. Determinandole di nuovo alle soluzioni, le famiglie la cui classificazione cambia sono al più 3,32 × 10⁻⁶ per cento con `bd` e 1,5 × 10⁻⁵ per cento con `two`. Con l'opzione `--dynamic` la classificazione è aggiornata a ogni iterazione, e le quattro quote residue di `two` cambiano di meno di 0,001 punti.
- In `liquid` la cella con liquidità e reddito basso comprende l'1,85 per cento delle famiglie sulla griglia di 120 punti. Con `bd`, quando il vincolo di segno è imposto sulla media dei differenziali delle due fasce con pesi comuni ai due gruppi, la probabilità di un calo in quella cella varia, nelle unità di `m`, di +0,338 a distanza fissa e di +0,391 al pareggio.
- L'ottimalità globale delle soluzioni e l'unicità dell'equilibrio non sono dimostrate.
- I vincoli di segno sono stati formulati dopo l'esame delle stime sull'indagine spagnola.

## Fonti

Simulazioni del modello del repository. Per `ECV_estratto.json`: Instituto Nacional de Estadística, Encuesta de Condiciones de Vida, elaborazione propria su dati tratti dal sito dell'INE, www.ine.es.
