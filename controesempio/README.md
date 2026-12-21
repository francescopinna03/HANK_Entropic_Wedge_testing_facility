# Due economie con gli stessi aggregati e graduatorie opposte

Primo dei tre esercizi sul modello del repository al commit 33a4886. Nel modello di riferimento, dopo una riduzione del tasso di politica monetaria, le famiglie con poca liquidità aumentano i consumi più delle altre. Questa cartella costruisce un modello alternativo nel quale la graduatoria si rovescia, mentre il consumo aggregato, il reddito medio di ciascun gruppo di ricchezza e 16 probabilità di aumento e di calo del reddito restano quelli del riferimento. La cartella `redditi_annui` chiede quali osservazioni sui redditi annui rendano più costoso un simile rovesciamento, e la cartella `spec3` misura le stesse grandezze nelle indagini sulle famiglie. Qui vi sono soltanto simulazioni del modello.

## Esperimento

Le famiglie sono assegnate a due gruppi di ricchezza secondo i titoli con cui entrano nel trimestre dello shock: il gruppo 1 comprende quelle con titoli inferiori a un mese di reddito medio, il gruppo 2 le altre. Il gruppo 1 raccoglie il 59,6 per cento delle famiglie in `liquid` e il 22,9 per cento in `total`, e ciascuna famiglia resta nel proprio gruppo. La risposta dei consumi di un gruppo è la variazione percentuale dei suoi consumi nei trimestri da 0 a 3 rispetto al sentiero dello stesso gruppo in assenza dello shock.

La matrice di transizione trimestrale del riferimento coincide con l'esponenziale di una matrice di intensità i cui elementi non nulli fuori dalla diagonale collegano stati adiacenti: il reddito si muove come una catena a tempo continuo osservata dopo un trimestre, con 12 intensità comprese fra 0,017 e 0,104 per trimestre. Nel modello alternativo ciascuna intensità può variare per gruppo e per trimestre ed è costante all'interno del trimestre, e le probabilità trimestrali sono l'esponenziale della nuova matrice delle intensità. Frydman e Singer (1979) mostrano che le matrici di transizione dei processi di nascita e morte con intensità variabili nel tempo sono le matrici stocastiche totalmente positive e non singolari; la specificazione ne è il sottoinsieme con intensità costanti nel trimestre.

Il modello alternativo deve riprodurre, in ciascuno dei 64 trimestri, il consumo aggregato del riferimento e il reddito medio di ciascun gruppo, e per ciascun gruppo le probabilità che il reddito di una famiglia sia superiore o inferiore di almeno l'8 per cento al livello iniziale dopo 3, 6, 9 e 12 mesi. La differenza fra le risposte del gruppo 1 e del gruppo 2 deve valere meno un terzo di quella del riferimento. Le intensità possono discostarsi dal riferimento al più del 2,5 per cento in `liquid` e del 10 per cento in `total`, le probabilità trimestrali al più del 10 e del 30 per cento. I tetti sono stati scelti nel corso delle prove di fattibilità.

La distanza dal riferimento è l'entropia relativa $`\mathcal{D}(\tilde p\,\|\,p)`$ definita nel README principale, calcolata sulle storie trimestrali degli stati di reddito con le quote del modello alternativo. Con $`N`$ storie indipendenti, un errore del 5 per cento nel distinguere i due modelli richiede circa $`N \simeq 5{,}41/\mathcal{D}`$ storie nell'approssimazione normale.

## Risultati

| Parametrizzazione | Economia | Gruppo 1, poca liquidità | Gruppo 2, più liquidità | Differenza |
|---|---|---:|---:|---:|
| `liquid` | Riferimento | 0,4454 | 0,3028 | +0,1426 |
| `liquid` | Alternativa | 0,3374 | 0,3849 | −0,0475 |
| `total` | Riferimento | 0,7648 | 0,2961 | +0,4687 |
| `total` | Alternativa | 0,2200 | 0,3762 | −0,1562 |

Risposte in percentuale, differenza in punti percentuali, griglia di 480 punti per i titoli e 64 trimestri.

| Grandezza | `liquid` | `total` |
|---|---:|---:|
| Distanza $`\mathcal{D}`$ per famiglia | 2,669 × 10⁻⁴ | 3,429 × 10⁻³ |
| Storie per un errore del 5%, approssimazione normale | 20.276 | 1.578 |
| Storie per un errore del 5%, calcolo esatto con probabilità a priori uguali | 20.311 | 1.594 |
| Variazione relativa massima di un'intensità | 2,499% | 9,996% |
| Variazione relativa massima di una probabilità trimestrale | 9,774% | 29,939% |
| Variazione assoluta massima di una probabilità trimestrale, in punti | 0,227 | 0,922 |
| Scarto massimo sul consumo aggregato, in punti | 1,1 × 10⁻¹⁰ | 7,8 × 10⁻¹¹ |
| Scarto relativo massimo sul reddito medio dei gruppi, in per cento | 1,1 × 10⁻¹⁰ | 7,3 × 10⁻¹¹ |
| Scarto massimo sulle 16 probabilità, in punti | 6,4 × 10⁻¹¹ | 1,1 × 10⁻¹² |

## Meccanismo

Le grandezze riprodotte sono medie su famiglie che il modello alternativo tratta in modo diverso. In `liquid`, fra le famiglie del gruppo 1, l'alternativa riduce di 0,169 punti percentuali la probabilità di un calo del reddito a 12 mesi per chi parte dai 3 stati inferiori, che sono il 54,0 per cento del gruppo, e la aumenta di 0,198 punti per chi parte dagli altri 4. In `total` le due variazioni sono −0,258 e +1,065 punti, con l'80,5 per cento del gruppo nei 3 stati inferiori. Le variazioni si annullano nella media del gruppo e non nei suoi consumi, perché la risposta del consumo a una variazione del rischio dipende dal reddito e dai titoli della famiglia.

## File

| File | Contenuto |
|---|---|
| `calcoli/joint.py` | Costruzione del modello alternativo per una parametrizzazione, con i tetti sulle intensità e sulle probabilità |
| `calcoli/birth_death.py` | Intensità di passaggio, metrica locale, matrici di transizione e salvataggio delle soluzioni |
| `calcoli/moments.py` | Derivate dei redditi medi e delle probabilità di aumento e di calo |
| `calcoli/hank_annual_audit.py` | Stato stazionario, gruppi, sentiero di riferimento, risposte dei consumi e distanza |
| `calcoli/hank_information.py` | Derivate dei consumi rispetto al tasso, al reddito e alle matrici di transizione |
| `calcoli/hank_incidence.py` | Hash dei moduli del modello e derivate del sentiero di riferimento |
| `calcoli/grid.py` | Equilibrio con matrici di transizione date e residui dell'equazione di Eulero |
| `calcoli/verify.py` | Controllo delle soluzioni: equilibrio, vincoli, tetti, variazioni per stato iniziale e distanza |
| `calcoli/check_tables.py` | Risposte dei consumi e variazioni per gruppo di stati iniziali, dai file salvati |
| `calcoli/discrimination.py` | Numero di storie per un errore del 5 per cento |
| `calcoli/outputs/liquid_64_joint_0.025_0.1_0.npz`, `calcoli/outputs/total_64_joint_0.1_0.3_0.npz` | Soluzioni sulla griglia di 480 punti e 64 trimestri |
| `calcoli/outputs/audit-liquid-64.npz`, `calcoli/outputs/audit-total-64.npz` | Risultati di `verify.py` letti da `check_tables.py` |

Nelle soluzioni `Q` contiene le matrici di transizione con indici gruppo, trimestre, origine e destinazione, e `r` la variazione relativa di ciascuna intensità, nell'ordine di `edges`. La matrice delle intensità è la somma delle matrici `basis` ponderate per 1 + `r`. `K` è la distanza $`\mathcal{D}`$, `pre` e `post` le risposte dei due gruppi nel riferimento e nell'alternativa.

## Riproduzione

I primi tre comandi leggono soltanto i file salvati e richiedono NumPy e SciPy.

```bash
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
python calcoli/verify.py
python calcoli/check_tables.py
python calcoli/discrimination.py
```

Per ricostruire le soluzioni dal modello servono i moduli `model.py` e `closure.py` del repository al commit 33a4886, dei quali i programmi controllano gli hash Git. Dalla cartella `controesempio` la variabile `REPO` può essere `..`. La replica scrive in una cartella nuova e richiede circa un minuto.

```bash
export REPO=/percorso/del/repository
mkdir -p replica
for cal in liquid total
do
  python calcoli/joint.py --repo "$REPO" --calibration "$cal" --fine --out replica
  python calcoli/verify.py --repo "$REPO" --calibration "$cal" --fine --out replica
done
python calcoli/verify.py --out replica
python calcoli/check_tables.py --out replica
python calcoli/discrimination.py --out replica
```

Senza `--fine` i programmi usano la griglia di 120 punti e 40 trimestri. I calcoli sono stati eseguiti con Python 3.12.16, NumPy 2.3.5 e SciPy 1.17.0 e ripetuti con Python 3.13.18, NumPy 2.5.3 e SciPy 1.18.1. La ricostruzione ritrova le soluzioni salvate entro 10⁻⁸ in termini relativi.

## Verifiche numeriche e limiti

- Il controllo sui file salvati ricostruisce le matrici di transizione dalle intensità con la serie di Poisson, senza l'esponenziale di matrice, ricalcola la distanza e verifica che i 3.431 minori di ciascuna matrice trimestrale, calcolati in virgola mobile, siano positivi.
- `verify.py` risolve di nuovo l'equilibrio con un secondo programma, che condivide con il primo il blocco delle famiglie del repository, e ricalcola consumi, redditi medi e probabilità dalla distribuzione simulata. Il 99° percentile dei residui relativi dell'equazione di Eulero ai punti medi della griglia è 1,0 × 10⁻⁵ in `liquid` e 4,8 × 10⁻⁵ in `total`.
- Il segno della differenza è imposto al risolutore, e il risultato è l'esistenza di un modello alternativo che rispetta tutti i vincoli. Le soluzioni non sono necessariamente le più vicine al riferimento, e un insuccesso del risolutore con tetti più stretti non dimostra che il rovesciamento sia impossibile.
- La variazione relativa massima di una probabilità trimestrale riguarda probabilità molto piccole, 1,2 × 10⁻⁶ in `liquid` e 1,9 × 10⁻⁵ in `total`.
- Le famiglie conoscono le nuove probabilità dal trimestre dello shock. L'unicità dell'equilibrio non è dimostrata.

## Riferimenti

Frydman, H., e Singer, B. (1979). Total positivity and the embedding problem for Markov chains. *Mathematical Proceedings of the Cambridge Philosophical Society*, 86(2), 339–344.
