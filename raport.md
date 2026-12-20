# Raport tehnic: Învățare nesupervizată pentru detectarea anomaliilor în setul de date HTRU2

**Student:** Pârvulescu Ioana-Lavinia  
**Facultatea:** Facultatea de Automatică și Calculatoare, UNSTPB  
**Grupa:** 331AB  

## 1. Introducere și formularea problemei

Detectarea anomaliilor atribuie fiecărei observații un scor continuu `s(x)`, în care valorile mari indică observații neobișnuite. Decizia se obține cu pragul `γ`: candidatul este semnalat dacă `s(x) > γ`. Unitatea de analiză este candidatul pulsar individual. În contextul HTRU2, anomalia de interes este pulsarul real (clasa 1), iar clasa normală este RFI/zgomot (clasa 0).

Modelele sunt antrenate nesupervizat. Etichetele nu sunt intrări ale modelelor; ele servesc numai la calibrarea pragului folosind scorurile observațiilor normale din validare și la evaluarea metricilor. Etichetele testului nu sunt folosite la alegerea reprezentării, hiperparametrilor sau pragurilor.

## 2. Setul de date și analiza exploratorie

HTRU2 (High Time Resolution Universe Survey) conține 17.898 candidați descriși prin opt caracteristici continue și o etichetă binară. Sursa este [UCI Machine Learning Repository: HTRU2](https://archive.ics.uci.edu/dataset/372/htru2), asociată lucrării Lyon et al. (2016). Setul este potrivit deoarece oferă observații reale de candidați pulsar, etichete de referință și o clasă pozitivă rară, ceea ce permite evaluarea unor detectoare nesupervizate într-un caz realist dezechilibrat. Primele patru caracteristici sunt media, deviația standard, curtosisul excesiv și asimetria profilului integrat al impulsului. Următoarele patru descriu aceleași statistici pentru curba DM-SNR.

Nu există valori lipsă și nici etichete lipsă (0). Nu sunt coloane de identificare, iar datele nu au ordine temporală sau grupări; fiecare rând reprezintă un candidat independent. Prin urmare, s-a folosit partiționare aleatoare stratificată 60/20/20.

| Partiție (seed 42) | Observații | Normale, 0 | Anomalii, 1 |
|---|---:|---:|---:|
| Antrenare | 10.738 | 9.755 (90,85%) | 983 (9,15%) |
| Validare | 3.580 | 3.252 (90,84%) | 328 (9,16%) |
| Test | 3.580 | 3.252 (90,84%) | 328 (9,16%) |

Proporția globală pozitivă raportată în tabelul de test este 0,0916 (9,16%); procentul normal este 90,84%.

Statisticile descriptive din `results/feature_statistics.csv` (media, deviația standard eșantională, asimetria, minimul și maximul) sunt:

| Caracteristică | Medie | Deviație standard | Asimetrie | Minim | Maxim |
|---|---:|---:|---:|---:|---:|
| profile_mean | 111,08 | 25,65 | -1,38 | 5,81 | 192,62 |
| profile_std | 46,55 | 6,84 | 0,13 | 24,77 | 98,78 |
| profile_excess_kurtosis | 0,48 | 1,06 | 3,64 | -1,88 | 8,07 |
| profile_skewness | 1,77 | 6,17 | 5,18 | -1,79 | 68,10 |
| dm_snr_mean | 12,61 | 29,47 | 3,68 | 0,21 | 223,39 |
| dm_snr_std | 26,33 | 19,47 | 1,89 | 7,37 | 110,64 |
| dm_snr_excess_kurtosis | 8,30 | 4,51 | 0,44 | -3,14 | 34,54 |
| dm_snr_skewness | 104,86 | 106,51 | 2,73 | -1,98 | 1191,00 |

Transformările StandardScaler și PowerTransformer Yeo–Johnson au fost ajustate strict pe `X_train` în fiecare partiționare. Validarea și testul au fost doar transformate ulterior cu acești parametri, fără reestimare, deci nu există scurgere de informație din test în scalare.

## 3. Breviar teoretic al metodelor

### 3.1 PCA

Pentru matricea de antrenare centrată/scalată `X`, PCA găsește vectorii ortonormali `V_k` ai primelor `k` direcții cu varianță maximă. Echivalent, PCA minimizează eroarea de reconstrucție:

$$\min_{V_k^T V_k=I} \|X-XV_kV_k^T\|_F^2.$$

Pentru observația $x$, scorul explicit este:

$$s_{PCA}(x)=\|x-[(x-\mu)V_kV_k^T+\mu]\|_2^2,$$

echivalent cu suma pătratelor diferențelor dintre intrare și reconstrucție. Hiperparametrul investigat este `k ∈ {2,3,4,5,6}`. PCA este liniar și eficient; presupune că observațiile normale se află aproape de un subspațiu de dimensiune redusă. Dacă anomaliile influențează direcțiile principale, acestea pot fi reconstruite bine și nu vor avea scor mare.

### 3.2 Isolation Forest

Isolation Forest construiește arbori prin partiționări aleatoare recursive ale caracteristicilor și valorilor de separare. Observațiile izolate în puține partiționări sunt considerate mai anormale. Dacă $h(x)$ este lungimea medie a căii și $c(n)$ este normalizarea așteptată pentru o căutare nereușită într-un arbore binar, scorul izolației normalizat este:

$$s_{IF}(x)=2^{-E[h(x)]/c(n)}.$$

În implementare s-a folosit scorul $-\texttt{score\_samples}(x)$ din scikit-learn, cu semnul schimbat astfel încât valorile mai mari să indice anomalii. Hiperparametrul testat este `max_samples ∈ {128,256,512,1024}`; `n_estimators=100`, iar seed-ul este fixat per partiționare. Metoda poate surprinde structuri neliniare și este eficientă pe date tabulare, dar partiționarea aleatoare poate fi instabilă și distribuțiile cu densități diferite ori contaminarea setului de antrenare pot afecta scorurile.

## 4. Reprezentare, protocol experimental și sensibilitate

Au fost comparate caracteristicile originale standardizate cu transformarea Yeo–Johnson ajustată pe antrenare. În `model_summary.csv`, agregatele de validare pentru StandardScaler sunt mai bune decât cele pentru Yeo–Johnson: Isolation Forest are AUROC mediu 0,9279 și AP 0,6187 față de 0,8878 și 0,3490; PCA are AUROC 0,7841 și AP 0,2776 față de 0,4827 și 0,1008. Aceste rezultate sunt compatibile cu ipoteza că transformarea neliniară a cozilor schimbă informația discriminativă din extreme; ele nu demonstrează singure mecanismul cauzal.

Pragul este percentila 90, 95 sau 99 a scorurilor **normale** de validare, calculată separat pentru modelul, reprezentarea și seed-ul respectiv. Eticheta de validare identifică subsetul normal; pragul nu folosește etichetele de test. Percentila 90 permite mai multe alarme și tinde să crească recall-ul, iar percentila 99 reduce FPR în schimbul unor anomalii nedetectate. `model_sensitivity.csv` arată, pentru StandardScaler, FPR mediu aproximativ 0,1002 la q90, 0,0501 la q95 și 0,0101 la q99. Agregatele F1 de validare din același fișier sunt: Isolation Forest 0,5988 / 0,6340 / 0,3659; PCA 0,3743 / 0,3033 / 0,0872 pentru q90/q95/q99.

Sensibilitatea PCA a fost investigată pentru 2–6 componente, iar Isolation Forest pentru 128–1024 observații per arbore. Rezumatul `model_summary.csv` agregă rândurile pe metodă, reprezentare și cuantilă, iar `model_sensitivity.csv` conține valorile per seed și configurație (se poate filtra direct după hiperparametru). Selecția finală din `evaluate.py` maximizează F1 mediu de validare peste reprezentare, hiperparametru și cuantila de prag; configurația selectată a fost StandardScaler, PCA `n_components=5`, q90 și StandardScaler, Isolation Forest `max_samples=128`, q95.

Experimentele au folosit cinci seed-uri comune (42–46), cu împărțiri stratificate train/validation/test identice între metode pentru fiecare seed. Astfel, comparația este pereche și echitabilă. PCA este determinist pentru datele de intrare și solver-ul fix; variația sa între repetări provine din partiționările diferite.

## 5. Evaluarea pe setul de testare

Tabelul prezintă media ± deviația standard eșantională pe cinci teste ținute deoparte. AP are ca referință prevalența pozitivă **0,0916** (9,16%).

| Metodă (configurație aleasă pe validare) | Accuracy | Precision | Recall | F1 | FPR | AUROC | AP (baseline prevalență) | Antrenare, s | Inferență, s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Isolation Forest (standard, 128, q95) | 0,9296 ± 0,0058 | 0,5969 ± 0,0280 | 0,7140 ± 0,0318 | 0,6501 ± 0,0270 | 0,0487 ± 0,0045 | 0,9316 ± 0,0075 | 0,7234 ± 0,0410 (baseline 0,0916) | 0,4349 ± 0,0315 | 0,1483 ± 0,0367 |
| PCA (standard, 5, q90) | 0,8754 ± 0,0070 | 0,3809 ± 0,0238 | 0,5744 ± 0,0343 | 0,4579 ± 0,0261 | 0,0943 ± 0,0064 | 0,8378 ± 0,0095 | 0,3104 ± 0,0174 (baseline 0,0916) | 0,0084 ± 0,0064 | 0,0038 ± 0,0023 |

Acuratețea, privită singură, poate induce în eroare, deoarece 90,84% dintre observații sunt normale: un detector care clasifică aproape toate observațiile drept normale ar putea obține o acuratețe ridicată, deși ar omite mulți pulsari. AP și recall evidențiază acest compromis. La pragurile selectate, Isolation Forest obține valori mai mari pentru F1, AUROC și AP, în timp ce PCA are un FPR mai ridicat și valori mai mici pentru recall și precizie.

![Matricele de confuzie pe test, seed 42](results/figures/confusion_matrices.png)

**Figura 1.** Matricele de confuzie pe test pentru seed 42; diferențele arată compromisul dintre detectarea pulsarilor și alarmele false.

![Curbele ROC pe test](results/figures/roc_curves.png)

**Figura 2.** Curbe ROC pentru seed 42; Isolation Forest separă mai bine clasele conform AUROC.

![Curbele Precision–Recall pe test](results/figures/pr_curves.png)

**Figura 3.** Precision–Recall pentru seed 42; linia de bază este prevalența pozitivă globală.

![Distribuțiile scorurilor](results/figures/score_distributions.png)

**Figura 4.** Distribuțiile scorurilor de test pentru normal/anomalie și pragurile obținute exclusiv din validare.

![Analiza sensibilității](results/figures/sensitivity_analysis.png)

**Figura 5.** Sensibilitatea metricilor de validare față de hiperparametri; valorile sunt agregate peste seed-uri și separate după reprezentare.

## 6. Interpretarea rezultatelor și analiza erorilor

Isolation Forest are AUROC 0,9316 și F1 0,6501, față de 0,8378 și 0,4579 pentru PCA. Isolation Forest modelează izolare prin partiționări aleatoare, pe când PCA folosește reconstrucție liniară. PCA este mai rapid în acest experiment: timpul mediu de antrenare este 0,0084 s față de 0,4349 s, adică aproximativ 51,8 ori mai mic; inferența este aproximativ 38,8 ori mai rapidă (0,0038 s față de 0,1483 s). Timpii depind de hardware și încărcare.

Exemple reprezentative din seed 42, selectate din `error_analysis_fp_fn.csv`:

| Metodă | Tip eroare | Clasă reală | Scor | Valori caracteristice relevante |
|---|---|---:|---:|---|
| Isolation Forest | FP | 0 | 0,6711 | `dm_snr_mean=194,2216`; `dm_snr_skewness=3,3907` |
| Isolation Forest | FN | 1 | 0,3587 | `dm_snr_mean=2,4064`; `dm_snr_skewness=93,2806` |
| PCA | FP | 0 | 15,3674 | `dm_snr_mean=188,4858`; `profile_std=52,6479` |
| PCA | FN | 1 | 0,0084 | `dm_snr_mean=5,0635`; `dm_snr_skewness=36,3001` |

În exemplele FP, valori extreme ale curbei DM-SNR au produs alarme pentru candidați RFI. În exemplele FN, pulsarii au primit scoruri sub prag, ceea ce arată suprapunerea caracteristicilor dintre clase; aceste cazuri nu stabilesc singure cauza erorii.

HTRU2 conține o singură clasă binară pozitivă agregată (pulsar versus RFI/zgomot), fără subtipuri etichetate. Un detector generic produce un singur scor scalar `s(x)` pentru abaterea de la structura învățată; scorul nu identifică motivul anomaliei și nu atribuie clase distincte unor cauze diferite. Prin urmare, detectarea generică nu este clasificare multi-tip.

O limitare importantă este contaminarea de aproximativ 9,16% a antrenării nesupervizate: PCA poate include pulsarii în direcțiile principale, iar un detector antrenat pe toate observațiile nu este echivalent cu un model one-class antrenat exclusiv pe exemple normale. Lucrări viitoare ar putea compara antrenarea one-class pe normale (cu protocol de etichete explicit), calibrarea robustă, alte metode și intervale de incertitudine. Rezultatele trebuie interpretate pentru setul și protocolul de față.

## 7. Concluzii și referințe bibliografice

În configurațiile selectate exclusiv pe validare, Isolation Forest detectează mai bine candidații pulsar decât PCA, cu AP 0,7234 față de 0,3104, dar PCA are cost de calcul mult mai mic. StandardScaler a oferit rezultate de validare mai bune decât Yeo–Johnson în artefactele generate. Selecția pragului afectează semnificativ recall-ul și FPR, așadar raportarea ambelor este esențială.

### Referințe

1. Lyon, R. J., Stappers, B. W., Cooper, S., Brooke, J. M., & Knowles, J. D. (2016). “Fifty Years of Pulsar Candidate Selection: From simple filters to a new principled real-time classification approach.” *Monthly Notices of the Royal Astronomical Society*.
2. UCI Machine Learning Repository. *HTRU2 Dataset*. https://archive.ics.uci.edu/dataset/372/htru2
3. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). “Isolation Forest.” *Proceedings of the 2008 IEEE International Conference on Data Mining*, 413–422.
4. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
5. Yeo, I.-K., & Johnson, R. A. (2000). “A new family of power transformations to improve normality or symmetry.” *Biometrika*, 87(4), 954–959.




