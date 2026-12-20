# Învățare nesupervizată pentru detectarea anomaliilor

## 1. Introducere

Detectarea anomaliilor (anomaly detection) urmărește identificarea observațiilor care se abat semnificativ de la comportamentul obișnuit al datelor. Aplicațiile includ monitorizarea echipamentelor industriale, detectarea fraudelor, securitatea informatică, analiza imaginilor și monitorizarea mediului. Deoarece anomaliile sunt adesea rare și costisitor de etichetat, metodele nesupervizate permit identificarea acestora fără antrenarea unui clasificator supervizat.

Un detector de anomalii atribuie un scor numeric s(x) unei observații x. Scorurile mai mari indică abateri mai mari față de comportamentul normal. Decizia binară se obține prin compararea scorului cu un prag γ: observația este declarată anomalie dacă s(x) > γ. Pragul controlează compromisul dintre anomaliile nedetectate și alarmele false.

Obiectivul acestei teme este formularea unei probleme de detectare a anomaliilor pe un set de date ales de student, implementarea, prezentarea și compararea a cel puțin două metode distincte de învățare nesupervizată. Antrenarea exclusiv pe exemple cunoscute ca fiind normale este permisă ca abordare cu o singură clasă (one-class learning).

## 2. Setul de date

Alegeți orice set de date disponibil public, de pe Kaggle, UCI Machine Learning Repository sau dintr-o altă sursă de date, care permite formularea unei probleme relevante de detectare a anomaliilor. Domeniul de aplicare și tipul datelor (tabelare, serii temporale, imagini etc.) sunt la alegerea studentului.

Precizați denumirea setului de date, sursa și linkul de acces, dimensiunea, variabilele disponibile, unitatea de analiză și semnificația unei anomalii în contextul ales. Justificați alegerea setului de date. Sunt recomandate seturile cu etichete de referință pentru evaluare; sunt acceptate și date fără etichete, cu o procedură de evaluare justificată.

## 3. Metode propuse pentru detectarea anomaliilor

În tabelul de mai jos, găsiți unele din cele mai reprezentative metode nesupervizate de învățare automată. Folosiți cel puțin două metode de învățare nesupervizate (puteți explora și alte metode decât cele menționate). Pentru fiecare metodă, prezentați un scurt breviar teoretic: precizați modelul matematic sau funcția obiectiv, descrieți algoritmul de antrenare, definiți scorul de anomalie, explicați hiperparametrii și discutați ipotezele și limitările.

| Metodă | Scor de anomalie / principiu |
| --- | --- |
| Analiza componentelor principale (PCA) | Pătratul erorii de reconstrucție după proiecția pe componentele principale reținute. |
| K-means | Pătratul distanței până la cel mai apropiat centroid învățat. |
| Gaussian Mixture Model (GMM) | Log-verosimilitatea cu semn schimbat pentru distribuția de amestec estimată. |
| Isolation Forest | Scor bazat pe izolare, obținut din arbori de partiționare aleatoare; căile mai scurte indică observații neobișnuite. |
| One-Class SVM | Funcția de decizie cu semn schimbat, raportată la frontiera învățată a datelor nominale. |
| Autoencoder | Pătratul erorii de reconstrucție dintre intrare și ieșirea decodorului. |

## 4. Cerințe

### 4.1. Explorarea și preprocesarea datelor

* Examinați setul de date, identificați valorile lipsă și analizați distribuția caracteristicilor. Raportați numărul de observații și, dacă există etichete, proporția anomaliilor și a observațiilor normale.
* Definiți explicit ce reprezintă o anomalie și unitatea de detecție (observație, fereastră temporală, imagine etc.). Tratați explicit etichetele lipsă; nu le considerați implicit normale.
* Împărțiți datele în seturi disjuncte de antrenare, validare și testare. Respectați ordinea temporală sau gruparea observațiilor, dacă este cazul. În abordarea one-class utilizați date normale pentru antrenare; în abordarea nesupervizată nu folosiți etichetele la antrenare. Raportați dimensiunile seturilor și distribuția claselor, dacă este cunoscută.
* Excludeți etichetele și variabilele care dezvăluie direct rezultatul din intrările modelelor. Justificați utilizarea identificatorilor și a informațiilor temporale. Estimați parametrii de imputare, scalare și reducere a dimensionalității exclusiv pe datele de antrenare.

### 4.2. Reprezentarea caracteristicilor

* Construiți o reprezentare adecvată tipului de date. De exemplu, puteți utiliza variabilele originale standardizate, caracteristici statistice pentru ferestre temporale sau caracteristici extrase din imagini. Justificați alegerile.
* Investigați, dacă este relevant, influența unei reprezentări alternative a datelor asupra performanței de detecție. Comparați metodele folosind aceeași unitate de detecție și aceleași date de testare.

### 4.3. Antrenarea modelelor și analiza sensibilității

* Implementați și antrenați cel puțin două metode distincte de detectare a anomaliilor. Este permisă utilizarea bibliotecilor Python, însă scorul de anomalie și procedura de stabilire a pragului trebuie explicate și implementate explicit.
* Stabiliți pragul pe baza scorurilor din setul de validare (de exemplu, percentila 95 a scorurilor normale, dacă acestea sunt cunoscute). Pentru date fără etichete, justificați pragul prin proporția estimată de anomalii sau o altă regulă adecvată. Investigați cel puțin trei valori ale pragului. Nu folosiți etichetele de testare pentru alegerea acestuia.
* Investigați cel puțin un hiperparametru important pentru fiecare metodă, precum numărul de componente principale, de clustere sau de componente ale amestecului. Explicați modul de alegere fără a utiliza etichetele de testare.
* Repetați experimentul de cel puțin 5 ori, folosind inițializări sau partiționări adecvate, comune celor două metode. Raportați media și abaterea standard ale principalelor metrici.

## 5. Evaluarea performanței

Dacă sunt disponibile etichete de referință, considerați anomalia drept clasa pozitivă. Fie TP, TN, FP și FN numărul de rezultate adevărat pozitive, adevărat negative, fals pozitive și, respectiv, fals negative. Raportați următoarele metrici pe setul de testare, fără a folosi etichetele sale pentru antrenare sau calibrare.

| Metrică | Definiție / interpretare |
| --- | --- |
| Acuratețe (Accuracy) | (TP + TN) / (TP + TN + FP + FN) |
| Precizie (Precision) | TP / (TP + FP): proporția alarmelor corecte. |
| Sensibilitate (Recall) | TP / (TP + FN): proporția anomaliilor detectate. |
| Scor F1 | 2 × precizie × sensibilitate / (precizie + sensibilitate). |
| Rata alarmelor false | FP / (FP + TN): proporția observațiilor normale semnalate. |
| AUROC | Aria de sub curba ROC; măsoară capacitatea de discriminare pe baza scorurilor, pentru diferite praguri. |
| Precizie medie (AP) | Sinteză a curbei precizie–sensibilitate; raportați proporția clasei pozitive ca valoare de referință. |

Acuratețea singură nu este suficientă pentru date dezechilibrate. Dacă există etichete, prezentați matricele de confuzie, curbele ROC și precizie–sensibilitate. Pentru toate seturile de date prezentați distribuțiile scorurilor de anomalie, un tabel comparativ și timpii de antrenare și de inferență.

În absența etichetelor de referință, nu raportați metrici precum F1, AUROC sau precizie ca și cum ar fi cunoscute clasele reale. Propuneți o evaluare justificată, de exemplu injectarea controlată de anomalii într-un set de testare (raportând separat rezultatele sintetice), validarea de către un expert sau analiza calitativă a observațiilor semnalate și a stabilității rezultatelor. Nu interpretați acordul dintre metode ca dovadă a corectitudinii detecției.

## 6. Interpretarea rezultatelor

* Comparați metodele selectate în condiții identice de evaluare. Discutați caracteristicile și hiperparametrii care influențează performanța, precum și compromisul dintre sensibilitate și alarmele false.
* Dacă există mai multe tipuri de anomalii etichetate, analizați separat performanța pentru fiecare tip. Explicați de ce un detector generic de anomalii nu este neapărat un clasificator al tipurilor de anomalii.
* Analizați cazuri reprezentative de rezultate fals pozitive și fals negative, dacă există etichete. În caz contrar, analizați observațiile cu scoruri extreme și cazurile în care metodele nu sunt de acord. Discutați limitările și particularitățile domeniului ales.

## 7. Livrabile

Predați un raport tehnic în limba română și cod Python reproductibil (scripturi sau un notebook). Raportul trebuie să conțină:

* Formularea problemei, descrierea setului de date și linkul către sursa acestuia, analiza exploratorie și deciziile privind preprocesarea.
* Un scurt breviar teoretic pentru fiecare metodă selectată, inclusiv formularea matematică, scorul de anomalie și hiperparametrii relevanți.
* Reprezentarea caracteristicilor și protocolul de antrenare, validare și testare.
* Rezultate cantitative, tabele comparative, grafice și analiza sensibilității.
* Discuția rezultatelor, limitări, concluzii și referințe bibliografice.

Codul trebuie să reproducă metricile și figurile raportate pornind de la setul de date ales. Includeți instrucțiuni de acces la date și de rulare a codului.