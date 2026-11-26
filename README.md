# Reconocimiento de CAPTCHA con Transfer Learning

Proyecto final del Modulo 8 (Machine Learning). Reconocimiento end-to-end de CAPTCHAs de texto de
6 caracteres, sin segmentacion previa, comparando familias de backbone, cabezas de secuencia,
resoluciones, augmentacion y ensambles.

## Dataset

[`ahwardev/multi-color-text-captcha`](https://www.kaggle.com/datasets/ahwardev/multi-color-text-captcha) (CC-BY-SA-4.0)

- **11.048 imagenes** de 300x90 px, 6 caracteres cada una
- **55 clases**: `0-9`, `A-Z` y un subconjunto de minusculas (`b c e g h i j k l n o p r s t v w x y`)
- Cada caracter en un color distinto, fondo casi uniforme, con **distorsion ondulada**, caracteres
  solapados y curvas finas de ruido
- Split por texto (sin fuga): **8.839 train / 1.104 val / 1.105 test**

## Resultados (exact match en test; 1 imagen = 0.09%)

| Etapa | Exp | Modelo | test char | test exacto |
|---|---|---|---|---|
| v1 | E0 | Baseline ResNet18 64x192 | 68.21% | 8.51% |
| v1 | E4 | + resolucion 96x288 | 81.73% | 26.97% |
| v2 | E10 | + detalle (stride 16) + BiLSTM + atencion | 96.80% | 82.71% |
| v3 | F1 | fine-tune 160x480 | 97.12% | 84.62% |
| v3 | F0+F1 | ensamble por promedio de softmax | 97.39% | **86.06%** |
| v4 | A0 | ResNet18 **sin** pretraining (control) | 95.66% | 76.47% |
| v4 | **A1** | **ConvNeXt-T + BiLSTM** | **97.66%** | **86.97%** |
| v4 | G1 | ResNet34 160x480 | 97.50% | 86.52% |
| v4 | G2 | ResNet18 + cabeza Transformer | 97.36% | 85.70% |
| v4 | G5 | ResNet18 + augmentacion "wave" | 96.88% | 83.17% |

v5 (en curso) busca el ensamble final ConvNeXt + ResNet y el schedule completo.

## Hallazgos principales (todos medidos, no supuestos)

1. **El color no era el problema.** El pipeline convierte a gris desde la v1; el caracter que falla
   tiene *mas* contraste que el resto de su imagen (mediana +4.6; solo 30.7% por debajo) y el acierto
   no depende del contraste ni del numero de colores. Umbralizar en blanco y negro no aporta.
2. **No es un problema de localizacion.** Solo el 7.8% de los errores de un caracter estan corridos
   al caracter vecino; el 92% son confusiones de glifo (E/F, 5/S, 4/A, B/D, V/Y). Una etapa de
   deteccion (YOLO) tiene ese techo.
3. **El exact match es el producto del acierto por caracter** (`0.968^6 = 82.3%`): el cuello esta en
   el caracter, no en la decodificacion.
4. **Transfer learning: +8.15 puntos** con 25 epocas (84.62 vs 76.47). El control sin pretraining
   seguia subajustado, asi que la lectura correcta es "ahorra datos y epocas".
5. **La arquitectura manda.** ConvNeXt-T es el mejor backbone (+2.35 sobre ResNet18, +0.45 sobre
   ResNet34) y converge en 4 epocas. La columna `train` vs `val` lo explica: ResNet34 memoriza el
   train (92.8%) y se estanca en 85.4% de val (sobreajuste), ConvNeXt llega a 87.8% en train y
   generaliza a 86.1% (subajuste, o sea margen real).
6. **Mas augmentacion no siempre ayuda:** `wave aug` resta 1.45 puntos; el hard-example mining de la
   v3 tambien resto. Train y test vienen del mismo generador, la distorsion ya esta en los datos.

## Estructura del repositorio

```
captcha_transfer_learning.ipynb              v1: baseline + 6 experimentos
captcha_transfer_learning_v2.ipynb           v2: receta corregida, resolucion, BiLSTM+atencion
captcha_transfer_learning_v3.ipynb           v3: fine-tuning y ensamble
captcha_transfer_learning_v4_final.ipynb     v4: diagnostico, TTA, capacidad, ConvNeXt, control de TL
captcha_transfer_learning_v5.ipynb           v5: camino final (ConvNeXt schedule completo + ensamble)
notebooks_corregidos/                        versiones ejecutadas en Colab (con salidas)
results.csv / results.txt                    resultados de v1 y log de ejecucion de v4
splits.csv                                   split exacto usado (train/val/test)
```

## Como ejecutar

Los notebooks estan pensados para Google Colab con GPU (T4). Cada uno:

1. descarga el dataset de Kaggle (necesita `kaggle.json`, no incluido por seguridad),
2. reutiliza `splits.csv` si esta presente, para comparar sobre el mismo test,
3. guarda checkpoints en `runs/<EXP>/best.pt` y resultados en CSV,
4. exporta un zip de artefactos al final.

Los checkpoints y los zips de artefactos **no se versionan** (50-210 MB cada uno, ver `.gitignore`);
se regeneran ejecutando el notebook correspondiente.

## Metricas de reporte

- **exact match** (captcha completo correcto) y **acierto por caracter**
- **McNemar** sobre pares discordantes para sostener diferencias (con 1.105 imagenes, 1 punto = 11 imagenes)
- **curva de rechazo por confianza** y **exito de sesion con k reintentos** (`1-(1-p)^k`),
  que es lo que importa en produccion: con confianza >= 0.90 la precision sube a ~91% con ~74% de cobertura
