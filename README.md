# Auditoría y extensión de un sistema DDA con Fuzzy Q-Learning y Sistemas Difusos Genéticos

**IPD434 Seminario de Soft Computing — Universidad Técnica Federico Santa María**

**Autora:** Gabriela Ignacia González Cohen (Rol USM: 202004040-0) · gabriela.gonzalezc@usm.cl

Este repositorio contiene el informe y el código reproducible de la auditoría y extensión del sistema de ajuste dinámico de dificultad (*Dynamic Difficulty Adjustment*, DDA) propuesto por:

> F. A. Damastuti et al., *"Dynamic Level of Difficulties Using Q-Learning and Fuzzy Logic"*, IEEE Access, vol. 12, pp. 137775–137789, 2024.

El documento del informe se encuentra disponible en [`paper/Gabriela_Gonzalez_Informe.pdf`](paper/Gabriela_Gonzalez_Informe.pdf).

---

## Resumen
El artículo base combina Q-learning con un controlador difuso Sugeno para ajustar el clima (dificultad) de un juego de gestión de pesca en realidad virtual (VR). La auditoría muestra que, en la base de reglas publicada, la salida depende casi exclusivamente de la habilidad estimada: la rama de Q-learning mueve la salida como máximo **0.043** de su rango y cuesta 20 acciones simuladas por decisión.

Como extensión se construye un simulador abierto y totalmente especificado con jugadores sintéticos heterogéneos y se comparan, con presupuesto de entrenamiento igualado y 10 semillas independientes:

| Controlador | TFH | Δ vs. réplica | p |
|---|---:|---:|---:|
| Réplica del artículo base (Q + difusa) | 12.7 | — | — |
| Q-learning (estado corregido) | 11.2 | −12 % | 0.02 |
| Fuzzy Q-learning (FQL) | 14.0 | +10 % | <0.01 |
| **Sistema difuso genético (GFS)** | **15.3** | **+20 %** | **<0.01** |
| Híbrido FQL + GA | 15.1 | +18 % | <0.01 |
| Oráculo (privilegiado) | 25.9 | +103 % | <0.01 |

El GFS mejora la métrica de compromiso (horas totales en *flow*, TFH) en **+20 %** frente a la réplica del artículo base (10/10 semillas, $d_z = 3.8$), con menos frustración y $\approx 5\times$ menos barcos destruidos. Los resultados se basan en simulación y no reemplazan un estudio con jugadores humanos.

---

## Estructura

```
.
├── README.md
├── requirements.txt                  # dependencias de Python
├── paper/
│   ├── main.tex                      # fuente LaTeX del informe (IEEEtran)
│   ├── Gabriela_Gonzalez_Informe.pdf # informe compilado (5 páginas)
│   ├── IEEEtran.cls                  # plantilla IEEE
│   └── figures/                      # figuras 1-4 en español (PDF + PNG)
└── code/
    ├── ddalib.py                     # simulador, controladores (réplica, difuso, Q-learning, FQL, GFS, oráculo) y GA
    ├── run_seed.py                   # entrena y evalúa una semilla
    ├── analysis.py                   # estadística pareada (Wilcoxon), redundancia de Q, latencia y figuras
    ├── make_figures_es.py            # regenera las figuras del informe con etiquetas en español
    ├── results/                      # JSON por semilla, summary.json y trayectorias
    ├── cache/                        # estado entrenado por semilla (.pkl)
    └── figures/                      # figuras generadas por los scripts de análisis
```

---

## Reproducir los resultados

Requiere **Python 3.10+**:

```bash
pip install -r requirements.txt
cd code

# Opción A: reentrenar desde cero (~1 min por semilla, 10 semillas)
python run_seed.py 0 1 2 3 4 5 6 7 8 9
python analysis.py          # tablas, tests de Wilcoxon, latencia y figuras

# Opción B: usar los resultados ya incluidos (results/ y cache/)
python analysis.py
```

Para regenerar las **figuras del informe en español**:

```bash
cd code
python make_figures_es.py   # escribe en code/figures/
```

> `analysis.py` genera fig1–fig7 con etiquetas en inglés en `code/figures/`;
> `make_figures_es.py` regenera fig1–fig4 con etiquetas en español en esa misma carpeta.
> Las figuras que usa el informe ya están incluidas en `paper/figures/`.

---

## Supuestos importantes

- El paper base **no publica** las reglas económicas, las fórmulas de daño ni las condiciones de parada; esas reglas están especificadas en `ddalib.py` y en el informe.
- Los jugadores son **sintéticos**: los resultados evalúan el desempeño de los algoritmos, no el disfrute real de una persona.
- La réplica del sistema original (Q-total, entrada de habilidad, dinámica del barco) es una **reconstrucción** a partir de lo publicado.
