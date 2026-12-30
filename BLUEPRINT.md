# BLUEPRINT — Predictor_ruleta

## Descripción
Aplicación de escritorio para registrar resultados de ruleta, analizar vecinos y generar predicciones. Las predicciones son estadísticas/probabilísticas: no hay garantía de acierto.

## Entrada y capa visual
- `Main.py`: punto de entrada principal con interfaz Tkinter.
- `Simulador.py`: punto de entrada por consola para simulaciones sobre historiales.

## Dominio y servicios
- `Entity/Predictor.py`: orquesta carga de historial, contador, vecinos, modelos y reportes.
- `Entity/Modelo.py`: prepara datos y entrena y guarda modelos Keras. `Predictor.py` carga el modelo y lo usa para inferencia.
- `Entity/Contador.py`: mantiene números ingresados, tiradas de la partida y contadores de aciertos; calcula efectividad.
- `Entity/Reporte.py`: genera reportes de la sesión.
- `Entity/Vecinos.py`: tablas de vecinos por distancia y colores de ruleta.
- `Config.py`: resuelve rutas de la aplicación y descubre archivos Excel en `Data/`.

## Datos y artefactos
- `Data/`: historiales Excel de `Electromecanica` y `Crupier`, con hoja y columna `Salidos`. El filtro también admite planillas de ruleta electrónica si se agregan.
- `Models/`: modelos generados/almacenados por la aplicación.

## Dependencias
- Tiempo de ejecución según `requirements.txt`: `numpy==1.26.4`, `pandas==2.2.2`, `openpyxl==3.1.5`, `scikit-learn==1.5.1`, `tensorflow==2.17.0`, entre otras.
- La interfaz usa Tkinter (incluida habitualmente con Python; no figura en `requirements.txt`).
- Las pruebas usan solo la biblioteca estándar (`unittest`, `tempfile`, `unittest.mock`).

## Pruebas de regresión
- Archivo: `tests/test_regresiones.py`.
- Comando aislado: `python -m unittest discover -v`.
- Cobertura:
  - `Config.get_ruleta_types` y `Config.get_excel_file` con `tempfile` y `Config.get_application_path` parcheado; no leen ni modifican Excel reales.
  - `Contador`: alta y deshacer de una tirada nueva conservando el historial; efectividad en cero y distinto de cero.
- Fuera de alcance de estas pruebas: interfaz Tkinter, simulación completa y entrenamiento e inferencia con TensorFlow.
