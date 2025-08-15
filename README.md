# pvalue · Simulador Interactivo del p-valor (Shiny para Python + Shinylive)

Este repositorio contiene el código fuente del simulador de p-valor desarrollado con **Shiny para Python** y empaquetado con **Shinylive** para su despliegue en **GitHub Pages** (sin servidor).

## Estructura
```
pvalue/
├─ app/
│  └─ app.py           # Aplicación Shiny (Python)
├─ .github/
│  └─ workflows/
│     └─ deploy-shinylive.yml  # Flujo de despliegue automático a GitHub Pages
└─ README.md
```

## Despliegue automático a GitHub Pages
1. Cree el repositorio en GitHub (por ejemplo, `diegomezapy/pvalue`) y suba estos archivos.
2. En **Settings → Pages**, seleccione **Source: GitHub Actions** (si está disponible).
3. En cada push a `main`, el flujo **deploy-shinylive.yml**:
   - Instala `shinylive`.
   - Exporta la app (carpeta `app/`) a un sitio estático (`site/`) usando `shinylive export`.
   - Publica el artefacto estático en **GitHub Pages**.

La app quedará disponible en: `https://diegomezapy.github.io/pvalue/` (recuerde habilitar HTTPS).

> **Nota de rendimiento:** la primera carga puede tardar más por la descarga de Pyodide y paquetes científicos (SciPy/NumPy/Matplotlib).

## Prueba local (opcional)
```bash
pip install shinylive
shinylive export app site
python -m http.server --directory site --bind localhost 8008
# Navegue a http://localhost:8008
```

## Créditos y referencias
- Uso de `shinylive export` para generar el sitio estático.  
- Despliegue a GitHub Pages vía GitHub Actions (flujo estándar).
