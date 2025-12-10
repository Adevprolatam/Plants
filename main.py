import json
import numpy as np
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Any
from scipy.interpolate import CubicSpline
from datetime import datetime, timezone, timedelta

# --- Configuración ---
app = FastAPI(title="Sensor Analytics Pro")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

FILE_NAME = 'datos.json'

# --- Modelos ---
class SensorData(BaseModel):
    lux: List[float]
    temp: List[float]
    hum: List[float]
    altura: List[float]

# --- Utilidades ---
def serializar_numpy(obj):
    if isinstance(obj, (np.integer, np.int64)):
        return int(obj)
    if isinstance(obj, (np.floating, np.float64)):
        return float(obj) if not np.isnan(obj) else None
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj

def cargar_historial():
    try:
        with open(FILE_NAME, 'r') as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError):
        return []

def guardar_historial(data):
    class NumpyEncoder(json.JSONEncoder):
        def default(self, obj):
            if isinstance(obj, (np.integer, np.int64)): return int(obj)
            if isinstance(obj, (np.floating, np.float64)): return float(obj) if not np.isnan(obj) else None
            if isinstance(obj, np.ndarray): return obj.tolist()
            return super().default(obj)
            
    with open(FILE_NAME, 'w') as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)

historial = cargar_historial()

def detectar_outliers(arr, sigma=2):
    arr = np.array(arr, dtype=float)
    if len(arr) == 0: return arr, []
    
    mean = np.nanmean(arr)
    std = np.nanstd(arr)
    
    if std == 0: return arr, [False] * len(arr)

    outliers_mask = np.abs(arr - mean) > sigma * std
    arr_clean = arr.copy()
    arr_clean[outliers_mask] = np.nan
    return arr_clean, outliers_mask.tolist()

def interpolar_spline(x, y):
    y = np.array(y)
    mask = ~np.isnan(y)
    if np.sum(mask) < 2: return y 
    try:
        cs = CubicSpline(x[mask], y[mask])
        return cs(x)
    except:
        return y

def get_hora_ecuador():
    return datetime.now(timezone(timedelta(hours=-5))).isoformat()

# --- Endpoints ---

@app.post("/api/datos")
def procesar_datos(data: SensorData):
    n = len(data.lux)
    indices = np.arange(n)
    
    # Procesamiento (Lux y Altura tienen lógica de corrección)
    lux_clean, lux_outliers = detectar_outliers(data.lux)
    altura_clean, altura_outliers = detectar_outliers(data.altura)
    
    lux_interp = interpolar_spline(indices, lux_clean)
    altura_interp = interpolar_spline(indices, altura_clean)

    # Estructura de datos
    nuevo_registro = {
        "promedio": {
            "hora": get_hora_ecuador(),
            "lux": float(np.nanmean(lux_interp)) if not np.isnan(np.nanmean(lux_interp)) else 0,
            "temp": float(np.mean(data.temp)) if data.temp else 0,
            "hum": float(np.mean(data.hum)) if data.hum else 0,
            "altura": float(np.nanmean(altura_interp)) if not np.isnan(np.nanmean(altura_interp)) else 0,
        },
        "original": {
            "lux": data.lux,
            "temp": data.temp,
            "hum": data.hum,
            "altura": data.altura
        },
        "interpolado": {
            "lux": lux_interp.tolist(),
            "altura": altura_interp.tolist(),
            "outliers": {
                "lux": lux_outliers,
                "altura": altura_outliers
            }
        }
    }

    historial.append(nuevo_registro)
    guardar_historial(historial)
    return nuevo_registro

@app.get("/simular")
def simular():
    # Datos de prueba con un "pico" (outlier) intencional en Lux/Altura y variación en Temp/Hum
    datos = SensorData(
        lux=[100, 102, 500, 200, 150, 1000], 
        temp=[20.5, 20.1, 20.2, 19.8, 20.0, 20.1], 
        hum=[30, 32, 35, 34, 30, 29], 
        altura=[10, 10.1, 9.9, 0, 10.0, 10.1] 
    )
    return procesar_datos(datos)

@app.get("/dashboard", response_class=HTMLResponse)
def dashboard():
    data_js = json.dumps(historial, default=serializar_numpy)

    html = f"""
    <!DOCTYPE html>
    <html lang="es">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Dashboard Analítico</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/css/bootstrap.min.css" rel="stylesheet">
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <link href="https://fonts.googleapis.com/css2?family=Roboto:wght@300;400;500;700&display=swap" rel="stylesheet">
        <style>
            body {{ background-color: #f0f2f5; font-family: 'Roboto', sans-serif; }}
            .main-header {{ background: white; padding: 20px; box-shadow: 0 2px 5px rgba(0,0,0,0.05); margin-bottom: 30px; }}
            .card-registro {{ background: white; border-radius: 10px; border: none; box-shadow: 0 2px 8px rgba(0,0,0,0.05); margin-bottom: 20px; transition: all 0.3s; }}
            .card-registro:hover {{ box-shadow: 0 5px 15px rgba(0,0,0,0.1); }}
            
            .stat-badge {{ padding: 5px 10px; border-radius: 6px; font-weight: 500; font-size: 0.9rem; margin-right: 10px; display: inline-flex; align-items: center; }}
            .bg-lux {{ background-color: #fff3cd; color: #856404; }}
            .bg-temp {{ background-color: #f8d7da; color: #721c24; }}
            .bg-hum {{ background-color: #e1bee7; color: #4a148c; }} /* Nuevo color para Humedad */
            .bg-altura {{ background-color: #d1ecf1; color: #0c5460; }}
            
            .btn-toggle {{ width: 100%; text-align: left; background: none; border: none; padding: 15px 25px; font-weight: 500; display: flex; justify-content: space-between; align-items: center; }}
            .btn-toggle:hover {{ background-color: #fafafa; }}
            
            .details-panel {{ border-top: 1px solid #eee; padding: 20px; background-color: #fff; border-bottom-left-radius: 10px; border-bottom-right-radius: 10px; }}
            
            .mini-table {{ font-size: 0.85rem; width: 100%; border-collapse: collapse; }}
            .mini-table th {{ background: #f8f9fa; padding: 8px; border-bottom: 2px solid #dee2e6; }}
            .mini-table td {{ padding: 8px; border-bottom: 1px solid #eee; text-align: center; }}
            .outlier-row {{ background-color: #fff5f5; color: red; }}
        </style>
    </head>
    <body>

        <div class="main-header sticky-top">
            <div class="container d-flex justify-content-between align-items-center">
                <h3 class="m-0 fw-bold text-primary">📊 Sensor Analytics</h3>
                <span class="badge bg-secondary">{len(historial)} Registros Totales</span>
            </div>
        </div>

        <div class="container mb-5">
            <div class="card p-3 mb-4 shadow-sm border-0">
                <h5 class="card-title text-secondary mb-3">📈 Tendencias Históricas (Promedios)</h5>
                <div id="globalChart" style="height: 350px;"></div>
            </div>

            <h5 class="text-secondary mb-3">📋 Historial Detallado</h5>
            <div id="listaRegistros"></div>
            
        </div>

        <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.0/dist/js/bootstrap.bundle.min.js"></script>

        <script>
            const datos = {data_js};

            // --- A. RENDERIZAR GRÁFICA GLOBAL (Con los 4 valores) ---
            function renderGlobal() {{
                const fechas = datos.map(d => d.promedio.hora);
                const avgLux = datos.map(d => d.promedio.lux);
                const avgAlt = datos.map(d => d.promedio.altura);
                const avgHum = datos.map(d => d.promedio.hum); // Humedad
                const avgTemp = datos.map(d => d.promedio.temp);

                // Trazas para Lux, Altura, Humedad (en eje Y1)
                const traceLux = {{ x: fechas, y: avgLux, name: 'Lux Prom', type: 'scatter', line: {{color: '#ffc107'}} }};
                const traceAlt = {{ x: fechas, y: avgAlt, name: 'Altura Prom', type: 'scatter', line: {{color: '#0dcaf0'}} }};
                const traceHum = {{ x: fechas, y: avgHum, name: 'Humedad Prom', type: 'scatter', line: {{color: '#9c27b0'}} }};
                
                // Traza para Temperatura (en eje Y2)
                const traceTemp = {{ x: fechas, y: avgTemp, name: 'Temp Prom', type: 'scatter', line: {{color: '#dc3545'}}, yaxis: 'y2' }};

                const layout = {{
                    margin: {{t: 20, l: 40, r: 40, b: 40}},
                    xaxis: {{ showgrid: false }},
                    yaxis: {{ title: 'Lux / Altura / Humedad' }},
                    yaxis2: {{ title: 'Temp °C', overlaying: 'y', side: 'right', showgrid: false }},
                    legend: {{ orientation: 'h', y: 1.1 }}
                }};

                Plotly.newPlot('globalChart', [traceLux, traceAlt, traceHum, traceTemp], layout, {{responsive: true}});
            }}

            // --- B. RENDERIZAR TARJETAS (Con los 4 valores) ---
            function renderCards() {{
                const container = document.getElementById('listaRegistros');
                
                [...datos].reverse().forEach((item, index) => {{
                    const realIndex = datos.length - 1 - index;
                    const p = item.promedio;
                    const fecha = new Date(p.hora).toLocaleString();
                    
                    const cardHTML = `
                    <div class="card-registro">
                        <button class="btn-toggle" type="button" data-bs-toggle="collapse" data-bs-target="#collapse-${{realIndex}}">
                            <div>
                                <div class="fw-bold text-dark">📅 ${{fecha}}</div>
                                <small class="text-muted">ID: ${{realIndex}}</small>
                            </div>
                            <div>
                                <span class="stat-badge bg-lux">☀️ ${{p.lux.toFixed(1)}}</span>
                                <span class="stat-badge bg-altura">📏 ${{p.altura.toFixed(1)}}</span>
                                <span class="stat-badge bg-hum">💧 ${{p.hum ? p.hum.toFixed(1) : 0}}%</span> 
                                <span class="stat-badge bg-temp">🌡️ ${{p.temp.toFixed(1)}}°C</span> 
                                <span class="text-primary small ms-2">Ver Detalles ▼</span>
                            </div>
                        </button>

                        <div class="collapse" id="collapse-${{realIndex}}">
                            <div class="details-panel">
                                <div class="row">
                                    <div class="col-lg-6 mb-4">
                                        <h6 class="text-center text-secondary">Análisis de Iluminación</h6>
                                        <div id="chart-lux-${{realIndex}}" style="height: 300px;"></div>
                                    </div>
                                    
                                    <div class="col-lg-6 mb-4">
                                        <h6 class="text-center text-secondary">Análisis de Altura</h6>
                                        <div id="chart-altura-${{realIndex}}" style="height: 300px;"></div>
                                    </div>
                                    
                                    <div class="col-12">
                                        <h6 class="text-secondary border-bottom pb-2">📋 Tabla de Datos Crudos vs Interpolados</h6>
                                        <div class="table-responsive">
                                            <table class="mini-table">
                                                <thead>
                                                    <tr>
                                                        <th>#</th>
                                                        <th>Lux (Orig)</th>
                                                        <th>Lux (Calc)</th>
                                                        <th>Altura (Orig)</th>
                                                        <th>Altura (Calc)</th>
                                                        <th>Humedad (%)</th>
                                                        <th>Temp (°C)</th>
                                                        <th>Estado</th>
                                                    </tr>
                                                </thead>
                                                <tbody id="table-body-${{realIndex}}"></tbody>
                                            </table>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                    </div>
                    `;
                    
                    container.insertAdjacentHTML('beforeend', cardHTML);
                    
                    const collapseElement = document.getElementById(`collapse-${{realIndex}}`);
                    collapseElement.addEventListener('shown.bs.collapse', () => {{
                        dibujarDetalle(realIndex);
                    }});
                }});
            }}

            // --- C. DIBUJAR DETALLES (Gráficas + Tabla) ---
            function dibujarDetalle(idx) {{
                const item = datos[idx];
                const x = Array.from({{length: item.original.lux.length}}, (_, i) => i + 1);
                
                // 1. Gráfica LUX
                const coloresLux = item.interpolado.outliers.lux.map(isOut => isOut ? 'red' : '#1976D2');
                const traceLuxOrig = {{ x: x, y: item.original.lux, mode: 'markers', name: 'Original', marker: {{ color: coloresLux, size: 8 }} }};
                const traceLuxInterp = {{ x: x, y: item.interpolado.lux, mode: 'lines', name: 'Interpolado', line: {{ color: '#FFC107', width: 3, shape: 'spline' }} }};
                Plotly.newPlot(`chart-lux-${{idx}}`, [traceLuxOrig, traceLuxInterp], {{ margin: {{t:20, b:30, l:30, r:10}}, showlegend: true }}, {{displayModeBar: false}});

                // 2. Gráfica ALTURA
                const coloresAlt = item.interpolado.outliers.altura.map(isOut => isOut ? 'red' : '#00796B');
                const traceAltOrig = {{ x: x, y: item.original.altura, mode: 'markers', name: 'Original', marker: {{ color: coloresAlt, size: 8 }} }};
                const traceAltInterp = {{ x: x, y: item.interpolado.altura, mode: 'lines', name: 'Interpolado', line: {{ color: '#0dcaf0', width: 3, shape: 'spline' }} }};
                Plotly.newPlot(`chart-altura-${{idx}}`, [traceAltOrig, traceAltInterp], {{ margin: {{t:20, b:30, l:30, r:10}}, showlegend: true }}, {{displayModeBar: false}});

                // 3. Llenar Tabla (incluye Humedad y Temperatura)
                const tbody = document.getElementById(`table-body-${{idx}}`);
                tbody.innerHTML = ''; 
                
                for(let i=0; i < x.length; i++) {{
                    const isOutlier = item.interpolado.outliers.lux[i] || item.interpolado.outliers.altura[i];
                    const rowClass = isOutlier ? 'outlier-row' : '';
                    const estado = isOutlier ? '⚠️ Outlier' : 'OK';
                    
                    const row = `
                        <tr class="${{rowClass}}">
                            <td>${{i+1}}</td>
                            <td>${{item.original.lux[i].toFixed(1)}}</td>
                            <td>${{item.interpolado.lux[i].toFixed(1)}}</td>
                            <td>${{item.original.altura[i].toFixed(1)}}</td>
                            <td>${{item.interpolado.altura[i].toFixed(1)}}</td>
                            <td>${{item.original.hum[i].toFixed(1)}}%</td> 
                            <td>${{item.original.temp[i].toFixed(1)}}°C</td> 
                            <td>${{estado}}</td>
                        </tr>
                    `;
                    tbody.insertAdjacentHTML('beforeend', row);
                }}
            }}

            // Iniciar
            renderGlobal();
            renderCards();

        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html)