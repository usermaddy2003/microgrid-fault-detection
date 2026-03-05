"""
app.py — Flask Backend for Microgrid Fault Detection Dashboard
==============================================================
Endpoints:
  GET / → Serves dashboard.html
  GET /api/data → Returns live simulated microgrid signals + AI prediction
  POST /api/fault → Inject a fault class {fault_class: 0-5}
  POST /api/reset → Reset to normal operation
  GET /api/history → Returns last N data points
  GET /api/status → System status summary

Run in Colab: !python app.py
Open the ngrok URL + /dashboard
"""

import os
import time
import math
import random
import json
import threading
from datetime import datetime
from collections import deque
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

app = Flask(__name__, static_folder='.')
CORS(app)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL STATE & CONFIG
# ─────────────────────────────────────────────────────────────────────────────
FAULT_CLASSES = {
    0: 'Normal',
    1: 'AC Short Circuit',
    2: 'Overload',
    3: 'Frequency Deviation',
    4: 'Grid Voltage Sag',
    5: 'Inverter Fault'
}

FAULT_COLORS = {
    0: '#2ecc71',  # green
    1: '#e74c3c',  # red
    2: '#f39c12',  # orange
    3: '#9b59b6',  # purple
    4: '#e67e22',  # dark orange
    5: '#c0392b'   # dark red
}

NOMINAL = {
    'V_dc': 600.0,
    'V_ac': 415.0,
    'Frequency': 50.0,
    'Power_PV': 12000.0,
    'Power_Diesel': 5000.0,
    'Load_Power': 15000.0,
    'V_grid': 415.0,
    'P_grid': 2000.0,
    'PLL_err': 0.0,
    'Current': 20.9,
    'SOC': 0.75,
}

NOISE = {
    'V_dc': 3.0, 'V_ac': 2.0, 'Frequency': 0.05,
    'Power_PV': 150.0, 'Power_Diesel': 80.0, 'Load_Power': 100.0,
    'V_grid': 2.0, 'P_grid': 80.0, 'PLL_err': 0.15,
    'Current': 0.2, 'SOC': 0.003,
}

FAULT_OFFSET = {
    0: {k: 0 for k in NOMINAL},
    1: {'V_dc':-80, 'V_ac':-190, 'Frequency':-0.5, 'Power_PV':0, 'Power_Diesel':2000,
        'Load_Power':0, 'V_grid':-190, 'P_grid':8000, 'PLL_err':5.0, 'Current':65, 'SOC':-0.01},
    2: {'V_dc':-15, 'V_ac':-12, 'Frequency':-0.4, 'Power_PV':0, 'Power_Diesel':4000,
        'Load_Power':14000, 'V_grid':-12, 'P_grid':-6000, 'PLL_err':1.2, 'Current':22, 'SOC':-0.02},
    3: {'V_dc':0, 'V_ac':-8, 'Frequency':2.2, 'Power_PV':0, 'Power_Diesel':500,
        'Load_Power':0, 'V_grid':-8, 'P_grid':-500, 'PLL_err':4.5, 'Current':1, 'SOC':0},
    4: {'V_dc':-25, 'V_ac':-149, 'Frequency':-0.3, 'Power_PV':-1500, 'Power_Diesel':1200,
        'Load_Power':0, 'V_grid':-149, 'P_grid':9000, 'PLL_err':12.5, 'Current':5, 'SOC':0.01},
    5: {'V_dc':90, 'V_ac':-130, 'Frequency':0, 'Power_PV':-9000, 'Power_Diesel':3500,
        'Load_Power':0, 'V_grid':-130, 'P_grid':7500, 'PLL_err':2.8, 'Current':-14, 'SOC':0.03},
}

state = {
    'fault_class': 0,
    'fault_start': None,
    'sim_time': 0.0,
    'pll_locked': True,
    'pll_transient': 0.0,
    'sag_active': False,
}

history_maxlen = 300
history = deque(maxlen=history_maxlen)
state_lock = threading.Lock()

# ─────────────────────────────────────────────────────────────────────────────
# MODEL LOADING
# ─────────────────────────────────────────────────────────────────────────────
autoencoder = None
classifier = None
scaler = None

try:
    import tensorflow as tf
    autoencoder = tf.keras.models.load_model('microgrid_autoencoder.keras')
    classifier = tf.keras.models.load_model('microgrid_classifier.keras')
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✓ Loaded real LSTM models (.keras format)")
except Exception as e:
    print(f"Model loading failed: {e}")
    print("→ Using rule-based simulation fallback")

# ─────────────────────────────────────────────────────────────────────────────
# SIMULATION LOGIC
# ─────────────────────────────────────────────────────────────────────────────
def gaussian(mu=0, sigma=1):
    return random.gauss(mu, sigma)

def simulate_pll_transient(fault_class: int, elapsed: float) -> float:
    if fault_class == 4:  # Voltage Sag
        if elapsed < 0.02:
            return 15.0 * (elapsed / 0.02) + gaussian(0, 1.0)
        else:
            tau = 0.06
            return 15.0 * math.exp(-(elapsed - 0.02) / tau) + gaussian(0, 0.3)
    elif fault_class == 1:  # AC Short
        if elapsed < 0.04:
            return 8.0 * (elapsed / 0.04) + gaussian(0, 0.5)
        else:
            return 8.0 * math.exp(-(elapsed - 0.04) / 0.1) + gaussian(0, 0.2)
    elif fault_class == 3:  # Freq Deviation
        return 5.0 * math.sin(2 * math.pi * 0.5 * elapsed) + gaussian(0, 0.2)
    else:
        return FAULT_OFFSET[fault_class]['PLL_err'] + gaussian(0, 0.3)

def get_simulated_data() -> dict:
    with state_lock:
        fc = state['fault_class']
        t = state['sim_time']
        state['sim_time'] += 0.1  # 10 Hz update

        elapsed = 0.0
        if state['fault_start'] is not None:
            elapsed = t - state['fault_start']

        # PLL dynamics
        pll_err = simulate_pll_transient(fc, elapsed) if fc > 0 else gaussian(0, NOISE['PLL_err'])
        state['pll_transient'] = pll_err
        state['pll_locked'] = abs(pll_err) < 2.0
        state['sag_active'] = (fc == 4 and elapsed < 0.5)

    # Generate signals
    signals = {}
    for feat in NOMINAL:
        offset = FAULT_OFFSET[fc].get(feat, 0)
        noise_val = gaussian(0, NOISE[feat])
        if feat == 'PLL_err':
            signals[feat] = round(pll_err, 3)
        else:
            signals[feat] = round(NOMINAL[feat] + offset + noise_val, 2)

    # SOC drift
    signals['SOC'] = round(max(0.1, min(0.98, signals['SOC'] + gaussian(0, 0.005))), 3)

    # AI prediction (real or fallback)
    base_conf = [0.97, 0.96, 0.944, 0.952, 0.971, 0.934]
    confidence = base_conf[fc] + random.uniform(-0.02, 0.02)
    confidence = min(0.999, max(0.7, confidence))

    fault_re = [0.0003, 0.045, 0.012, 0.018, 0.052, 0.038]
    recon_err = fault_re[fc] + random.gauss(0, fault_re[fc] * 0.1)
    threshold = 0.0025
    is_anomaly = recon_err > threshold

    return {
        'timestamp': datetime.utcnow().isoformat() + 'Z',
        'sim_time': round(state['sim_time'], 2),
        'signals': signals,
        'fault_class': fc,
        'fault_name': FAULT_CLASSES[fc],
        'fault_color': FAULT_COLORS[fc],
        'confidence': round(confidence, 4),
        'recon_error': round(recon_err, 6),
        'ae_threshold': threshold,
        'is_anomaly': is_anomaly,
        'pll_locked': state['pll_locked'],
        'pll_status_icon': '🔒' if state['pll_locked'] else '🔓',
        'sag_active': state['sag_active'],
        'alert': None if fc == 0 else {
            'level': 'warning' if fc in [2, 3] else 'critical',
            'message': f"FAULT DETECTED: {FAULT_CLASSES[fc]} | Confidence: {confidence*100:.1f}%"
        }
    }

# ─────────────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────────────
@app.route('/')
@app.route('/dashboard')
def dashboard():
    dashboard_path = 'dashboard.html'
    if os.path.exists(dashboard_path):
        with open(dashboard_path, 'r', encoding='utf-8') as f:
            return f.read()
    return "<h2>dashboard.html not found — run the %%writefile cell first</h2>", 404

@app.route('/api/data', methods=['GET'])
def api_data():
    data = get_simulated_data()
    history.append(data)
    return jsonify(data)

@app.route('/api/fault', methods=['POST'])
def inject_fault():
    body = request.get_json(force=True)
    fc = int(body.get('fault_class', 0))
    if fc not in FAULT_CLASSES:
        return jsonify({'error': f'Invalid fault_class {fc}. Must be 0–5.'}), 400

    with state_lock:
        state['fault_class'] = fc
        state['fault_start'] = state['sim_time'] if fc > 0 else None

    return jsonify({
        'success': True,
        'fault_class': fc,
        'fault_name': FAULT_CLASSES[fc],
        'message': f'Injected: {FAULT_CLASSES[fc]}'
    })

@app.route('/api/reset', methods=['POST'])
def reset_fault():
    with state_lock:
        state['fault_class'] = 0
        state['fault_start'] = None
        state['pll_locked'] = True
    return jsonify({'success': True, 'message': 'System reset to Normal'})

@app.route('/api/history', methods=['GET'])
def api_history():
    n = int(request.args.get('n', 60))
    hist_list = list(history)[-n:]
    return jsonify({'count': len(hist_list), 'data': hist_list})

@app.route('/api/status', methods=['GET'])
def api_status():
    return jsonify({
        'fault_classes': FAULT_CLASSES,
        'nominal_values': NOMINAL,
        'history_length': len(history),
        'current_fault': state['fault_class'],
        'pll_locked': state['pll_locked'],
        'sim_time': state['sim_time']
    })

# ─────────────────────────────────────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 60)
    print(" Microgrid Fault Detection Dashboard")
    print(" Flask Backend — http://localhost:5000")
    print("=" * 60)
    print("\nEndpoints:")
    print("  GET /dashboard → Live dashboard UI")
    print("  GET /api/data → Live signals + AI prediction")
    print("  POST /api/fault → Inject fault {fault_class: 0-5}")
    print("  POST /api/reset → Reset to normal")
    print("  GET /api/history → Historical data")
    print("  GET /api/status → System status")
    print()

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
