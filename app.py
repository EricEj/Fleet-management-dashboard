"""
Fleet Management Dashboard - Complete Local Application
Save this as app.py in your fleet-dashboard folder
Run with: python app.py
"""

from flask import Flask, render_template_string, request, jsonify
import joblib
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

app = Flask(__name__)

# ============================================
# Load model and artifacts
# ============================================
print("🚀 Loading Fleet Management Dashboard...")
print("=" * 70)

try:
    model = joblib.load('models/model.joblib')
    scaler = joblib.load('models/scaler.joblib')
    
    with open('models/feature_columns.json', 'r') as f:
        feature_columns = json.load(f)
    
    with open('models/model_metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"✅ Model Type: {metadata['model_type']}")
    print(f"✅ Test Accuracy (MAE): ±{metadata['test_mae']:.2f} days")
    print(f"✅ R² Score: {metadata['test_r2']:.4f}")
    print(f"✅ Training Date: {metadata['trained_date']}")
    print("=" * 70)
    print("🌐 Dashboard ready at: http://127.0.0.1:5000")
    print("=" * 70)
    
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("\nMake sure you have this folder structure:")
    print("fleet-dashboard/")
    print("├── app.py")
    print("├── models/")
    print("│   ├── model.joblib")
    print("│   ├── scaler.joblib")
    print("│   ├── feature_columns.json")
    print("│   └── model_metadata.json")
    print("└── static/")
    print("    ├── data_exploration.png")
    print("    └── feature_importance.png")
    exit(1)

# ============================================
# HTML Template
# ============================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Fleet Maintenance AI Predictor</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        
        body {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
            padding: 20px;
        }
        
        .navbar {
            background: rgba(255,255,255,0.95);
            padding: 15px 30px;
            border-radius: 15px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .navbar h1 {
            color: #667eea;
            font-size: 1.8em;
        }
        
        .nav-links button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            padding: 10px 25px;
            margin-left: 10px;
            border-radius: 8px;
            cursor: pointer;
            font-weight: 600;
            transition: transform 0.2s;
        }
        
        .nav-links button:hover {
            transform: translateY(-2px);
        }
        
        .nav-links button.active {
            background: #764ba2;
        }
        
        .container {
            max-width: 1200px;
            margin: 0 auto;
        }
        
        .page {
            display: none;
            animation: fadeIn 0.5s;
        }
        
        .page.active {
            display: block;
        }
        
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(20px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .card {
            background: white;
            border-radius: 15px;
            padding: 30px;
            margin-bottom: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        
        .card h2 {
            color: #667eea;
            margin-bottom: 20px;
            font-size: 1.8em;
        }
        
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .stat-box {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 25px;
            border-radius: 12px;
            text-align: center;
        }
        
        .stat-box h3 {
            font-size: 2.5em;
            margin-bottom: 10px;
        }
        
        .stat-box p {
            opacity: 0.9;
            font-size: 1.1em;
        }
        
        .form-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        
        .form-group {
            display: flex;
            flex-direction: column;
        }
        
        .form-group label {
            font-weight: 600;
            margin-bottom: 8px;
            color: #333;
        }
        
        .form-group input {
            padding: 12px;
            border: 2px solid #e0e0e0;
            border-radius: 8px;
            font-size: 1em;
            transition: all 0.3s;
        }
        
        .form-group input:focus {
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }
        
        .predict-btn {
            width: 100%;
            padding: 18px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            font-size: 1.3em;
            font-weight: 600;
            cursor: pointer;
            transition: all 0.3s;
        }
        
        .predict-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 10px 25px rgba(102, 126, 234, 0.4);
        }
        
        .result-card {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 40px;
            border-radius: 15px;
            text-align: center;
            margin-top: 30px;
            display: none;
        }
        
        .result-card.show {
            display: block;
            animation: slideUp 0.5s ease-out;
        }
        
        @keyframes slideUp {
            from { opacity: 0; transform: translateY(30px); }
            to { opacity: 1; transform: translateY(0); }
        }
        
        .result-card h2 {
            color: white;
            font-size: 2em;
            margin-bottom: 20px;
        }
        
        .result-days {
            font-size: 5em;
            font-weight: bold;
            margin: 20px 0;
        }
        
        .result-priority {
            font-size: 1.5em;
            padding: 12px 30px;
            background: rgba(255,255,255,0.3);
            border-radius: 25px;
            display: inline-block;
            margin-top: 20px;
        }
        
        .result-details {
            margin-top: 30px;
            padding-top: 30px;
            border-top: 2px solid rgba(255,255,255,0.3);
        }
        
        .result-details p {
            font-size: 1.2em;
            margin: 10px 0;
        }
        
        .viz-container {
            text-align: center;
            margin-top: 30px;
        }
        
        .viz-container img {
            max-width: 100%;
            border-radius: 10px;
            box-shadow: 0 5px 15px rgba(0,0,0,0.2);
            margin: 20px 0;
        }
        
        .feature-list {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 10px;
            margin-top: 20px;
        }
        
        .feature-item {
            padding: 12px;
            margin: 10px 0;
            background: white;
            border-radius: 8px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        
        .feature-bar {
            width: 200px;
            height: 20px;
            background: #e0e0e0;
            border-radius: 10px;
            overflow: hidden;
        }
        
        .feature-bar-fill {
            height: 100%;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
            transition: width 0.5s ease-out;
        }
        
        .loading {
            display: none;
            text-align: center;
            padding: 20px;
            color: #667eea;
            font-weight: 600;
            font-size: 1.2em;
        }
        
        .loading.show {
            display: block;
        }
        
        .info-banner {
            background: linear-gradient(135deg, #26de81 0%, #20bf6b 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            margin-bottom: 20px;
            text-align: center;
        }
        
        .info-banner h3 {
            font-size: 1.5em;
            margin-bottom: 10px;
        }
    </style>
</head>
<body>
    <div class="navbar">
        <h1>🚗 Fleet Maintenance AI System</h1>
        <div class="nav-links">
            <button onclick="showPage('predict')" class="active" id="btn-predict">Predict</button>
            <button onclick="showPage('analytics')" id="btn-analytics">Analytics</button>
            <button onclick="showPage('about')" id="btn-about">Model Info</button>
        </div>
    </div>

    <div class="container">
        <!-- PREDICTION PAGE -->
        <div class="page active" id="page-predict">
            <div class="info-banner">
                <h3>🤖 AI-Powered Predictive Maintenance</h3>
                <p>Using {{ model_type }} trained on 2,000 vehicles with {{ test_mae|round(2) }} days accuracy</p>
            </div>

            <div class="card">
                <h2>🔮 Vehicle Service Prediction</h2>
                <p style="margin-bottom: 20px; color: #666;">Enter vehicle telemetry data to predict when service is needed</p>
                
                <form id="predictionForm">
                    <div class="form-grid">
                        <div class="form-group">
                            <label>🛣️ Mileage (miles)</label>
                            <input type="number" id="mileage" value="45000" required>
                        </div>
                        <div class="form-group">
                            <label>📅 Days Since Last Service</label>
                            <input type="number" id="days_since_last_service" value="60" required>
                        </div>
                        <div class="form-group">
                            <label>⏱️ Engine Hours</label>
                            <input type="number" id="engine_hours" value="2500" required>
                        </div>
                        <div class="form-group">
                            <label>⛽ Fuel Efficiency (MPG)</label>
                            <input type="number" step="0.1" id="fuel_efficiency_mpg" value="25.5" required>
                        </div>
                        <div class="form-group">
                            <label>🚀 Average Speed (MPH)</label>
                            <input type="number" step="0.1" id="avg_speed_mph" value="45.0" required>
                        </div>
                        <div class="form-group">
                            <label>📆 Vehicle Age (years)</label>
                            <input type="number" step="0.1" id="vehicle_age_years" value="4.5" required>
                        </div>
                        <div class="form-group">
                            <label>🌡️ Engine Temp Avg (°F)</label>
                            <input type="number" step="0.1" id="engine_temp_avg_f" value="205.0" required>
                        </div>
                        <div class="form-group">
                            <label>🛢️ Oil Quality (%)</label>
                            <input type="number" step="0.1" id="oil_quality_percent" value="70.0" required>
                        </div>
                        <div class="form-group">
                            <label>🔧 Brake Wear (%)</label>
                            <input type="number" step="0.1" id="brake_wear_percent" value="45.0" required>
                        </div>
                        <div class="form-group">
                            <label>🎈 Tire Pressure (PSI)</label>
                            <input type="number" step="0.1" id="tire_pressure_psi" value="32.0" required>
                        </div>
                        <div class="form-group">
                            <label>🔋 Battery Voltage (V)</label>
                            <input type="number" step="0.01" id="battery_voltage" value="12.6" required>
                        </div>
                    </div>
                    
                    <button type="submit" class="predict-btn">🔮 Predict Service Date</button>
                </form>
                
                <div class="loading" id="loading">⏳ Analyzing vehicle data with AI model...</div>
                
                <div class="result-card" id="result">
                    <h2>📊 Prediction Result</h2>
                    <div class="result-days" id="predictionDays">--</div>
                    <p style="font-size: 1.3em;">Days Until Next Service Required</p>
                    <div class="result-priority" id="priorityBadge">--</div>
                    
                    <div class="result-details">
                        <p><strong>Predicted Service Date:</strong> <span id="serviceDate">--</span></p>
                        <p><strong>Confidence:</strong> ±{{ test_mae|round(1) }} days ({{ (metadata.test_r2 * 100)|round(1) }}% R² score)</p>
                        <p><strong>Recommendation:</strong> <span id="recommendation">--</span></p>
                    </div>
                </div>
            </div>
        </div>

        <!-- ANALYTICS PAGE -->
        <div class="page" id="page-analytics">
            <div class="card">
                <h2>📊 Data Exploration & Analysis</h2>
                <p style="margin-bottom: 20px; color: #666;">Training dataset visualization and patterns</p>
                
                <div class="viz-container">
                    <img src="/static/data_exploration.png" alt="Data Exploration">
                </div>
            </div>

            <div class="card">
                <h2>🎯 Feature Importance Analysis</h2>
                <p style="margin-bottom: 20px; color: #666;">Which factors most affect service predictions?</p>
                
                <div class="viz-container">
                    <img src="/static/feature_importance.png" alt="Feature Importance">
                </div>

                <div class="feature-list">
                    <h3 style="margin-bottom: 15px;">Top Predictive Features:</h3>
                    {% for feature in feature_importance[:5] %}
                    <div class="feature-item">
                        <span><strong>{{ loop.index }}.</strong> {{ feature.feature }}</span>
                        <div class="feature-bar">
                            <div class="feature-bar-fill" style="width: {{ (feature.importance * 100)|round(0) }}%"></div>
                        </div>
                        <span>{{ (feature.importance * 100)|round(1) }}%</span>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>

        <!-- MODEL INFO PAGE -->
        <div class="page" id="page-about">
            <div class="card">
                <h2>🤖 Model Information</h2>
                
                <div class="stats-grid">
                    <div class="stat-box">
                        <h3>{{ model_type }}</h3>
                        <p>Algorithm</p>
                    </div>
                    <div class="stat-box">
                        <h3>±{{ test_mae|round(1) }}</h3>
                        <p>Days Accuracy (MAE)</p>
                    </div>
                    <div class="stat-box">
                        <h3>{{ (metadata.test_r2 * 100)|round(1) }}%</h3>
                        <p>R² Score</p>
                    </div>
                    <div class="stat-box">
                        <h3>{{ training_samples|default(1600) }}</h3>
                        <p>Training Samples</p>
                    </div>
                </div>
            </div>

            <div class="card">
                <h2>📋 Training Details</h2>
                <p><strong>Training Date:</strong> {{ trained_date }}</p>
                <p><strong>Dataset Size:</strong> {{ training_samples|default(1600) }} training, {{ testing_samples|default(400) }} testing</p>
                <p><strong>Features Used:</strong> {{ features|length }} vehicle telemetry parameters</p>
                <p><strong>Target Variable:</strong> Days until next service required</p>
                
                <h3 style="margin-top: 30px; margin-bottom: 15px;">Input Features:</h3>
                <div class="feature-list">
                    {% for feature in features %}
                    <div class="feature-item">
                        <span>{{ loop.index }}. {{ feature }}</span>
                    </div>
                    {% endfor %}
                </div>
            </div>

            <div class="card">
                <h2>🎓 Project Details</h2>
                <p><strong>Project:</strong> Fleet Maintenance Predictive Analytics</p>
                <p><strong>Technology Stack:</strong> Python, scikit-learn, AWS SageMaker, Flask</p>
                <p><strong>Deployment:</strong> Local web application with trained model</p>
                <p><strong>Purpose:</strong> Reduce maintenance costs and prevent vehicle breakdowns through AI-powered predictions</p>
            </div>
        </div>
    </div>

    <script>
        function showPage(pageName) {
            // Hide all pages
            document.querySelectorAll('.page').forEach(page => {
                page.classList.remove('active');
            });
            
            // Remove active class from all buttons
            document.querySelectorAll('.nav-links button').forEach(btn => {
                btn.classList.remove('active');
            });
            
            // Show selected page
            document.getElementById('page-' + pageName).classList.add('active');
            document.getElementById('btn-' + pageName).classList.add('active');
        }

        document.getElementById('predictionForm').addEventListener('submit', async function(e) {
            e.preventDefault();
            
            // Show loading
            document.getElementById('loading').classList.add('show');
            document.getElementById('result').classList.remove('show');
            
            // Collect form data
            const formData = {
                mileage: parseFloat(document.getElementById('mileage').value),
                days_since_last_service: parseFloat(document.getElementById('days_since_last_service').value),
                engine_hours: parseFloat(document.getElementById('engine_hours').value),
                fuel_efficiency_mpg: parseFloat(document.getElementById('fuel_efficiency_mpg').value),
                avg_speed_mph: parseFloat(document.getElementById('avg_speed_mph').value),
                vehicle_age_years: parseFloat(document.getElementById('vehicle_age_years').value),
                engine_temp_avg_f: parseFloat(document.getElementById('engine_temp_avg_f').value),
                oil_quality_percent: parseFloat(document.getElementById('oil_quality_percent').value),
                brake_wear_percent: parseFloat(document.getElementById('brake_wear_percent').value),
                tire_pressure_psi: parseFloat(document.getElementById('tire_pressure_psi').value),
                battery_voltage: parseFloat(document.getElementById('battery_voltage').value)
            };
            
            // Make prediction request
            try {
                const response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify(formData)
                });
                
                const data = await response.json();
                
                // Display result
                document.getElementById('predictionDays').textContent = data.days;
                document.getElementById('priorityBadge').textContent = data.priority_text;
                document.getElementById('serviceDate').textContent = data.service_date;
                document.getElementById('recommendation').textContent = data.recommendation;
                
                // Hide loading and show result
                document.getElementById('loading').classList.remove('show');
                document.getElementById('result').classList.add('show');
                
                // Scroll to result
                document.getElementById('result').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
                
            } catch (error) {
                alert('Error making prediction: ' + error);
                document.getElementById('loading').classList.remove('show');
            }
        });
    </script>
</body>
</html>
"""

# ============================================
# Routes
# ============================================
@app.route('/')
def home():
    return render_template_string(
        HTML_TEMPLATE,
        model_type=metadata['model_type'],
        test_mae=metadata['test_mae'],
        metadata=metadata,
        training_samples=metadata.get('training_samples', 1600),
        testing_samples=metadata.get('testing_samples', 400),
        trained_date=metadata['trained_date'][:10],
        features=feature_columns,
        feature_importance=metadata['feature_importance']
    )

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Create feature array in correct order
        features = np.array([[
            data['mileage'],
            data['days_since_last_service'],
            data['engine_hours'],
            data['fuel_efficiency_mpg'],
            data['avg_speed_mph'],
            data['vehicle_age_years'],
            data['engine_temp_avg_f'],
            data['oil_quality_percent'],
            data['brake_wear_percent'],
            data['tire_pressure_psi'],
            data['battery_voltage']
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Make prediction
        prediction = model.predict(features_scaled)[0]
        days = int(round(prediction))
        
        # Determine priority
        if days <= 15:
            priority = 'CRITICAL'
            priority_text = '🚨 CRITICAL - Schedule Service Immediately'
            recommendation = 'Vehicle requires immediate attention. Schedule service within the next week to prevent breakdown.'
        elif days <= 30:
            priority = 'WARNING'
            priority_text = '⚠️ WARNING - Service Needed Soon'
            recommendation = 'Service should be scheduled within the next 2-3 weeks to maintain optimal performance.'
        else:
            priority = 'HEALTHY'
            priority_text = '✅ HEALTHY - Vehicle in Good Condition'
            recommendation = 'Vehicle is operating normally. Continue regular monitoring and maintenance schedule.'
        
        # Calculate service date
        service_date = (datetime.now() + timedelta(days=days)).strftime('%B %d, %Y')
        
        return jsonify({
            'days': days,
            'priority': priority,
            'priority_text': priority_text,
            'service_date': service_date,
            'recommendation': recommendation
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=8080)