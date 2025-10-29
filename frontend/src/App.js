import React, { useState } from "react";
import axios from "axios";
import "./App.css";

function App() {
  const [disease, setDisease] = useState("diabetes");
  const [features, setFeatures] = useState([]);
  const [result, setResult] = useState(null);

  // Define input fields for each disease
  const featureSets = {
    diabetes: [
      "Pregnancies", "Glucose", "Blood Pressure", "Skin Thickness",
      "Insulin", "BMI", "Diabetes Pedigree Function", "Age"
    ],
    heart: [
      "Age", "Sex (1=male,0=female)", "Chest Pain Type", "Resting BP",
      "Cholesterol", "Fasting BS", "Resting ECG", "Max HR", "Exercise Angina (1/0)",
      "Oldpeak", "ST Slope","Number of Major Vessels (0-3)",
  "Thal (0=normal,1=fixed,2=reversible)"
    ],
    kidney: [
      "Age", "Blood Pressure", "Specific Gravity", "Albumin", "Sugar", "RBC", 
      "PC", "PCC", "BA", "BGR", "BU", "SC", "SOD", "POT", "HEMO", "PCV", 
      "WBC", "RBC Count"
    ]
  };

  // Initialize default features on disease change
  const handleDiseaseChange = (e) => {
    setDisease(e.target.value);
    setFeatures(new Array(featureSets[e.target.value].length).fill(""));
    setResult(null);
  };

  // Handle input change
  const handleInputChange = (index, value) => {
    const newFeatures = [...features];
    newFeatures[index] = parseFloat(value);
    setFeatures(newFeatures);
  };

  // Submit to backend
  const handleSubmit = async (e) => {
    e.preventDefault();
    try {
      const res = await axios.post("http://127.0.0.1:5000/predict", {
        disease,
        features
      });
      setResult(res.data);
    } catch (err) {
      alert("Error connecting to backend");
      console.error(err);
    }
  };

  return (
    <div className="App">
      <h1>🧬 Chronic Disease Detection</h1>

      <label>Select Disease: </label>
      <select value={disease} onChange={handleDiseaseChange}>
        <option value="diabetes">Diabetes</option>
        <option value="heart">Heart Disease</option>
        <option value="kidney">Kidney Disease</option>
      </select>

      <form onSubmit={handleSubmit}>
        {featureSets[disease].map((f, i) => (
          <div key={i}>
            <label>{f}: </label>
            <input
              type="number"
              step="any"
              onChange={(e) => handleInputChange(i, e.target.value)}
              required
            />
          </div>
        ))}
        <button type="submit">Predict</button>
      </form>

      {result && (
        <div className="result">
          <h3>Result</h3>
          <p><b>Disease:</b> {result.disease}</p>
          <p><b>Prediction:</b> {result.prediction}</p>
          <p><b>Risk Score:</b> {result.risk_score}%</p>
        </div>
      )}
    </div>
  );
}

export default App;
